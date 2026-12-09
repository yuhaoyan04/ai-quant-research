"""Audit reorganization new-share allocations without opening market outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
INVENTORY = DATA / "remaining-reorganization-holder-inventory-20261208-v2"
SOURCE_NAMES = [
    "primary-adjudicated-distribution-fields-20261208-v3",
    "additional-distribution-review-originals-20261208-v1",
    "crossyear-and-resumption-action-originals-20261208-v1",
]
OUTPUT = DATA / "reorganization-holder-allocation-audit-20261209-v3"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compact(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value))


def number(value: str) -> int:
    return int(value.replace(",", ""))


def _values(clauses, pattern):
    return sorted({number(m.group(1)) for clause in clauses for m in re.finditer(pattern, compact(clause))})


def parse_event(clauses: list[str]) -> dict:
    """Parse explicit totals, recipient share counts, holder exclusions, and cash facts."""
    normalized = [compact(c) for c in clauses]
    total_pat = r"共计(?:转增|产生)(?:约)?([\d,]+)股"
    total_values = sorted({number(m.group(1)) for c in normalized for m in re.finditer(total_pat, c)})
    investor_patterns = [
        r"(?:重整)?投资人受让的转增股份(?:数|数量)(?:合计)?(?:为|是)?([\d,]+)股",
        r"(?:转增股票中|转增股份中)([\d,]+)股(?:股票)?(?:用于引入|用于引进)重整投资人",
        r"([\d,]+)股(?:股票)?(?:用于引入|用于引进)重整投资人",
        r"([\d,]+)股(?:股票)?(?:全部)?由重整投资人(?:有条件)?受让",
    ]
    creditor_patterns = [
        r"(?:抵偿(?:公司及子公司|公司重整|公司|上市公司|债务|三圣股份)?债务转增股份|抵偿(?:公司及子公司|公司|上市公司)?债务转增的股份|抵偿上市公司债务转增的股份)(?:数|数量)?(?:合计)?(?:为|是)?([\d,]+)股",
        r"(?:剩余)?([\d,]+)股(?:股票)?(?:将)?(?:用于|向)(?:给)?(?:普通)?(?:债权人|债务|抵偿债务|清偿债务|以股抵债)",
        r"([\d,]+)股(?:股票)?(?:用于|将用于|用以)(?:按照[^。；]{0,30})?(?:重整计划[^。；]{0,20})?(?:清偿|抵偿)[^。；]{0,30}(?:债务|债权)",
        r"([\d,]+)股(?:股票)?(?:用于|将用于|用以)清偿[^。；]{0,30}(?:债务|债权)",
    ]
    investor_values = sorted({number(m.group(1)) for p in investor_patterns for c in normalized for m in re.finditer(p, c)})
    creditor_values = sorted({number(m.group(1)) for p in creditor_patterns for c in normalized for m in re.finditer(p, c)})
    for c in normalized:
        for m in re.finditer(r"([\d,]+)股(?:至|到)([\d,]+)股", c):
            context = c[max(0, m.start() - 45):m.end() + 45]
            if any(term in context for term in ["抵偿", "债务", "债权"]):
                creditor_values.extend([number(m.group(1)), number(m.group(2))])
    creditor_values = sorted(set(creditor_values))

    def unique_clauses(values):
        return list({compact(c): c for c in values}.values())

    excluded = unique_clauses([c for c in clauses if re.search(r"不向原(?:股东|出资人)(?:进行)?分配", compact(c))])
    positive = []
    for c in clauses:
        s = compact(c)
        if "按其他股东各自持有" in s:
            # The surrounding 690m in the 000615 notice is a parent pool;
            # only the 51.4m sub-allocation is actually earmarked to holders.
            for m in re.finditer(r"其中([\d,]+)股(?:股票)?", s):
                positive.append((number(m.group(1)), c))
        elif any(term in s for term in ["向其他全体股东分配", "向全体原股东分配"]):
            for m in re.finditer(r"(?:向(?:其他全体|全体原)股东分配)([\d,]+)股", s):
                positive.append((number(m.group(1)), c))
    positive = list({(n, compact(c)): (n, c) for n, c in positive}.values())
    formula_zero = unique_clauses([c for c in clauses if re.search(r"向原股东分配导致(?:流通)?(?:股|股份)增加数为0(?:股)?", compact(c))])
    cash_direct = unique_clauses([c for c in clauses if "现金" in c and any(t in c for t in ["支付现金", "现金对价", "受让款", "现金用于", "支付的现金"])
                   and not any(t in c for t in ["除权参考价格", "除权(息)参考价", "平均价", "计算公式", "分子", "分母"])])
    cash_formula_zero = unique_clauses([c for c in clauses if any(t in compact(c) for t in ["不涉及现金红利", "现金红利为0", "现金红利=0"])
                         and any(t in c for t in ["公式", "参考价", "现金红利"])])

    total = total_values[0] if len(total_values) == 1 else None
    investor = investor_values[0] if len(investor_values) == 1 else None
    creditor = creditor_values[0] if len(creditor_values) == 1 else None
    all_to_investors = total is not None and any(re.search(
        r"(?:前述|上述|本次)?转增(?:形成的|的)?(?:股票|股份)不向原(?:股东|出资人)(?:进行)?分配[,，]全部(?:由重整投资人|由投资人|用于引入重整投资人|用于引进重整投资人)", c)
        for c in normalized)
    if all_to_investors:
        investor, creditor = total, 0
    old_state = ("CONFLICTING_OR_DISTINCT_HOLDER_SCOPE_REVIEW" if excluded and positive else
                 "EXPLICIT_ZERO_NEW_SHARES_TO_OLD_HOLDERS" if excluded else
                 "EXPLICIT_POSITIVE_OLD_HOLDER_ALLOCATION" if positive else
                 "UNRESOLVED_OLD_HOLDER_SHARE_FIELD")
    if len(total_values) > 1 or len(investor_values) > 1 or len(creditor_values) > 1:
        allocation = "AMBIGUOUS_OR_RANGED_ALLOCATION_COUNTS_REVIEW"
    elif total is not None and investor is not None and creditor is not None:
        allocation = "TOTAL_EQUALS_INVESTOR_PLUS_CREDITOR" if total == investor + creditor and old_state == "EXPLICIT_ZERO_NEW_SHARES_TO_OLD_HOLDERS" else "TOTAL_ALLOCATION_REQUIRES_REVIEW"
    else:
        allocation = "INCOMPLETE_EXPLICIT_ALLOCATION_COUNTS"
    return {
        "reported_total_new_shares": total,
        "distinct_reported_total_candidates_json": json.dumps(total_values),
        "investor_new_share_allocation": investor,
        "investor_allocation_candidates_json": json.dumps(investor_values),
        "creditor_new_share_allocation": creditor,
        "creditor_allocation_candidates_json": json.dumps(creditor_values),
        "allocation_sum": investor + creditor if investor is not None and creditor is not None else None,
        "allocation_status": allocation,
        "old_holder_new_share_status": old_state,
        "old_holder_exclusion_clause_count": len(excluded),
        "old_holder_positive_allocation_json": json.dumps([{"shares": n, "snippet": s} for n, s in positive], ensure_ascii=False),
        "formula_old_holder_share_increase_zero_separately_stated": bool(formula_zero),
        "formula_zero_share_snippets_json": json.dumps(formula_zero, ensure_ascii=False),
        "explicit_cash_allocation_terms_present": bool(cash_direct),
        "cash_allocation_snippets_json": json.dumps(cash_direct, ensure_ascii=False),
        "formula_cash_dividend_zero_separately_stated": bool(cash_formula_zero),
        "formula_cash_zero_snippets_json": json.dumps(cash_formula_zero, ensure_ascii=False),
        "actual_cash_receipt_verified": False,
        "actual_new_shares_registered_to_individual_account_verified": False,
    }


def verify_inputs(inventory: Path, source_roots: list[Path]):
    for root in [inventory, *source_roots]:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["files"].items():
            if sha(root / name) != expected:
                raise ValueError(f"source manifest mismatch: {root.name}/{name}")
    meta = json.loads((inventory / "summary.json").read_text(encoding="utf-8"))
    for root in source_roots:
        bound = any(Path(name).name == root.name and value == sha(root / "manifest.json")
                    for name, value in meta["source_manifests"].items())
        if not bound:
            raise ValueError(f"inventory is not bound to source manifest: {root}")
    rows = pd.read_csv(inventory / "original_holder_clause_inventory.csv", dtype=str).fillna("")
    reorg = rows.loc[rows.event_type.eq("REORGANIZATION")].copy()
    if reorg.instrument_id.nunique() != 17 or reorg[["instrument_id", "trade_date"]].drop_duplicates().shape[0] != 17:
        raise ValueError("expected 17 unique reorganization event keys")
    # Bind every retained source row to its original PDF and text, then verify
    # that each quoted clause is present in that source extraction.
    bound = {}
    for row in reorg.itertuples(index=False):
        clause_list = json.loads(row.literal_holder_clauses_json)
        match = None
        for root in source_roots:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["files"]
            pdf_name, text_name = f"pdf/{row.article_code}.pdf", f"text/{row.article_code}.txt"
            if manifest.get(pdf_name) == row.pdf_sha256 and manifest.get(text_name) == row.text_sha256:
                match = (root, pdf_name, text_name)
                break
        if match is None:
            raise ValueError(f"issuer source not identity-bound: {row.article_code}")
        root, pdf_name, text_name = match
        if sha(root / pdf_name) != row.pdf_sha256 or sha(root / text_name) != row.text_sha256:
            raise ValueError(f"original document bytes changed: {row.article_code}")
        source_text = compact((root / text_name).read_text(encoding="utf-8", errors="replace"))
        for clause in clause_list:
            if compact(clause) not in source_text:
                raise ValueError(f"quoted source clause not found in original text: {row.article_code}")
        bound[row.article_code] = (row, root, pdf_name, text_name, clause_list)
    return reorg, bound


def run(inventory=INVENTORY, source_roots=None, output=OUTPUT):
    source_roots = source_roots or [DATA / n for n in SOURCE_NAMES]
    if output.exists():
        raise FileExistsError(f"Use a fresh audit output: {output}")
    rows, bound = verify_inputs(inventory, source_roots)
    facts, sources = [], []
    for (code, day), group in rows.groupby(["instrument_id", "trade_date"], sort=True):
        clauses = []
        docmeta = {}
        source_segments = {}
        for r in group.itertuples(index=False):
            docmeta[r.article_code] = r
            selected = json.loads(r.literal_holder_clauses_json)
            clauses.extend(selected)
            source_row, source_root, _, source_text_name, _ = bound[r.article_code]
            normalized_source = compact((source_root / source_text_name).read_text(encoding="utf-8", errors="replace"))
            segments = [s for s in re.split(r"[。；]", normalized_source) if any(token in s for token in [
                "共计转增", "共计产生", "不向原股东", "不向原出资人", "投资人受让的转增股份数为",
                "抵偿债务转增股份数为", "向原股东分配导致", "现金对价", "现金用于", "现金红利为0", "不涉及现金红利",
                "向普通债权人", "剩余"])]
            source_segments[r.article_code] = segments
            clauses.extend(segments)
        parsed = parse_event(clauses)
        facts.append({"instrument_id": code, "trade_date": day, "event_type": "REORGANIZATION", **parsed})
        relevant = lambda c: ("共计转增" in c or "共计产生" in c or "不向原股东" in c or "不向原出资人" in c
                              or "投资人受让的转增股份数为" in c or "抵偿" in c and "股份数为" in c
                              or "向原股东分配导致" in c or "现金对价" in c or "现金用于" in c
                              or "现金红利为0" in c or "不涉及现金红利" in c)
        for article, meta in docmeta.items():
            r, root, pdf_name, text_name, article_clauses = bound[article]
            candidate_clauses = [*article_clauses, *source_segments[article]]
            for clause in dict.fromkeys(c for c in candidate_clauses if relevant(c)):
                normalized_clause = compact(clause)
                roles = []
                if re.search(r"共计(?:转增|产生)(?:约)?[\d,]+股", normalized_clause): roles.append("issuer_reported_total_new_shares")
                if re.search(r"不向原(?:股东|出资人)(?:进行)?分配", normalized_clause): roles.append("explicit_old_holder_exclusion")
                if "投资人" in normalized_clause and ("受让" in normalized_clause or "用于引入" in normalized_clause or "用于引进" in normalized_clause): roles.append("investor_share_or_cash_allocation")
                if any(t in normalized_clause for t in ["债权人", "清偿债务", "抵偿债务", "以股抵债"]): roles.append("creditor_or_debt_share_allocation")
                if re.search(r"向原股东分配导致(?:流通)?(?:股|股份)增加数为0(?:股)?", normalized_clause): roles.append("reference_formula_old_holder_share_increment_zero")
                if "现金" in clause and any(t in clause for t in ["支付现金", "现金对价", "受让款", "现金用于", "支付的现金"]) and not any(t in clause for t in ["除权参考价格", "除权(息)参考价", "平均价", "计算公式", "分子", "分母"]): roles.append("direct_cash_terms_not_receipt")
                if any(t in normalized_clause for t in ["不涉及现金红利", "现金红利为0", "现金红利=0"]): roles.append("reference_formula_cash_dividend_zero")
                sources.append({"instrument_id": code, "trade_date": day, "article_code": article,
                    "notice_date": r.notice_date, "title": r.title, "pdf_sha256": r.pdf_sha256,
                    "text_sha256": r.text_sha256, "source_manifest": root.name,
                    "evidence_roles": ";".join(roles), "evidence_clause": clause,
                    "normalized_clause_sha256": hashlib.sha256(normalized_clause.encode("utf-8")).hexdigest()})
    facts_df = pd.DataFrame(facts)
    if len(facts_df) != 17 or facts_df.instrument_id.nunique() != 17:
        raise ValueError("reorganization coverage did not close")
    output.mkdir(parents=True)
    facts_df.to_csv(output / "reorganization_holder_share_allocation.csv", index=False)
    pd.DataFrame(sources).to_csv(output / "source_clauses.csv", index=False)
    status_counts = facts_df.old_holder_new_share_status.value_counts().to_dict()
    allocation_counts = facts_df.allocation_status.value_counts().to_dict()
    summary = {
        "scope": "issuer_reorganization_new_share_allocation_and_explicit_old_holder_share_field_only",
        "events": 17, "old_holder_share_statuses": status_counts,
        "investor_plus_creditor_allocation_statuses": allocation_counts,
        "full_historical_wealth_certified": False,
        "actual_cash_receipt_verified": False,
        "actual_new_shares_registered_to_individual_account_verified": False,
        "formula_cash_dividend_zero_is_not_receipt_evidence": True,
        "market_price_or_formula_used_to_infer_holder_shares": False,
        "factor_or_label_columns_decoded": 0, "stock_or_portfolio_returns_computed": 0,
        "strategy_test_state": "SEALED",
        "source_manifests": {str(root): sha(root / "manifest.json") for root in [inventory, *source_roots]},
        "source_inventory_manifest_sha256": sha(inventory / "manifest.json"),
        "source_code_sha256": sha(Path(__file__)),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    files = {str(p.relative_to(output)): sha(p) for p in output.rglob("*") if p.is_file()}
    (output / "manifest.json").write_text(json.dumps({"files": files}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return facts_df, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--source-root", type=Path, action="append")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    facts, summary = run(args.inventory, args.source_root, args.output)
    print(json.dumps(summary, ensure_ascii=False))
