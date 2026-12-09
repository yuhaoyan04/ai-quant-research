#!/usr/bin/env python3
"""Apply the five documented distribution records to an arbitrary event CSV."""
import argparse
import csv
import json
import shutil
from pathlib import Path


def apply(base_path, overlay_path, output_path, id_col="instrument_id", date_col="trade_date"):
    with open(overlay_path, encoding="utf-8") as f:
        spec = json.load(f)
    with open(base_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    if id_col not in headers or date_col not in headers:
        raise ValueError("base CSV lacks key columns")
    overlay_records = spec["records"] + spec["resumption_links"]
    needed = list(dict.fromkeys(k for r in overlay_records for k in r))
    out_headers = headers + [k for k in needed if k not in headers]
    index = {}
    for i, row in enumerate(rows):
        key = (row[id_col], row[date_col])
        if key in index:
            raise ValueError(f"duplicate base key: {key}")
        index[key] = i
    # Four distribution keys replace unresolved rows. June 16 receives only
    # independent resumption attribution fields; its status and entitlement
    # decision remain as recorded in the base.
    for record in overlay_records:
        key = (record[id_col], record[date_col])
        if key in index:
            row = rows[index[key]]
            if record.get("event_kind") == "trading_resumption_link":
                row.update({k: v for k, v in record.items() if k not in ("status", "event_kind")})
            else:
                row.update(record)
        else:
            if record.get("event_kind") == "trading_resumption_link":
                raise ValueError(f"expected resumption row absent: {key}")
            row = {h: "" for h in out_headers}
            row.update(record)
            rows.append(row)
            index[key] = len(rows) - 1
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--base")
    group.add_argument("--base-directory")
    p.add_argument("--overlay", default=str(Path(__file__).resolve().parents[1] / "config" / "actual_holder_stock_dividend_five_overlay.json"))
    p.add_argument("--output", required=True)
    p.add_argument("--id-column", default="instrument_id")
    p.add_argument("--date-column", default="trade_date")
    a = p.parse_args()
    if a.base_directory:
        print(f"rows={apply_bundle(a.base_directory, a.output, a.overlay)}")
    else:
        print(f"rows={apply(a.base, a.overlay, a.output, a.id_column, a.date_column)}")


def apply_bundle(base_dir, output_dir, overlay_path=None):
    """Write the conventional three CSV tables while preserving base rows."""
    base_dir, output_dir = Path(base_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = Path(overlay_path) if overlay_path else Path(__file__).resolve().parents[1] / "config" / "actual_holder_stock_dividend_five_overlay.json"
    n = apply(base_dir / "event_decisions.csv", overlay_path,
              output_dir / "event_decisions.csv")
    spec = json.loads(overlay_path.read_text(encoding="utf-8"))
    event_records = spec["records"] + spec.get("dated_entitlement_events", [])
    source_path = Path(__file__).resolve().parents[1] / "config" / "actual_holder_stock_dividend_five_sources.json"
    sources = {s["instrument_id"]: s for s in json.loads(
        source_path.read_text(encoding="utf-8"))["sources"]}
    plans, literals = [], []
    for r in event_records:
        s = sources[r["instrument_id"]]
        url = s.get("url") or s.get("urls", [""])[0]
        sha = s.get("sha256", [""])
        sha = sha[0] if isinstance(sha, list) else sha
        plans.append({
            "instrument_id": r["instrument_id"], "trade_date": r["trade_date"],
            "article": s.get("article", ";".join(s.get("articles", []))),
            "source_original_sha256": sha,
            "source_text_sha256": r.get("holder_source_text_sha256", ""),
            "source_original_path": s.get("local_original", (s.get("local_originals") or [""])[0]),
            "status": "DIRECT_IMPLEMENTATION_TERMS_VERIFIED",
            "direct_new_shares_per_old_share": r["holder_ratio_per_existing_share"],
            "direct_share_components_json": r["holder_share_components_json"],
            "gross_cash_cny_per_old_share": r["holder_explicit_gross_cash_receivable_per_share"],
            "scheduled_cash_payment_date": r.get("holder_cash_payment_date", ""),
            "holder_scope": r["holder_scope"], "stock_record_date": r["holder_record_date"],
            "share_listing_date": r["holder_new_shares_list_date"], "ex_date": r["trade_date"],
            "source_limitation": r["event_note"]
        })
        literals.append({
            "instrument_id": r["instrument_id"], "trade_date": r["trade_date"],
            "effective_dates": r["holder_dates_scope"],
            "article_code": r["holder_source_article_codes"], "pdf_url": url,
            "pdf_sha256": r["holder_source_original_sha256"],
            "text_sha256": r.get("holder_source_text_sha256", ""),
            "actual_floating_bonus": r["holder_ratio_per_existing_share"],
            "whole_document_unambiguous_bonus": "True", "share_ratio_ambiguous": "False",
            "current_plan_summary_json": r["holder_scheme_grammar"],
            "literal_share_terms_json": r["holder_share_components_json"],
            "actual_holder_cash_verified": "False", "cash_receipt_date_verified": "False",
            "share_delivery_date_verified": "False", "may_use_as_order_time_evidence": "False",
            "company_total_capital_is_not_holder_entitlement": "True",
            "full_physical_account_admission": "False", "holder_scope": r["holder_scope"],
            "holder_scheme_grammar": r["holder_scheme_grammar"],
            "explicit_gross_cash_receivable_per_share": r["holder_explicit_gross_cash_receivable_per_share"],
            "cash_status": r["holder_cash_status"]
        })
    _append_table(base_dir / "source_plan_terms.csv", output_dir / "source_plan_terms.csv", plans)
    _append_table(base_dir / "literal_actual_holder_terms.csv", output_dir / "literal_actual_holder_terms.csv", literals)
    dated_path = output_dir / "dated_entitlement_events.csv"
    dated_events = spec.get("dated_entitlement_events", [])
    if dated_events:
        with dated_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dated_events[0]))
            writer.writeheader()
            writer.writerows(dated_events)
    source_file = Path(__file__).resolve().parents[1] / "config" / "actual_holder_stock_dividend_five_sources.json"
    target_file = output_dir / "sources.json"
    if source_file.resolve() != target_file.resolve():
        shutil.copy2(source_file, target_file)
    return n


def _append_table(src, dst, additions):
    with src.open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.reader(f))
    headers = table[0]
    existing = {(row[headers.index("instrument_id")], row[headers.index("trade_date")]) for row in table[1:]}
    for item in additions:
        key = (item["instrument_id"], item["trade_date"])
        if key in existing:
            raise ValueError(f"duplicate overlay table key: {key} in {src.name}")
        table.append([item.get(h, "") for h in headers])
        existing.add(key)
    with dst.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(table)


if __name__ == "__main__":
    main()
