"""Prove differential references using dated primary implementation documents."""

import json
import re
import numpy as np
import pandas as pd
import yaml
from quant_research.differential_actions import (
    compact,
    ex_dates,
    reference_terms,
    nominal_terms,
    rights_terms,
)
from quant_research.research_review import digest
from collect_differential_actions_v52 import P, DATA, frozen_corpus
from fit_rich_factor_study import write_json
from quant_research.ingest import ROOT


def run():
    if frozen_corpus():
        return
    targets = pd.read_parquet(P / "targets.parquet")
    source = pd.read_parquet(DATA / "evidence/dividend_events.parquet")
    source = source.rename(
        columns={"code": "instrument_id", "dividOperateDate": "effective_date"}
    )
    source.effective_date = pd.to_datetime(source.effective_date)
    primary = {
        (r.instrument_id, str(r.effective_date.date())): r
        for r in source.itertuples(index=False)
    }
    records = []
    missed = []
    review_path = ROOT / "config/action_document_links_v52.yaml"
    reviewed = {}
    if review_path.exists():
        for item in yaml.safe_load(review_path.read_text())["events"]:
            for kind in ["terms", "date"]:
                assert (
                    digest(P / "pdf" / f"{item[kind+'_article']}.pdf")
                    == item[kind + "_pdf_sha256"]
                )
            reviewed[
                (item["instrument_id"], item["effective_date"], item["terms_article"])
            ] = item
    for row in targets.itertuples(index=False):
        code = row.instrument_id.split(".")[1]
        day = str(row.trade_date.date())
        terms = primary.get((row.instrument_id, day))
        nominal_cash = float(terms.dividCashPsBeforeTax) if terms is not None else None
        nominal_bonus = (
            float(terms.dividStocksPs) + float(terms.dividReserveToStockPs)
            if terms is not None
            else None
        )
        query = P / "queries" / f"{code}_{day}.json"
        if not query.exists():
            continue
        q = json.loads(query.read_text())
        accepted = []
        diagnostics = []
        for notice in q["notices"]:
            article = notice["article_code"]
            pdfmeta = P / "pdf" / f"{article}.json"
            textpath = P / "text" / f"{article}.txt"
            if not pdfmeta.exists() or not textpath.exists():
                continue
            meta = json.loads(pdfmeta.read_text())
            if not meta.get("ok") or notice["notice_date"] >= day:
                continue
            text = textpath.read_text()
            right_candidates = rights_terms(text, day)
            review = reviewed.get((row.instrument_id, day, article))
            review_reason = None
            if review:
                date_text = (P / "text" / f"{review['date_article']}.txt").read_text()
                date_notice = next(
                    n
                    for n in q["notices"]
                    if n["article_code"] == review["date_article"]
                )
                assert date_notice["notice_date"] < day
                if review.get("required_text"):
                    assert all(
                        compact(s) in compact(date_text)
                        for s in review["required_text"]
                    )
                else:
                    assert day in ex_dates(date_text)
                review_reason = review["reason"]
            if re.search(rf"(?<!\d){code}(?!\d)", text) is None or (
                day not in ex_dates(text) and not right_candidates and not review
            ):
                diagnostics.append(
                    dict(
                        article=article,
                        reason="security_or_exdate_not_confirmed",
                        parsed_exdates=sorted(ex_dates(text)),
                    )
                )
                continue
            declared = nominal_terms(text)
            if declared is not None:
                candidates = [declared] + reference_terms(
                    text, declared["cash"], declared["bonus"]
                )
            elif nominal_cash is not None:
                candidates = reference_terms(text, nominal_cash, nominal_bonus)
            else:
                candidates = []
            if review and not candidates:
                base_nominal = nominal_terms(
                    (P / "text" / f"{review['date_article']}.txt").read_text()
                )
                if base_nominal:
                    candidates = reference_terms(
                        text, base_nominal["cash"], base_nominal["bonus"]
                    )
            candidates += right_candidates
            diagnostics.append(dict(article=article, candidates=len(candidates)))
            for item in candidates:
                rights = item.get("rights", 0.0)
                subscription = item.get("rights_price", 0.0)
                if item["cash"] + item["bonus"] + rights <= 0:
                    continue
                ref = (row.previous_close - item["cash"] + rights * subscription) / (
                    1 + item["bonus"] + rights
                )
                if abs(ref - row.pre_close) <= 0.010001 + 2e-6 * abs(
                    row.previous_close
                ):
                    accepted.append(
                        dict(
                            security_id=row.security_id,
                            instrument_id=row.instrument_id,
                            effective_date=day,
                            notice_date=notice["notice_date"],
                            published_at=notice.get("published_at"),
                            availability_basis=notice.get(
                                "availability_basis",
                                "Nominal announcement date strictly before ex-date",
                            ),
                            source="primary_differential_pdf",
                            article_code=article,
                            pdf_sha256=meta["sha256"],
                            pdf_url=meta["url"],
                            cash=item["cash"],
                            bonus=item["bonus"],
                            reserve=0.0,
                            rights=rights,
                            rights_price=subscription,
                            expected_reference=ref,
                            published_reference=row.pre_close,
                            previous_close=row.previous_close,
                            method=item["method"],
                            snippet=item["snippet"],
                            document_link_review=review_reason,
                            date_article_code=(
                                review["date_article"] if review else article
                            ),
                        )
                    )
        if accepted:
            rank = {
                "published_actual_rights_ratio": 0,
                "explicit_reference_formula": 0,
                "explicit_split_reference_formula": 0,
                "published_numeric_participation_formula": 1,
                "published_distribution_share_base": 1,
                "published_diluted_per10": 1,
                "published_reference_components": 1,
                "explicit_cash_reference_formula": 2,
                "published_virtual_cash": 3,
                "published_actual_distribution": 4,
            }
            accepted.sort(
                key=lambda a: (
                    rank[a["method"]],
                    abs(a["expected_reference"] - a["published_reference"]),
                    a["article_code"],
                )
            )
            records.append(accepted[0])
        else:
            missed.append(
                dict(
                    security_id=row.security_id,
                    instrument_id=row.instrument_id,
                    trade_date=day,
                    reason="no_independent_formula_certificate",
                    diagnostics=json.dumps(diagnostics, ensure_ascii=False),
                )
            )
    frame = pd.DataFrame(records)
    frame.to_parquet(P / "differential_actions.parquet", index=False)
    pd.DataFrame(missed).to_csv(P / "unresolved.csv", index=False)
    write_json(
        P / "parse_manifest.json",
        dict(
            targets=len(targets),
            accepted=len(frame),
            unresolved=len(missed),
            source_sha256=digest(__file__),
            parser_sha256=digest(ROOT / "src/quant_research/differential_actions.py"),
            holdout_accessed=False,
            actions_sha256=digest(P / "differential_actions.parquet"),
        ),
    )
    print(
        "Primary differential proofs", len(frame), "unresolved", len(missed), flush=True
    )


if __name__ == "__main__":
    run()
