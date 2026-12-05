"""Archive pre-payment offers and later results for each research-period issue.

Date matching does not promote a PDF to independently reviewed cash terms.
Do not change a running numerical registry or infer future issue success at
subscription time. Unmatched initial offers remain visible for investigation.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess

import pandas as pd

from collect_differential_actions_v52 import get
from collect_rights_offers_v58 import OUT
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


def archive(row):
    target = OUT / "pdf" / f"{row['article_id']}.pdf"
    txt = OUT / "text" / f"{row['article_id']}.txt"
    receipt = target.with_suffix(".json")
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if (
            saved.get("ok")
            and target.exists()
            and txt.exists()
            and saved["sha256"] == digest(target)
            and saved["text_sha256"] == digest(txt)
            and saved["url"] == row["url"]
        ):
            return saved
    try:
        content = get(row["url"]).content
        assert content.startswith(b"%PDF"), "Not an issuer PDF"
        target.write_bytes(content)
        subprocess.run(
            ["pdftotext", "-layout", str(target), str(txt)],
            check=True,
            capture_output=True,
        )
        text = re.sub(r"\s+", "", txt.read_text())
        assert len(text) > 50, "PDF needs OCR or source review"
        assert row["code"] in text, "Issuer security code needs review"
        paragraphs = re.findall(
            r".{0,55}(?:配股发行成功|本次发行成功|配股成功|发行获得成功).{0,55}", text
        )
        saved = dict(
            ok=True,
            **row,
            sha256=digest(target),
            text_sha256=digest(txt),
            pdf_path=str(target.relative_to(ROOT)),
            text_path=str(txt.relative_to(ROOT)),
            success_phrase_candidates=paragraphs,
            terms_manually_reviewed=False,
            conditionals_never_prove_actual_success=True,
        )
    except Exception as error:
        saved = dict(ok=False, **row, error=repr(error))
    write_json(receipt, saved)
    return saved


def main():
    for sub in ("pdf", "text"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(
        OUT / "candidates.csv", dtype={"code": str, "article_id": str}
    )
    candidates = candidates.loc[~candidates.title.str.contains("H股", regex=False)]
    offers = candidates.loc[
        candidates.title.str.contains(
            r"配股(?:公开)?发行公告|关于配股发行的公告", regex=True
        )
    ]
    results = candidates.loc[candidates.title.str.contains("发行结果", regex=False)]
    all_rights = pd.read_parquet(OUT.parent / "rights_working.parquet")
    issues = all_rights.loc[
        all_rights.record_date.ge("2020-01-01")
        & all_rights.record_date.lt("2025-01-01")
    ]
    assert len(issues) == 37
    records, pdfs = [], {}
    for e in issues.to_dict("records"):
        code = e["code"][3:]
        initial = offers.loc[
            offers.code.eq(code)
            & offers.notice_date.le(e["record_date"])
            & offers.notice_date.ge(
                str((pd.Timestamp(e["record_date"]) - pd.Timedelta(days=20)).date())
            )
        ]
        outcome = results.loc[
            results.code.eq(code)
            & results.notice_date.gt(e["payment_session"])
            & results.notice_date.le(e["listing_date"])
        ]
        assert len(initial) == len(outcome) == 1, (
            e["event_id"],
            len(initial),
            len(outcome),
        )
        a, b = initial.iloc[0].to_dict(), outcome.iloc[0].to_dict()
        pdfs[a["article_id"]] = a
        pdfs[b["article_id"]] = b
        records.append(
            dict(event_id=e["event_id"], initial_offer=a, result_announcement=b)
        )
    # Compare all initial offers against the full accepted calendar, including
    # 2019 offers whose subscription window starts before the research period.
    unmatched = []
    for row in offers.to_dict("records"):
        known = all_rights.loc[
            all_rights.code.str[3:].eq(row["code"])
            & all_rights.record_date.ge(row["notice_date"])
            & all_rights.record_date.le(
                str((pd.Timestamp(row["notice_date"]) + pd.Timedelta(days=20)).date())
            )
        ]
        if len(known) != 1:
            unmatched.append(row)
    with ThreadPoolExecutor(max_workers=4) as pool:
        downloads = list(pool.map(archive, pdfs.values()))
    crosschecks = []
    for row in records:
        initial, outcome = row["initial_offer"], row["result_announcement"]
        a = OUT / "text" / f"{initial['article_id']}.txt"
        b = OUT / "text" / f"{outcome['article_id']}.txt"
        if not a.exists() or not b.exists():
            continue
        offer_text = re.sub(r"\s+", "", a.read_text())
        result_text = re.sub(r"\s+", "", b.read_text())
        # An unconditional result statement, not an offer's hypothetical
        # "if successful" paragraph or a scheduled contingent refund date.
        success = re.findall(r"(?:故|因此)本次[^。]{0,35}发行成功。", result_text)
        fees = re.findall(
            r"本次[^。]{0,18}不向[^。]{0,20}收取佣金、过户费和印花税[^。]{0,25}。",
            offer_text,
        )
        crosschecks.append(
            dict(
                event_id=row["event_id"],
                initial_text_sha256=digest(a),
                result_text_sha256=digest(b),
                issuer_zero_subscription_fees_statements=fees,
                actual_success_statements=success,
                exact_all_terms_manually_reviewed=False,
                fractional_individual_rights_not_reconstructible=True,
            )
        )
    write_json(
        OUT / "paired_announcements.json",
        dict(
            status="ARCHIVED_PAIRS_REQUIRE_TERMS_REVIEW",
            issues=len(records),
            records=records,
            successful_pdf_downloads=sum(r["ok"] for r in downloads),
            failed_pdf_downloads=[r for r in downloads if not r["ok"]],
            unmatched_initial_offers=unmatched,
            issuer_zero_subscription_fee_statements=sum(
                bool(r["issuer_zero_subscription_fees_statements"]) for r in crosschecks
            ),
            unconditional_success_statements=sum(
                bool(r["actual_success_statements"]) for r in crosschecks
            ),
            term_crosschecks=crosschecks,
            offers_not_assumed_successful_at_payment_time=True,
            numerical_account_inputs_changed=False,
            holdout_accessed=False,
            source_sha256=digest(__file__),
            candidates_sha256=digest(OUT / "candidates.csv"),
            search_collection_sha256=digest(OUT / "collection.json"),
        ),
    )
    print(
        "Paired issues",
        len(records),
        "PDFs",
        sum(r["ok"] for r in downloads),
        "/",
        len(downloads),
        "unmatched initial offers",
        len(unmatched),
        flush=True,
    )


if __name__ == "__main__":
    main()
