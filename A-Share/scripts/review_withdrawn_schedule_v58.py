"""One dated issuer withdrawal, with the actual later implementation preserved."""

import json
import re

import pandas as pd

from collect_entitlement_calendar_v56 import P, save
from build_entitlement_registry_v56 import withdrawn_schedule_key
from quant_research.ingest import ROOT
from quant_research.research_review import digest


def main():
    folder = P / "held_term_notices_v58"
    old = json.loads((folder / "collection.json").read_text())
    newer = json.loads((folder / "november_collection.json").read_text())
    withdrawal = "AN202408201639364478"
    replacement = "AN202411061640747589"
    evidence = []
    for article, collection, clause in (
        (withdrawal, old, "为此公司推迟2023年度利润分配方案实施"),
        (replacement, newer, "内容不再执行"),
    ):
        notice = next(
            r for r in collection["query"]["notices"] if r["article_code"] == article
        )
        assert any(c.get("stock_code") == "600157" for c in notice["codes"])
        pdf = folder / "pdf" / f"{article}.pdf"
        text = folder / "text" / f"{article}.txt"
        receipt = json.loads(pdf.with_suffix(".json").read_text())
        assert receipt["ok"] and digest(pdf) == receipt["sha256"]
        compact = re.sub(r"\s+", "", text.read_text())
        assert "600157" in compact and clause in compact
        evidence.append(
            dict(
                notice_date=notice["notice_date"],
                pdf_path=str(pdf.relative_to(ROOT)),
                pdf_sha256=digest(pdf),
                text_sha256=digest(text),
                source_url=receipt["url"],
            )
        )
    row = dict(
        code="sh.600157",
        security_id="sh.600157",
        record_date="2024-08-23",
        ex_date="2024-08-26",
        effect="withdraw_implementation_before_record",
        **evidence[0],
        replacement_record_date="2024-11-14",
        replacement_ex_date="2024-11-15",
        replacement_cash_per_share="0.00556",
        replacement_evidence=evidence[1],
    )
    withdrawn_schedule_key(row)
    history = ROOT / "data/processed/a_share_audited_research_v54/history.parquet"
    h = pd.read_parquet(
        history,
        filters=[
            ("security_id", "==", "sh.600157"),
            ("trade_date", "==", pd.Timestamp("2024-08-26")),
        ],
        columns=["qfq_history_multiplier", "action_evidence"],
    )
    assert len(h) == 1 and h.qfq_history_multiplier.iloc[0] == 1
    assert h.action_evidence.iloc[0] == "ordinary"
    accepted = pd.read_parquet(P / "distributions_working.parquet")
    later = accepted.loc[
        accepted.security_id.eq("sh.600157") & accepted.ex_date.eq("2024-11-15")
    ]
    assert len(later) == 1 and later.cash_per_share.iloc[0] == "0.00556"
    save(
        P / "withdrawn_distribution_schedules.json",
        dict(
            status="PRIMARY_WITHDRAWAL_BEFORE_RECORD_VERIFIED",
            records=[row],
            daily_adjustment_and_models_unchanged=True,
            original_schedule_never_accrues_cash=True,
            actual_later_distribution_preserved=True,
            source_sha256=digest(__file__),
            holdout_accessed=False,
        ),
    )
    print("Reviewed pre-record withdrawal; actual November cash retained", flush=True)


if __name__ == "__main__":
    main()
