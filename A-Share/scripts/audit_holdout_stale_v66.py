"""Inventory candidates needing source review, never automatic zero valuations.

This uses completed research-period ledgers only. A missing future quote does
not establish delisting; candidates must be checked against dated disclosures.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from quant_research.ingest import ROOT
from fit_rich_factor_study import write_json
from quant_research.research_review import digest


def audit(snapshot):
    snapshot = Path(snapshot)
    history = ROOT / "data/processed/a_share_final_holdout_v66/daily_final/history.parquet"
    f = pd.read_parquet(
        history,
        columns=["security_id", "trade_date", "observed_trade"],
        filters=[("trade_date", ">=", pd.Timestamp("2025-01-01"))],
    )
    assert f.trade_date.max() < pd.Timestamp("2026-11-26")
    last = f.loc[f.observed_trade].groupby("security_id").trade_date.max()
    notices = pd.read_csv(
        ROOT / "data/processed/a_share_final_holdout_v66/sources/notices/listing_notices.csv"
    )
    notice_days = notices.groupby("security_id").published_on.min()
    paths = [
        p.parent / "positions.parquet"
        for p in (snapshot / "accounts").glob("*/physical_accounting_acceptance.json")
    ]
    if not paths:
        raise ValueError("No audited accounts to inspect")

    def read(path):
        p = pd.read_parquet(
            path, columns=["trade_date", "security_id", "shares", "mark", "value"]
        )
        end = pd.to_datetime(p.trade_date).max()
        p = p.loc[pd.to_datetime(p.trade_date).eq(end) & p.value.ne(0)].copy()
        p["last_observed_trade"] = p.security_id.map(last)
        p["stale_calendar_days"] = (end - pd.to_datetime(p.last_observed_trade)).dt.days
        p["prior_termination_notice"] = p.security_id.map(notice_days).fillna("")
        termination = p.prior_termination_notice.ne("") & p.prior_termination_notice.lt(
            str(end.date())
        )
        p = p.loc[
            p.last_observed_trade.isna()
            | p.stale_calendar_days.ge(30)
            | (termination & p.stale_calendar_days.gt(0))
        ].copy()
        p["account"] = path.parent.name
        return p

    with ThreadPoolExecutor(max_workers=8) as pool:
        candidates = pd.concat(list(pool.map(read, paths)), ignore_index=True)
    candidates.to_csv(snapshot / "stale_inventory_review_candidates.csv", index=False)
    result = dict(
        status="CANDIDATE_REVIEW_ONLY_NOT_PERFORMANCE_ACCEPTANCE",
        audited_accounts_inspected=len(paths),
        candidates=len(candidates),
        securities=sorted(candidates.security_id.unique()),
        source_sha256=digest(__file__),
        holdout_accessed=True,
        missing_quotes_never_infer_corporate_actions=True,
    )
    write_json(snapshot / "stale_inventory_review.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    audit(ap.parse_args().snapshot)
