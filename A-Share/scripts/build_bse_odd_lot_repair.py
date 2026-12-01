"""Recover Beijing zero-volume bars only when the raw amount implies one share count."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from build_bse_5m_archive import RAW, START
from build_intraday_5m_qfq import DAY_KEYS, DEFAULT as FIVE, META, MINUTE_ROOT, save_json, save_parquet
from build_minute_fallback_5m import reconcile_bars, restore_odd_lots
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


OUTPUT = MINUTE_ROOT / "acceptance_candidates/bse_odd_lots"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backlog", type=Path, default=FIVE / "acceptance_backlog.parquet")
    args = parser.parse_args()
    with exclusive_lock(OUTPUT / ".build.lock"):
        request = OUTPUT / "requested.parquet"
        if not request.is_file():
            backlog = pd.read_parquet(args.backlog)
            eligible = (backlog["trade_date"].ge(START) & backlog["instrument_id"].str.startswith("bj.")
                        & backlog["reason"].eq("invalid_bar"))
            save_parquet(request, backlog.loc[eligible, DAY_KEYS])
        plan = pd.read_parquet(request)
        fields = [*DAY_KEYS, *META, "close", "volume", "amount"]
        daily = pd.read_parquet(MINUTE_ROOT / "daily/year=2026/data.parquet", columns=fields)
        plan["trade_date"] = plan["trade_date"].astype(daily["trade_date"].dtype)
        targets = daily.merge(plan, on=DAY_KEYS, validate="one_to_one")
        totals = {"requested": len(targets), "accepted": 0, "recovered_bars": 0}
        for instrument, quotes in targets.groupby("instrument_id", sort=True):
            path = RAW / "by_instrument" / f"{instrument}.parquet"
            if not path.is_file():
                continue
            raw = pd.read_parquet(path)
            raw["trade_date"] = raw["timestamp"].dt.normalize().astype(quotes["trade_date"].dtype)
            raw = raw.loc[raw["trade_date"].isin(quotes["trade_date"])].copy()
            previous_shares = raw["shares"].copy()
            raw["shares"] = restore_odd_lots(raw)
            repaired = raw.loc[raw["shares"].ne(previous_shares), [*DAY_KEYS, "timestamp", "shares", "amount", "low", "high"]]
            if repaired.empty:
                continue
            quotes = quotes.merge(repaired[DAY_KEYS].drop_duplicates(), on=DAY_KEYS, validate="one_to_one")
            bars, audit, _ = reconcile_bars(raw, quotes, 5, sparse=False)
            if audit.empty:
                continue
            repaired = repaired.merge(audit[DAY_KEYS], on=DAY_KEYS, validate="many_to_one")
            dest = OUTPUT / instrument
            save_parquet(dest / "bars.parquet", bars)
            save_parquet(dest / "endpoints.parquet", audit)
            save_parquet(dest / "recovered_shares.parquet", repaired)
            digest = sha256_file(path)
            save_json(dest / "manifest.json", {"input_digest": digest, "source": str(path),
                      "matched_stock_days": len(audit), "recovered_share_bars": len(repaired),
                      "method": "unique integer shares below 100 consistent with the observed amount and price interval"})
            totals["accepted"] += len(audit)
            totals["recovered_bars"] += len(repaired)
        save_json(OUTPUT / "progress.json", {**totals, "state": "pass_finished"})
    print(totals, flush=True)


if __name__ == "__main__":
    main()
