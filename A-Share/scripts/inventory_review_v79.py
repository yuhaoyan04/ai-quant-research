"""Reconcile observed daily position changes, including absent rows on carry days."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from audit_remaining_v77 import readflows
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require


def check_inventory(dates, positions, changes):
    calendar = pd.Index(dates)
    require(len(calendar) and calendar.is_unique and calendar.is_monotonic_increasing, "Invalid NAV calendar")
    keys = ["security_id", "trade_date"]
    require(not positions.duplicated(keys).any(), "Duplicate position")
    for frame in (positions, changes):
        require(frame.security_id.notna().all() and frame.trade_date.isin(calendar).all(), "Unmapped ledger row")
        require(np.isfinite(frame.shares).all() and frame.shares.mod(1).eq(0).all(), "Invalid share count")
    today = positions[keys + ["shares"]].copy()
    prior = today.loc[today.trade_date.ne(calendar[-1])].copy()
    prior.trade_date = prior.trade_date.map(dict(zip(calendar[:-1], calendar[1:])))
    prior.shares *= -1
    differences = pd.concat([today, prior, changes.assign(shares=-changes.shares)], ignore_index=True)
    residual = differences.groupby(keys).shares.sum()
    require(residual.eq(0).all(), "Daily shares differ from fills and deliveries")


def check_account(receipt):
    folder = (ROOT / receipt).parent
    record = json.loads((folder / "receipt.json").read_text())
    require(not record.get("holdout_accessed", False) and "holdout" not in receipt, "Reserved account")
    dates = pd.read_parquet(folder / "nav.parquet", columns=["trade_date"]).trade_date
    require(str(dates.max()) < "2025-01-01", "Reserved dates")
    p = pd.read_parquet(folder / "positions.parquet", columns=["security_id", "trade_date", "shares"])
    trades = pd.read_parquet(folder / "fills.parquet", columns=["security_id", "trade_date", "side", "shares"])
    require(trades.side.isin(["buy", "sell"]).all(), "Unknown side")
    trades.shares *= np.where(trades.side.eq("buy"), 1, -1)
    flows = readflows(folder)
    changes = [trades.drop(columns="side")]
    if not flows.empty:
        changes.append(flows[["security_id", "trade_date", "inventory_delta"]].rename(columns={"inventory_delta": "shares"}))
    check_inventory(dates, p, pd.concat(changes, ignore_index=True))
    return len(dates), len(p), len(trades)


def main():
    source = ROOT / "data/processed/a_share_remaining_audit_v77/plan.json"
    accounts = json.loads(source.read_text())["accounts"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        totals = np.asarray(list(pool.map(check_account, accounts))).sum(axis=0)
    print(json.dumps(dict(accounts=len(accounts), account_days=int(totals[0]), position_rows=int(totals[1]), fills=int(totals[2]))))


if __name__ == "__main__":
    main()
