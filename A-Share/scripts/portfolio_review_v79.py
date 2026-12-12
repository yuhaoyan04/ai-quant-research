"""Independent pre-2025 check of the V78 long portfolio market-risk clock."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from strategy_signals_v63 import market_sigma


def independent_sigma(frame: pd.DataFrame, day: str) -> float:
    """Rebuild the 60-session sample volatility through the signal close."""
    data = frame.loc[frame.trade_date.le(day)].sort_values("trade_date")
    returns = pd.to_numeric(data.close) / pd.to_numeric(data.pre_close) - 1
    if len(returns) < 60:
        raise ValueError("Insufficient pre-signal benchmark history")
    return float(returns.iloc[-60:].std(ddof=1))


def audit() -> dict:
    # Restrict the audit input itself to dates before the frozen 2025 cutoff.
    frame = pd.read_parquet(
        ROOT / "data/a_share_full/benchmark_indices.parquet",
        columns=["trade_date", "instrument_id", "close", "pre_close"],
        filters=[
            ("instrument_id", "=", "sh.000300"),
            ("trade_date", ">=", "2019-01-01"),
            ("trade_date", "<", "2025-01-01"),
        ],
    ).sort_values("trade_date")
    dates = ["2024-04-01", "2024-08-01", "2024-12-31"]
    rows = []
    for day in dates:
        expected = independent_sigma(frame, day)
        actual = float(market_sigma(pd.Timestamp(day).date()))
        rows.append({"signal_date": day, "independent_sigma": expected,
                     "production_sigma": actual, "absolute_error": abs(expected - actual)})
    import json
    plan = ROOT / "data/processed/a_share_remaining_audit_v77/detail_plan.json"
    paths = [ROOT / name for name in json.loads(plan.read_text())["accounts"]
             if "/a_share_account_risk_v74/" in name and name.endswith("__control/receipt.json")]
    if len(paths) != 10:
        raise ValueError("Expected ten fixed research accounts")
    refreshes = pd.concat([pd.read_parquet(p.parent / "portfolio_diagnostics.parquet") for p in paths])
    expected_sigma = {d: independent_sigma(frame, str(d)) for d in refreshes.feature_date.unique()}
    errors = (refreshes.market_sigma - refreshes.feature_date.map(expected_sigma)).abs()
    if not (refreshes.feature_date < refreshes.execution_date).all() or not errors.le(1e-14).all():
        raise ValueError("Executed portfolio does not use previous signal-date risk")
    if not np.allclose(refreshes.sum_weight, 1, rtol=0, atol=1e-8):
        raise ValueError("Budget violation")
    cap = np.maximum(.03, 1 / refreshes.candidate_names)
    if not (refreshes.max_weight <= cap + 1e-8).all():
        raise ValueError("Name cap violation")
    if not (refreshes.portfolio_beta <= refreshes.enforced_beta_cap + 1e-7).all():
        raise ValueError("Beta cap violation")
    maximum = max(row["absolute_error"] for row in rows)
    if maximum > 1e-14:
        raise AssertionError(f"V78 market-risk clock differs from independent 60-session rebuild: {maximum}")
    return {"status": "PASS", "source": "CSI 300 daily close/pre_close",
            "window": "60 observed sessions ending on signal date", "cutoff_exclusive": "2025-01-01",
            "checks": rows, "research_accounts": len(paths), "sleeve_refreshes": len(refreshes),
            "name_limit_relaxations": int((cap > .03).sum()),
            "beta_limit_relaxations": int(refreshes.beta_cap_relaxed.sum()),
            "executed_sigma_max_error": float(errors.max()), "max_absolute_error": maximum}


if __name__ == "__main__":
    import json
    print(json.dumps(audit(), indent=2))
