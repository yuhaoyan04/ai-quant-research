"""Evaluation-only forecast calibration using held closing weights and next returns."""

from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.portfolio_risk_inputs import read_risk_inputs
from quant_research.statistical_risk import read_statistical_risk, portfolio_variance
from quant_research.research_review import digest
from research_advanced_pipeline_v37 import P, P34, load
from fit_rich_factor_study import write_json


def run():
    pca = read_statistical_risk(P / "statistical_risk.npz")
    legacy = read_risk_inputs(P34 / "risk_inputs.npz")
    records = []
    for phase, base in [("initial", P), ("units", P / "return_units_followup")]:
        results = pd.read_csv(base / "continuous_results.csv")
        for row in results.loc[results.execution.eq("volume_impact")].itertuples():
            path = base / "continuous/backtest/runs" / row.strategy
            n = pd.read_parquet(path / "nav.parquet")
            days = pd.DatetimeIndex(n.trade_date)
            future = dict(zip(days, n["return"].shift(-1)))
            field = (
                "statistical_risk_source_date"
                if row.allocation.startswith("pca")
                else "qp_risk_source_date"
            )
            clocks = dict(zip(days, pd.to_datetime(n[field])))
            positions = pd.read_parquet(
                path / "positions.parquet",
                columns=["trade_date", "security_id", "weight"],
            )
            forecast = []
            realized = []
            for day, g in positions.groupby("trade_date"):
                when = pd.Timestamp(day)
                source = clocks.get(when)
                r = future.get(when)
                if pd.isna(source) or not np.isfinite(r):
                    continue
                if row.allocation.startswith("pca"):
                    b, d, _ = pca.at(source, list(g.security_id))
                else:
                    est = legacy.at(source, list(g.security_id))
                    b = est["beta"][:, None] * np.sqrt(est["market_variance"])
                    d = est["residual"]
                forecast.append(portfolio_variance(g.weight.to_numpy(), b, d))
                realized.append(r)
            forecast = np.asarray(forecast)
            realized = np.asarray(realized)
            observed = np.var(realized, ddof=1)
            records.append(
                dict(
                    phase=phase,
                    model=row.model,
                    allocation=row.allocation,
                    days=len(forecast),
                    rms_forecast_annual_volatility=float(
                        np.sqrt(252 * np.mean(forecast))
                    ),
                    aligned_realized_annual_volatility=float(np.sqrt(252 * observed)),
                    variance_ratio=float(observed / np.mean(forecast)),
                )
            )
    pd.DataFrame(records).to_csv(P / "risk_forecast_calibration.csv", index=False)
    write_json(
        P / "risk_forecast_calibration_notes.json",
        dict(
            holdout_accessed=False,
            source_sha256=digest(Path(__file__)),
            definition="Same decision-known covariance evaluated on actual closing stock weights at d, compared with account return d+1; evaluation only. RMS sigma, not mean sigma. Next-day late rebalance/costs and corporate-action proxies prevent an exact forecast-error identity.",
            file_sha256=digest(P / "risk_forecast_calibration.csv"),
        ),
    )
    print(
        "Decision-known risk forecast calibration checked",
        len(records),
        "accounts",
        flush=True,
    )


if __name__ == "__main__":
    run()
