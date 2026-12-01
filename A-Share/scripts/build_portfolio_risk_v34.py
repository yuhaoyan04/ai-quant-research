"""Causal risk/ADV cache; all rolling inputs end on the signal day."""

import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from fit_rich_factor_study import write_json

OUT = ROOT / "data/processed/a_share_portfolio_execution_v34"


def run():
    path = OUT / "risk_inputs.npz"
    if (OUT / "risk_manifest.json").exists():
        return
    OUT.mkdir(exist_ok=True)
    daily = ROOT / "data/processed/a_share_repaired_research_v24"
    m = json.loads((daily / "manifest.json").read_text())
    frames = []
    for year in range(2019, 2025):
        part = f"daily/year={year}/data.parquet"
        assert sha(daily / part) == m["partitions"][part]["sha256"]
        frames.append(
            pq.ParquetFile(daily / part)
            .read(columns=["trade_date", "security_id", "amount", "qfq_return_1d"])
            .to_pandas()
        )
    f = pd.concat(frames, ignore_index=True)
    assert pd.to_datetime(f.trade_date).max() < pd.Timestamp("2025-01-01")
    r = f.pivot(
        index="trade_date", columns="security_id", values="qfq_return_1d"
    ).sort_index()
    a = (
        f.pivot(index="trade_date", columns="security_id", values="amount")
        .reindex(index=r.index, columns=r.columns)
        .fillna(0)
        .clip(lower=0)
    )
    raw = r.to_numpy().clip(-0.30, 0.30)
    market = np.nanmedian(raw, axis=1)
    values = np.where(np.isfinite(raw), raw, market[:, None])
    p = pd.DataFrame(values, index=r.index, columns=r.columns)
    sigma = p.rolling(60, min_periods=60).std(ddof=1).clip(lower=0.01)
    market_s = pd.Series(market, index=r.index)
    mv = market_s.rolling(60, min_periods=60).var(ddof=1).clip(lower=0.000025)
    cov = p.mul(market_s, axis=0).rolling(60, min_periods=60).mean() - p.rolling(
        60, min_periods=60
    ).mean().mul(market_s.rolling(60, min_periods=60).mean(), axis=0)
    cov *= 60 / 59  # Convert the rolling product covariance to sample covariance.
    beta = (0.5 + 0.5 * cov.div(mv, axis=0)).clip(lower=0, upper=2)
    residual = (sigma**2 - 2 * beta * cov + beta.pow(2).mul(mv, axis=0)).clip(
        lower=0.00005
    )
    adv = a.rolling(20, min_periods=10).median()
    old_positive = a.where(a.gt(0)).rolling(60, min_periods=1).median()
    adv_fallback = adv.isna() | adv.le(0)
    adv = adv.where(~adv_fallback, old_positive).fillna(0)
    np.savez_compressed(
        path,
        dates=r.index.to_numpy(dtype="datetime64[D]"),
        names=r.columns.to_numpy(dtype=str),
        sigma=sigma.to_numpy(dtype=np.float32),
        beta=beta.to_numpy(dtype=np.float32),
        residual=residual.to_numpy(dtype=np.float32),
        market_variance=mv.to_numpy(dtype=float),
        adv=adv.to_numpy(dtype=np.float64),
        adv_fallback=adv_fallback.to_numpy(dtype=bool),
    )
    write_json(
        OUT / "risk_manifest.json",
        dict(
            holdout_accessed=False,
            start="2019-01-01",
            end_exclusive="2025-01-01",
            input_sha256=sha(daily / "manifest.json"),
            cache_sha256=sha(path),
            lookback=60,
            adv_lookback=20,
            missing_returns="contemporaneous market median proxy",
            return_clip=[-0.3, 0.3],
            source_clock="each risk estimate uses observations no later than its row date",
        ),
    )
    print("Risk and daily liquidity cache ready", len(r), len(r.columns), flush=True)


if __name__ == "__main__":
    run()
