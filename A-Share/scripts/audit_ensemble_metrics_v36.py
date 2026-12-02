"""Recompute every ensemble performance metric directly from immutable NAV."""

from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.research_review import digest, verify_cached_bundle
from research_model_ensemble_v36 import CFG, P, load
from analyze_framework_review_v35 import metrics
from fit_rich_factor_study import write_json
from research_review_platform_v35 import require_review_runtime


def run():
    require_review_runtime()
    checked = []
    roots = [P / f"fold_{y}/backtest" for y in CFG["folds"]] + [
        P / "continuous/backtest"
    ]
    for root in roots:
        manifest = load(root / "runs/manifest.json")
        verify_cached_bundle(root / "runs", manifest)
        for row in pd.read_csv(root / "runs/summary.csv").itertuples():
            path = root / "runs" / row.strategy / "nav.parquet"
            n = pd.read_parquet(path, columns=["trade_date", "nav", "return"])
            dates = pd.DatetimeIndex(n.trade_date)
            r = (
                n.nav.to_numpy() / np.r_[row.initial_cash_cny, n.nav.to_numpy()[:-1]]
                - 1
            )
            np.testing.assert_allclose(r, n["return"], atol=1e-14, rtol=0)
            stat = metrics(r, (dates[-1] - pd.Timestamp(row.start)).days)
            for field in ["sharpe", "cagr", "calmar", "max_drawdown"]:
                np.testing.assert_allclose(
                    stat[field], getattr(row, field), atol=1e-10, rtol=1e-10
                )
            checked.append(
                dict(
                    root=str(root.relative_to(P)),
                    strategy=row.strategy,
                    nav_sha256=digest(path),
                )
            )
    if len(checked) != 80:
        raise ValueError("Missing ensemble metrics audit cases")
    write_json(
        P / "metrics_audit.json",
        dict(
            holdout_accessed=False,
            cases=len(checked),
            checks=checked,
            source_sha256=digest(Path(__file__)),
            definition="Initial 100m NAV included; chronological calendar CAGR, sample daily zero-risk-free Sharpe, maximum drawdown and Calmar independently recomputed.",
        ),
    )
    print("All 80 ensemble NAV metrics independently reproduced", flush=True)


if __name__ == "__main__":
    run()
