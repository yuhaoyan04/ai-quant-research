"""Descriptive paired block-bootstrap uncertainty; not independent validation."""

from pathlib import Path
import numpy as np
import pandas as pd
from research_portfolio_decisions_v45 import ROOT, P, CFG
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


def paired_interval(base, candidate, *, block=20, draws=1000, seed=42):
    a, b = np.asarray(base, float), np.asarray(candidate, float)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or len(a) < 2
        or block < 1
        or draws < 20
        or not np.isfinite(a + b).all()
    ):
        raise ValueError("Aligned daily paths required")
    n = len(a)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]

    def sh(v, axis):
        return np.sqrt(252) * v.mean(axis=axis) / v.std(axis=axis, ddof=1)

    delta = sh(b[indices], 1) - sh(a[indices], 1)
    return dict(
        observed_delta_sharpe=float(sh(b, 0) - sh(a, 0)),
        lower95=float(np.quantile(delta, 0.025)),
        upper95=float(np.quantile(delta, 0.975)),
    )


def run():
    rows = []
    sources = {}
    for model in CFG["models"]:
        folder = ROOT / CFG["reference"] / f"continuous/{model}__strict_long"
        base = pd.read_parquet(folder / "nav.parquet")
        sources[str(folder.relative_to(ROOT))] = digest(folder / "receipt.json")
        for variant in [*CFG["variants"], "daily_equal", "economic_rank_ties"]:
            path = (
                ROOT
                / "data/processed/a_share_portfolio_frequency_control_v45"
                / f"continuous/{model}__daily_equal"
                if variant == "daily_equal"
                else P / f"continuous/{model}__{variant}"
            )
            if variant == "economic_rank_ties":
                path = (
                    ROOT
                    / f"data/processed/a_share_portfolio_rank_tie_control_v45/continuous/{model}__{variant}"
                )
            f = pd.read_parquet(path / "nav.parquet")
            if not pd.to_datetime(f.trade_date).equals(pd.to_datetime(base.trade_date)):
                raise ValueError("Different account calendar")
            if pd.to_datetime(f.trade_date).max() >= pd.Timestamp("2025-01-01"):
                raise ValueError("Reserved outcome access")
            rows.append(
                dict(
                    model=model,
                    variant=variant,
                    **paired_interval(base["return"], f["return"]),
                )
            )
            sources[str(path.relative_to(ROOT))] = digest(path / "receipt.json")
    pd.DataFrame(rows).to_csv(P / "paired_uncertainty.csv", index=False)
    write_json(
        P / "paired_uncertainty.json",
        dict(
            block_sessions=20,
            draws=1000,
            seed=42,
            holdout_accessed=False,
            posthoc_descriptive_only=True,
            multiple_comparisons_adjusted=False,
            independent_validation=False,
            input_receipt_sha256=sources,
            source_sha256=digest(Path(__file__)),
            files={"paired_uncertainty.csv": digest(P / "paired_uncertainty.csv")},
        ),
    )
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
