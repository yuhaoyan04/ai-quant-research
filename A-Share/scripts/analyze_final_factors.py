"""Train-only IC grouping and honest out-of-train factor-label diagnostics."""

import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.multifold_protocol import training_ic_buckets
from quant_research.close1d_baselines import daily_slices, spearman_columns
from fit_final_multifold import CFG, P
from fit_rich_factor_study import write_json


def run():
    out = P / "factor_diagnostics"
    out.mkdir(exist_ok=True)
    m = json.loads((P / "inputs/manifest.json").read_text())
    names = m["factor_columns"]
    ctx = np.load(P / "inputs/context.npz")
    x = np.load(P / "inputs/rankx.npy")
    results = []
    stock = []
    assignments = []
    coverage = []
    chosen = [
        "earnings_yield_ttm",
        "log_float_mcap",
        "momentum_20d",
        "volatility_60d",
        "amihud_20d",
        "roe_proxy",
    ]
    for year in CFG["folds"]:
        mean = np.array(
            json.loads((P / f"fold_{year}/fit_cache/factor.json").read_text())[
                "mean_train_ic"
            ]
        )
        first = m["folds"][str(year)]["first"]
        dates = ctx["dates"][first:]
        y = ctx["y5"][first:]
        weights = []
        labels = []
        for kind, absolute in [("signed_ic", False), ("abs_ic_aligned", True)]:
            groups = training_ic_buckets(mean, absolute=absolute)
            for j, name in enumerate(names):
                assignments.append(
                    dict(
                        fold=year,
                        kind=kind,
                        factor=name,
                        train_ic=mean[j],
                        bucket=int(groups[j]) + 1,
                        direction=float(np.sign(mean[j])),
                    )
                )
            for g in range(10):
                mask = groups == g
                w = np.zeros(len(names))
                w[mask] = (np.sign(mean[mask]) if absolute else 1) / mask.sum()
                weights.append(w)
                labels.append((kind, g + 1))
        with threadpool_limits(limits=8):
            scores = x[first:] @ np.column_stack(weights)
        for sl in daily_slices(dates):
            yy = y[sl]
            valid = np.isfinite(yy)
            day = str(dates[sl.start])
            vv = int(valid.sum())
            if vv < 30:
                continue
            base = float(yy[valid].mean())
            ic = spearman_columns(scores[sl], yy, 30)
            for j, (kind, bucket) in enumerate(labels):
                ix = np.argsort(-scores[sl, j], kind="stable")[:200]
                ok = np.isfinite(yy[ix])
                results.append(
                    dict(
                        fold=year,
                        trade_date=day,
                        kind=kind,
                        bucket=bucket,
                        ic=ic[j],
                        top200_forward_excess=(
                            float(yy[ix][ok].mean() - base) if ok.any() else np.nan
                        ),
                        top200_coverage=float(ok.mean()),
                    )
                )
            for name in chosen:
                j = names.index(name)
                values = x[first + sl.start : first + sl.stop, j] * np.sign(mean[j])
                # Bin assignments use all contemporary stocks; tied scores share a bin.
                bins = np.clip(np.floor((values + 1) * 5).astype(int), 0, 9)
                for g in range(10):
                    selected = bins == g
                    ok = selected & valid
                    stock.append(
                        dict(
                            fold=year,
                            factor=name,
                            trade_date=day,
                            decile=g + 1,
                            forward_excess=(
                                float(yy[ok].mean() - base) if ok.any() else np.nan
                            ),
                            stocks=int(selected.sum()),
                            valid_labels=int(ok.sum()),
                        )
                    )
        for yyear in range(2010, 2025):
            if year != 2020:
                break
            ix = pd.DatetimeIndex(ctx["dates"]).year == yyear
            coverage.append(
                dict(
                    year=yyear,
                    eligible_rows=int(ix.sum()),
                    finite_1d=int(np.isfinite(ctx["y1"][ix]).sum()),
                    finite_5d=int(np.isfinite(ctx["y5"][ix]).sum()),
                    nan_inputs=0 if np.isfinite(x[ix]).all() else -1,
                )
            )
        print("Factor diagnostics fold", year, flush=True)
    pd.DataFrame(results).to_parquet(out / "ic_bucket_daily.parquet", index=False)
    pd.DataFrame(stock).to_parquet(out / "stock_decile_daily.parquet", index=False)
    pd.DataFrame(assignments).to_csv(out / "training_assignments.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "label_coverage.csv", index=False)
    a = (
        pd.DataFrame(results)
        .groupby(["fold", "kind", "bucket"])[
            ["ic", "top200_forward_excess", "top200_coverage"]
        ]
        .mean()
        .reset_index()
    )
    a.to_csv(out / "ic_bucket_folds.csv", index=False)
    a.groupby(["kind", "bucket"])[["ic", "top200_forward_excess"]].agg(
        ["median", "min", "max"]
    ).to_csv(out / "ic_bucket_summary.csv")
    b = (
        pd.DataFrame(stock)
        .groupby(["fold", "factor", "decile"])
        .forward_excess.mean()
        .reset_index()
    )
    b.to_csv(out / "stock_decile_folds.csv", index=False)
    b.groupby(["factor", "decile"]).forward_excess.agg(["median", "min", "max"]).to_csv(
        out / "stock_decile_summary.csv"
    )
    write_json(
        out / "manifest.json",
        dict(
            holdout_accessed=False,
            selection="training IC only",
            future_labels_never_used_for_bucket_membership=True,
            returns="five-session forward excess label means; overlapping, gross diagnostic only; no compounding or tradable NAV claim",
            representative_factors=chosen,
        ),
    )


if __name__ == "__main__":
    run()
