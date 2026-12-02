"""Evaluation-only diagnostics; never feed test labels back to calibration."""

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata
from quant_research.close1d_baselines import daily_slices
from quant_research.research_review import digest, verify_cached_bundle
from research_advanced_pipeline_v37 import CFG, P, P32, load
from fit_rich_factor_study import write_json


def run():
    source = P / "continuous/scores"
    m = load(source / "manifest.json")
    verify_cached_bundle(source, m)
    fingerprint = dict(
        code=digest(Path(__file__)),
        scores=digest(source / "manifest.json"),
        context=digest(P32 / "inputs/manifest.json"),
    )
    receipt = P / "prediction_diagnostics_receipt.json"
    if receipt.exists():
        saved = load(receipt)
        if saved["fingerprint"] != fingerprint:
            raise ValueError("Diagnostic version changed")
        verify_cached_bundle(P, saved)
        return
    names = CFG["sources"]
    table = pq.ParquetFile(source / "scores.parquet").read(
        columns=[
            "security_id",
            "trade_date",
            *[name + "_raw_score" for name in names],
            *[name + "_score" for name in names],
        ]
    )
    dates = table["trade_date"].to_numpy()
    ids = table["security_id"].to_numpy()
    ctx = np.load(P32 / "inputs/context.npz")
    first = np.searchsorted(ctx["dates"], np.datetime64("2020-01-01"))
    if not np.array_equal(dates, ctx["dates"][first:]):
        raise ValueError("Advanced prediction keys changed")
    y = ctx["y5"][first:]
    raw = np.column_stack([table[n + "_raw_score"].to_numpy() for n in names])
    score = np.column_stack([table[n + "_score"].to_numpy() for n in names])
    if not np.isfinite(raw).all() or not np.isfinite(score).all():
        raise ValueError("Nonfinite advanced forecast")
    rows = []
    for sl in daily_slices(dates):
        for calibrated, base in [
            ("xgb_scale", "xgb"),
            ("xgb_curve", "xgb"),
            ("ridge_curve", "ridge"),
        ]:
            ci, bi = names.index(calibrated), names.index(base)
            np.testing.assert_array_equal(score[sl, ci], score[sl, bi])
            if abs(raw[sl, ci].mean()) > 1e-12:
                raise ValueError(
                    "Calibrated relative-return output is not cross-section centered"
                )
        valid = np.isfinite(y[sl])
        if valid.sum() < 30:
            continue
        actual = y[sl][valid]
        centered = actual - actual.mean()
        rank = rankdata(
            np.c_[raw[sl][valid], score[sl][valid], actual], axis=0, method="average"
        )
        z = rank - rank.mean(axis=0)
        den = np.sqrt((z * z).sum(axis=0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ic = (z[:, :-1].T @ z[:, -1]) / (den[:-1] * den[-1])
        for i, name in enumerate(names):
            top = np.lexsort((ids[sl], -score[sl, i]))[:200]
            tail = y[sl][top]
            available = np.isfinite(tail)
            rows.append(
                dict(
                    date=str(np.datetime64(dates[sl.start], "D")),
                    model=name,
                    raw_rank_ic=ic[i],
                    score_rank_ic=ic[len(names) + i],
                    mse=float(np.mean((raw[sl, i][valid] - centered) ** 2)),
                    prediction_mean=float(raw[sl, i].mean()),
                    top200_predicted_relative=float(
                        np.mean(raw[sl, i][top][available])
                    ),
                    top200_actual_relative=float(
                        np.mean(tail[available]) - actual.mean()
                    ),
                    top200_coverage=float(available.mean()),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_parquet(P / "prediction_daily.parquet", index=False)
    frame.groupby("model").mean(numeric_only=True).reset_index().to_csv(
        P / "prediction_summary.csv", index=False
    )
    write_json(
        receipt,
        dict(
            fingerprint=fingerprint,
            holdout_accessed=False,
            files={
                n: digest(P / n)
                for n in ["prediction_daily.parquet", "prediction_summary.csv"]
            },
            scope="Test labels are evaluation-only; top200 formed before checking label validity; overlapping 5d gross diagnostics are not compounded NAV.",
        ),
    )
    print(
        "Advanced forecast and calibration diagnostics passed",
        len(names),
        "sources",
        flush=True,
    )


if __name__ == "__main__":
    run()
