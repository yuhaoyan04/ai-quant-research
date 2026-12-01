"""Training-model usage and score-style diagnostics, without changing selections."""

import json
import joblib
import numpy as np
import pandas as pd
from quant_research.close1d_baselines import daily_slices
from quant_research.experiment_registry import sha256_file as sha
from quant_research.ingest import ROOT
from build_close5d_sharpe_scores import ranks
from fit_rich_factor_study import P, CFG, OLD, predictions, write_json


def run():
    fingerprint = {
        "source_sha256": sha(ROOT / "scripts/inspect_rich_factor_models.py"),
        "inputs_sha256": sha(P / "inputs/manifest.json"),
        "model_receipts": {
            str(path): sha(path)
            for root in (P, OLD)
            for path in sorted((root / "fit_cache").glob("*.json"))
        },
    }
    receipt = P / "model_diagnostics_receipt.json"
    if receipt.exists():
        old = json.loads(receipt.read_text())
        assert old["fingerprint"] == fingerprint
        for path, digest in old["files"].items():
            assert sha(P / path) == digest
        print("Existing model and style diagnostics verified", flush=True)
        return
    m = json.loads((P / "inputs/manifest.json").read_text())
    catalog = json.loads((ROOT / CFG["features"] / "catalog.json").read_text())[
        "computed"
    ]
    families = {r["name"]: r["family"] for r in catalog}
    rows = []
    for f in ("base", "pool", "full", "pruned"):
        root = OLD if f in ("base", "pool") else P
        for model in (
            "ols",
            "ridge",
            "lasso",
            "elasticnet",
            "rf",
            "extratrees",
            "xgboost",
        ):
            path = root / "models" / f"{f}_{model}.joblib"
            r = json.loads((root / "fit_cache" / f"{f}_{model}.json").read_text())
            assert sha(path) == r["model_sha256"]
            fitted = joblib.load(path)
            values = (
                fitted.coef_
                if hasattr(fitted, "coef_")
                else fitted.feature_importances_
            )
            assert len(values) == len(m["pools"][f])
            for name, value in zip(m["pools"][f], values, strict=True):
                rows.append(
                    dict(
                        pool=f,
                        model=model,
                        factor=name,
                        family=families[name],
                        fitted_value=float(value),
                        absolute_value=float(abs(value)),
                        origin=(
                            "inherited_61"
                            if name in m["pools"]["base"]
                            else "prior_32" if name in m["pools"]["pool"] else "new_168"
                        ),
                        measure=(
                            "rankx_coefficient"
                            if hasattr(fitted, "coef_")
                            else "in_sample_impurity_gain"
                        ),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(P / "fitted_feature_usage.csv", index=False)
    grouped = df.groupby(
        ["pool", "model", "family"], as_index=False
    ).absolute_value.sum()
    grouped["absolute_usage_share"] = grouped.absolute_value / grouped.groupby(
        ["pool", "model"]
    ).absolute_value.transform("sum")
    grouped.to_csv(P / "fitted_family_usage.csv", index=False)
    # This is a style correlation, not a causal factor contribution or out-of-sample importance.
    ctx = np.load(P / "inputs/context.npz")
    dates = ctx["test_dates"]
    x = np.load(P / "inputs/test.npy")
    styles = [
        "log_float_mcap",
        "volatility_60d",
        "amount_mean_20d",
        "momentum_20d",
        "book_to_price_mrq",
        "turnover_mean_20d",
    ]
    cols = [m["pools"]["full"].index(n) for n in styles]
    pred = predictions()
    models = [
        f"{f}_{model}"
        for f in ("base", "pool", "full", "pruned")
        for model in ("ridge", "rf", "xgboost", "ic_weight")
    ]
    raw = ranks(np.column_stack([pred[n] for n in models]), dates)
    final = ranks(raw + 0.65 * ctx["risk"][:, None], dates)
    sums = {kind: np.zeros((len(models), len(styles))) for kind in ("raw", "final")}
    counts = {kind: np.zeros_like(v) for kind, v in sums.items()}
    for day in daily_slices(dates):
        s = x[day][:, cols]
        s = s - s.mean(axis=0)
        sv = (s * s).sum(axis=0)
        for kind, values in [("raw", raw), ("final", final)]:
            a = values[day]
            a = a - a.mean(axis=0)
            den = np.sqrt((a * a).sum(axis=0)[:, None] * sv[None, :])
            corr = np.divide(a.T @ s, den, out=np.full_like(den, np.nan), where=den > 0)
            sums[kind] += np.nan_to_num(corr)
            counts[kind] += np.isfinite(corr)
    result = []
    for kind in sums:
        mean = np.divide(
            sums[kind],
            counts[kind],
            out=np.full_like(sums[kind], np.nan),
            where=counts[kind] > 0,
        )
        for i, n in enumerate(models):
            for j, s in enumerate(styles):
                result.append(
                    dict(
                        model=n,
                        score=kind,
                        style=s,
                        mean_cross_section_rank_correlation=mean[i, j],
                        dates=int(counts[kind][i, j]),
                    )
                )
    pd.DataFrame(result).to_csv(P / "score_style_correlations.csv", index=False)
    write_json(
        receipt,
        {
            "fingerprint": fingerprint,
            "files": {
                n: sha(P / n)
                for n in [
                    "fitted_feature_usage.csv",
                    "fitted_family_usage.csv",
                    "score_style_correlations.csv",
                ]
            },
            "holdout_accessed": False,
        },
    )
    print("Model usage and style diagnostics complete", flush=True)


if __name__ == "__main__":
    run()
