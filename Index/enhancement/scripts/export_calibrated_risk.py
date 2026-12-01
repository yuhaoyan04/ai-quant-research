"""Export the calibrated factorized risk inputs for CSI 1000 optimization."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT, TRADING_YEAR
from compare_factor_risk import DEFAULT_D, DEFAULT_F, MODELS, risk_inputs
from export_factor_covariance import BASELINE, HISTORICAL_INPUTS, loadings, portfolio_variance


def paired_test(report, candidate):
    fields = ["model", "F", "D"]
    scores = pd.read_parquet(report / "paired_losses.parquet").query("split == 'test' and observations > 0")
    baseline = scores.loc[(scores[fields] == ["base", DEFAULT_F, DEFAULT_D]).all(axis=1)]
    selected = scores.loc[(scores[fields] == [candidate[k] for k in fields]).all(axis=1)]
    joined = selected.merge(baseline, on=["risk_date", "target"], suffixes=("_new", "_base"), validate="one_to_one")
    rng = np.random.default_rng(20261129)
    result = {}
    for target, rows in joined.groupby("target", sort=True):
        rows = rows.sort_values("risk_date")
        difference = (rows["qlike_new"] - rows["qlike_base"]).to_numpy()
        n = len(difference)
        starts = rng.integers(n, size=(4000, (n + 2) // 3))
        idx = (starts[:, :, None] + np.arange(3)).reshape(4000, -1)[:, :n] % n
        confidence = np.quantile(difference[idx].mean(axis=1), [0.025, 0.975])
        result[target] = {"months": n, "mean_loss_change": float(difference.mean()),
                          "approximate_95pct_interval": confidence.tolist()}
    return result


def write_inputs(root, weights, names, rows, fs, ds, choice):
    stocks, matrices, dates, stats = [], [], [], []
    for date, basket in weights.groupby("next_session", sort=True):
        basket = basket.sort_values("instrument_id").set_index("instrument_id", verify_integrity=True)
        dated = rows[date]
        ix = dated.index.get_indexer(basket.index)
        if len(ix) != 1000 or (ix < 0).any():
            raise ValueError(f"Missing calibrated risk inputs for {date}")
        selected = dated.iloc[ix]
        b = loadings(selected, names)
        f = fs[date][choice["F"]]
        d = ds[date][choice["D"]][ix]
        if not np.isfinite(d).all() or not (d > 0).all() or np.linalg.eigvalsh(f).min() < -1e-12:
            raise ValueError(f"Invalid covariance inputs for {date}")
        common, specific = portfolio_variance(basket["benchmark_weight"].to_numpy(), b, f, d)
        exposure = pd.DataFrame(b, index=basket.index, columns=names)
        exposure["risk_date"] = date
        exposure["weight_as_of"] = basket["weight_as_of"]
        exposure["benchmark_weight"] = basket["benchmark_weight"]
        exposure["security_id"] = selected["security_id"]
        for column in ("weight_publication_before_execution_verified", "execution_membership_verified"):
            exposure[column] = basket[column]
        exposure["specific_variance_daily"] = d
        stocks.append(exposure.reset_index())
        dates.append(date)
        matrices.append(f)
        stats.append((date, len(ix), np.sqrt(TRADING_YEAR * (common + specific))))
    pd.concat(stocks, ignore_index=True).to_parquet(root / "stock_inputs.parquet", index=False)
    np.savez_compressed(root / "factor_covariances.npz", risk_dates=dates, factors=names, covariance_daily=np.stack(matrices))
    pd.DataFrame(stats, columns=["risk_date", "constituents", "benchmark_predicted_volatility_annual"]).to_csv(
        root / "monthly_risk.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=PROJECT / "data/risk")
    parser.add_argument("--weights", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidate = json.loads((args.analysis / "selection.json").read_text())["stages"][-1]
    test = paired_test(args.analysis, candidate)
    if set(test) != {"stock", "active"}:
        raise ValueError("Missing held-out risk metrics")
    promoted = all(target["mean_loss_change"] < 0 for target in test.values())
    choice = ({k: candidate[k] for k in ("model", "F", "D")} if promoted
              else {"model": "base", "F": DEFAULT_F, "D": DEFAULT_D})
    weights = pd.read_parquet(args.weights)
    dates = sorted(weights["next_session"].unique())
    alias = json.loads(HISTORICAL_INPUTS.read_text())["historical_price_code_mapping"]
    names, rows, fs, ds = risk_inputs(args.models / MODELS[choice["model"]], dates, alias)
    args.output.mkdir(parents=True)
    write_inputs(args.output, weights, names, rows, fs, ds, choice)
    receipt = {"optimizer_default": choice, "validation_candidate": candidate,
               "held_out_test": test, "adopted": promoted, "forecast_dates": len(dates),
               "first_date": dates[0], "last_date": dates[-1], "annualization_sessions": TRADING_YEAR}
    (args.output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
