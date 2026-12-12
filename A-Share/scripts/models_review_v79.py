"""Independent falsification of V78 forest bootstrap date weighting.

Reads the frozen pre-2025 model fits and labels; does not fit or alter models.
"""
import json

import joblib
import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256
from quant_research.model_audit_v76 import training_rows, equal_date_weights
from final_replay_v78 import OLD


def date_draw_counts(dates, weights, seed, n_draws):
    """Replay sklearn's weighted row CDF, then aggregate draws by signal date."""
    _, date_id = np.unique(np.asarray(dates, dtype="datetime64[ns]"), return_inverse=True)
    p = np.array(weights, dtype=np.float64, copy=True)
    p /= p.sum()
    cdf = np.cumsum(p)
    cdf /= cdf[-1]
    rng = np.random.RandomState(seed)
    rows = np.searchsorted(cdf, rng.uniform(size=n_draws), side="right")
    return np.bincount(date_id[rows], minlength=int(date_id.max()) + 1)


def main():
    p = ROOT / "data/processed/a_share_end_to_end_v60/inputs"
    keys = pd.read_parquet(p / "keys.parquet", columns=["trade_date", "known5"])
    dates = keys.trade_date.to_numpy(dtype="datetime64[ns]")
    known = keys.known5.to_numpy(dtype="datetime64[ns]")
    rows_out = []
    for label in ("close5d", "open5d"):
        y = np.load(p / f"{label}.npy", mmap_mode="r")
        idx = training_rows(dates, known, y[:, 0], "2010-01-01", "2025-01-01")
        train_dates = dates[idx]
        expected_weights = equal_date_weights(train_dates)
        _, date_id = np.unique(train_dates, return_inverse=True)
        n_dates = int(date_id.max()) + 1
        for family in ("rf", "extratrees"):
            fit = OLD / "fits" / f"{label}__{family}"
            receipt = json.loads((fit / "receipt.json").read_text())
            require(sha256(fit / "model.joblib") == receipt["model_sha256"], "Frozen model hash mismatch")
            model = joblib.load(fit / "model.joblib")
            require(len(idx) == model._n_samples == receipt["training_rows"], "Training row count mismatch")
            require(np.allclose(expected_weights, model._sample_weight, rtol=2e-14, atol=0), "Stored date weights mismatch")
            require(str(known[idx].max()) == "2024-12-31T00:00:00.000000000", "Unexpected last mature label")
            n_draws = model._n_samples_bootstrap
            for tree_no in (0, 63, 127):
                tree = model.estimators_[tree_no]
                draws = date_draw_counts(train_dates, expected_weights, tree.random_state, n_draws)
                expected = n_draws / n_dates
                chi_ratio = float(np.square(draws - expected).sum() / expected / max(n_dates - 1, 1))
                require(abs(draws.sum() - n_draws) == 0, "Bootstrap draw total mismatch")
                require(chi_ratio < 1.25, f"Realized date-mass imbalance: chi-square/df={chi_ratio:.3f}")
                root_mean = float(np.average(y[idx, 1], weights=expected_weights))
                # The exact replay check also rejects models whose trees ignored the weights.
                chosen = np.random.RandomState(tree.random_state).uniform(size=n_draws)
                cdf = np.cumsum(expected_weights / expected_weights.sum())
                sampled = np.searchsorted(cdf / cdf[-1], chosen, side="right")
                replay_mean = float(np.asarray(y[idx[sampled], 1]).mean())
                require(abs(replay_mean - tree.tree_.value[0, 0, 0]) < 2e-12, "Bootstrap root does not replay")
                rows_out.append(dict(label=label, family=family, tree=tree_no, train_rows=len(idx),
                                     signal_dates=n_dates, draws=n_draws, date_mass_chi2_per_df=chi_ratio,
                                     root_mean_error=abs(replay_mean - tree.tree_.value[0, 0, 0]),
                                     weighted_training_target_mean=root_mean))
    print(json.dumps(dict(status="PASS", models=4, trees_checked=len(rows_out),
                          labels_mature_before_2025=True, models_refit=0, results=rows_out), indent=2))


if __name__ == "__main__":
    main()
