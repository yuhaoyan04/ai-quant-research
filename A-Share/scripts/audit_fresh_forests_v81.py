"""Independently check all freshly saved forests before their scores enter replay."""
import json
import joblib
import numpy as np
from quant_research.strict_integrity import require, sha256, verify_files
from quant_research.model_audit_v76 import training_rows, equal_date_weights, replay_bootstrap
from train_research_v81 import context
from rebuild_research_v81 import B, save


def main():
    receipt = json.loads((B / "fit_acceptance.json").read_text())
    require(receipt["status"] == "PASS" and receipt["models"] == 40, "Missing fresh fits")
    c = context()
    checks = []
    for fit in receipt["results"]:
        label, year, family, depth = fit["task"]
        folder = B / "fits" / f"{label}_{year}_{family}_d{depth}"
        verify_files(folder, fit["files"], workers=1)
        model = joblib.load(folder / "model.joblib")
        idx = training_rows(c["dates"], c["known"], c["y"][label][:, 0], "2010-01-01", f"{year}-01-01")
        weights = equal_date_weights(c["dates"][idx])
        require(len(idx) == fit["train_rows"] == model._n_samples, "Fresh forest training mask differs")
        require(np.allclose(weights, model._sample_weight, rtol=2e-14, atol=0), "Fresh date weights differ")
        require(model.n_features_in_ == 61 and len(model.estimators_) == 128, "Fresh forest schema differs")
        require(model.max_depth == depth and model.random_state == 42 and model.max_samples == .1, "Fresh controls differ")
        require(c["known"][idx].max() < np.datetime64(f"{year}-01-01"), "Immature training outcome")
        errors = []
        for number in [0, 127]:
            tree = model.estimators_[number]
            reference = replay_bootstrap(weights, c["y"][label][idx, 1], tree.random_state, model._n_samples_bootstrap)
            error = abs(reference["mean"] - tree.tree_.value[0, 0, 0])
            require(reference["unique"] == tree.tree_.n_node_samples[0] and error < 2e-12,
                    "Fresh weighted bootstrap root mismatch")
            require(tree.tree_.max_depth <= depth, "Tree exceeds declared depth")
            errors.append(error)
        test = np.arange(fit["first"], fit["last"], max(1, (fit["last"] - fit["first"]) // 100))
        predicted = np.load(folder / "prediction.npy", mmap_mode="r")[test - fit["first"]]
        require(np.array_equal(model.predict(c["x"][test]).astype("float32"), predicted),
                "Saved forecast differs from saved model")
        checks.append(dict(task=fit["task"], roots=2, max_error=max(errors), sampled_predictions=len(test)))
        print("Fresh forest audit", fit["task"], flush=True)
    save(B / "model_audit_acceptance.json", dict(status="PASS", models=40, bootstrap_roots=80,
         checks=checks, holdout_accessed=False, source_sha256=sha256(__file__)))


if __name__ == "__main__":
    main()
