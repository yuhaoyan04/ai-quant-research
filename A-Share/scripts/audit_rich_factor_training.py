"""Independent reuse/parameter/label clock checks on the actual completed fits."""

import json
import numpy as np
from pathlib import Path
from quant_research.experiment_registry import sha256_file as sha
from quant_research.research_boundary import (
    assert_research_dates,
    require_sealed_research_policy,
)
from fit_rich_factor_study import P, OLD, CFG, write_json


def run():
    require_sealed_research_policy(CFG)
    m = json.loads((P / "inputs/manifest.json").read_text())
    spec = json.loads((P / "preregistration.json").read_text())
    assert spec["runner_sha256"] == sha(
        Path(__file__).with_name("fit_rich_factor_study.py")
    )
    with np.load(P / "inputs/context.npz") as z:
        dates = z["dates"]
        test = z["test_dates"]
        y = z["y"]
        risk = z["risk"]
    assert_research_dates(dates, end="2020-01-01")
    assert_research_dates(test)
    assert len(y) == 5821641 and np.isfinite(y).all() and np.isfinite(risk).all()
    assert (dates[1:] >= dates[:-1]).all() and (test[1:] >= test[:-1]).all()
    full = json.loads((P / "fit_cache/full_factor.json").read_text())
    checks = {}
    for f in ("base", "pool", "pruned"):
        root = OLD if f in ("base", "pool") else P
        d = json.loads((root / "fit_cache" / f"{f}_factor.json").read_text())
        cols = [m["pools"]["full"].index(n) for n in m["pools"][f]]
        a = np.asarray(full["mean_train_ic"])[cols]
        b = np.asarray(d["mean_train_ic"])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(np.asarray(full["ic_days"])[cols], d["ic_days"])
        checks[f] = dict(
            columns=len(cols),
            maximum_absolute_training_ic_difference=float(abs(a - b).max()),
            daily_training_ic_counts_identical=True,
        )
    for model in ("ols", "ridge", "lasso", "elasticnet", "rf", "extratrees", "xgboost"):
        baseline = json.loads((OLD / "fit_cache" / f"base_{model}.json").read_text())[
            "parameters"
        ]
        for f in ("full", "pruned"):
            a = json.loads((P / "fit_cache" / f"{f}_{model}.json").read_text())
            assert json.dumps(baseline, sort_keys=True) == json.dumps(
                a["parameters"], sort_keys=True
            ), (f, model)
            assert not a["warnings"]
    write_json(
        P / "training_audit.json",
        dict(
            training_rows=len(y),
            training_dates=len(np.unique(dates)),
            last_training_signal=str(dates.max()),
            prediction_rows=len(test),
            last_signal=str(test.max()),
            common_training_ic_checks=checks,
            all_14_new_parameter_sets_equal_original_rules=True,
            all_new_model_warnings_empty=True,
            runner_sha256=spec["runner_sha256"],
            holdout_accessed=False,
            reference_config_sha256=sha(Path(__file__).parents[1] / CFG["reference"]),
        ),
    )
    print("Training clock, original IC and all parameter rules verified", flush=True)


if __name__ == "__main__":
    run()
