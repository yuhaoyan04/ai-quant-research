"""Forty predeclared research-only forest fits, with mature labels and equal-date sampling."""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.model_audit_v76 import training_rows, equal_date_weights
from quant_research.strict_integrity import require, sha256, verify_files
from rebuild_research_v81 import B, save
from quant_research.research_review import freeze_plan

C = {}


def context():
    if not C:
        d = B / "inputs"
        keys = pd.read_parquet(d / "keys.parquet")
        require(keys.trade_date.max() < pd.Timestamp("2025-01-01"), "Research boundary exceeded")
        C.update(keys=keys, dates=keys.trade_date.to_numpy("datetime64[ns]"),
                 known=keys.known5.to_numpy("datetime64[ns]"),
                 x=np.load(d / "rank.npy", mmap_mode="r"),
                 y={label: np.load(d / (label + ".npy"), mmap_mode="r") for label in ["close5d", "open5d"]})
    return C


def one(task):
    label, year, family, depth = task
    c = context()
    folder = B / "fits" / f"{label}_{year}_{family}_d{depth}"
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "receipt.json"
    if receipt.exists():
        r = json.loads(receipt.read_text())
        verify_files(folder, r["files"])
        require(r["task"] == list(task) and r["source_sha256"] == sha256(__file__)
                and r["data_receipt_sha256"] == sha256(B / "data_acceptance.json"),
                "Cached fit protocol changed")
        return r
    y = c["y"][label]
    cut = f"{year}-01-01"
    ix = training_rows(c["dates"], c["known"], y[:, 0], "2010-01-01", cut)
    test = np.flatnonzero(c["dates"] >= np.datetime64(cut))
    weights = equal_date_weights(c["dates"][ix])
    cls = RandomForestRegressor if family == "rf" else ExtraTreesRegressor
    model = cls(n_estimators=128, max_depth=depth, min_samples_leaf=256, max_features=.5,
                bootstrap=True, max_samples=.1, random_state=42, n_jobs=4)
    start = time.monotonic()
    with threadpool_limits(limits=1):
        model.fit(np.asarray(c["x"][ix]), y[ix, 1], sample_weight=weights)
        prediction = np.empty(len(test), dtype="float64")
        for first in range(0, len(test), 200000):
            chunk = test[first:first + 200000]
            prediction[first:first + len(chunk)] = model.predict(c["x"][chunk])
    prediction = prediction.astype("float32")
    require(np.isfinite(prediction).all(), "Nonfinite forest prediction")
    reproduction_error = None
    if depth == 12:
        old_id = f"{label}__{family}__rank_median__2010-01-01_{cut}_2025-01-01__core"
        old = ROOT / "data/processed/a_share_end_to_end_v60/fits" / old_id
        old_receipt = json.loads((old / "receipt.json").read_text())
        require(old_receipt["first"] == int(test[0]) and old_receipt["last"] == int(test[-1] + 1),
                "Baseline prediction boundaries differ")
        reference = np.load(old / "prediction.npy", mmap_mode="r")
        reproduction_error = float(np.max(np.abs(prediction - reference)))
        require(reproduction_error < 1e-12, "Fresh baseline differs from historical prediction")

    joblib.dump(model, folder / "model.joblib")
    np.save(folder / "prediction.npy", prediction)
    daily = []
    dates = c["dates"][test]
    cuts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
    for left, right in zip(cuts[:-1], cuts[1:]):
        yy = y[test[left:right], 0]
        pp = prediction[left:right]
        valid = np.isfinite(yy)
        if valid.sum() >= 3 and np.std(pp[valid]) > 0 and np.std(yy[valid]) > 0:
            daily.append(float(np.corrcoef(rankdata(pp[valid]), rankdata(yy[valid]))[0, 1]))
    r = dict(task=list(task), train_rows=len(ix), first=int(test[0]), last=int(test[-1] + 1),
             last_known=str(c["known"][ix].max()), daily_ic=float(np.mean(daily)), ic_days=len(daily),
             reproduction_max_error=reproduction_error, parameters=model.get_params(), seconds=time.monotonic() - start,
             data_receipt_sha256=sha256(B / "data_acceptance.json"),
             source_sha256=sha256(__file__), holdout_accessed=False,
             files={p.name: sha256(p) for p in folder.iterdir() if p.name != "receipt.json"})
    save(receipt, r)
    return r


def main():
    cfg = yaml.safe_load((ROOT / "config/research_v81.yaml").read_text())
    require(cfg["research_end_exclusive"] == "2025-01-01" and not cfg["holdout_accessed"], "Invalid protocol")
    acceptance = json.loads((B / "data_acceptance.json").read_text())
    verify_files(B, acceptance["files"])
    tasks = [(label, year, family, depth) for label in cfg["labels"] for year in cfg["folds"]
             for family in cfg["models"] for depth in cfg["depths"]]
    freeze_plan(B / "fit_plan.json", dict(tasks=tasks, protocol_sha256=sha256(ROOT / "config/research_v81.yaml"),
         data_sha256=sha256(B / "data_acceptance.json"), source_sha256=sha256(__file__)))
    context()
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        futures = [pool.submit(one, t) for t in tasks]
        result = []
        for f in as_completed(futures):
            r = f.result()
            result.append(r)
            print("Fit complete", r["task"], round(r["seconds"], 1), flush=True)
    save(B / "fit_acceptance.json", dict(status="PASS", results=result, models=len(result), holdout_accessed=False))


if __name__ == "__main__":
    main()
