"""Bounded, predeclared feature/regularization/capacity follow-up to v30."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import multiprocessing
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_dates,
)
from quant_research.factor_pool_selection import select
from quant_research.close1d_baselines import (
    training_targets,
    Study,
    score_output,
    daily_slices,
    spearman_columns,
)
from quant_research.score_stability import causal_rank_smooth
from build_close5d_sharpe_scores import ranks
from fit_rich_factor_study import write_json

CONFIG = ROOT / "config/model_attribution_v31.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
PARENT = ROOT / CFG["parent"]
LIBRARY = ROOT / CFG["library"]
MATRICES = None
Y = None
DATES = None
WEIGHTS = None
SAMPLE = None
CONTROLS = [
    "base_ridge",
    "full_ridge",
    "base_rf",
    "full_rf",
    "base_xgboost",
    "full_xgboost",
    "pruned_xgboost",
]


def prepare():
    require_sealed_research_policy(CFG)
    P.mkdir(parents=True, exist_ok=True)
    fp = dict(
        config_sha256=sha(CONFIG),
        runner_sha256=sha(Path(__file__)),
        smoothing_source_sha256=sha(ROOT / "src/quant_research/score_stability.py"),
        parent_release_sha256=sha(PARENT / "release.json"),
        inputs_sha256=sha(PARENT / "inputs/manifest.json"),
        reference_config_sha256=sha(ROOT / CFG["reference"]),
        policy_sha256=sha(ROOT / "config/research_access_policy.yaml"),
    )
    if (P / "protocol.json").exists():
        old = json.loads((P / "protocol.json").read_text())
        expected = dict(old["fingerprint"])
        if expected["runner_sha256"] != fp["runner_sha256"]:
            patch = json.loads((P / "postfit_reader_patch.json").read_text())
            assert (
                patch["executed_runner_sha256"]
                == expected["runner_sha256"]
                == sha(P / "executed_fitter.py")
            )
            assert patch["current_runner_sha256"] == fp["runner_sha256"]
            expected["runner_sha256"] = fp["runner_sha256"]
        assert expected == fp
        return old
    parent = json.loads((PARENT / "inputs/manifest.json").read_text())
    released = json.loads((PARENT / "release.json").read_text())
    assert (
        released["artifacts"][str((PARENT / "inputs/manifest.json").relative_to(ROOT))]
        == fp["inputs_sha256"]
    )
    for name in ["train.npy", "test.npy", "context.npz", "test_keys.parquet"]:
        assert sha(PARENT / "inputs" / name) == parent["files"][name]
    catalog = json.loads((LIBRARY / "catalog.json").read_text())["computed"]
    names = parent["pools"]["full"]
    meta = {x["name"]: x for x in catalog}
    q = pd.read_csv(LIBRARY / "training_quality.csv").set_index("name")
    corr = np.load(LIBRARY / "training_rankx_correlations.npz")
    assert corr["names"].tolist() == names
    selected = select(
        catalog,
        q.training_coverage.to_dict(),
        names,
        corr["correlation"],
        **CFG["balanced_selection"],
    )
    selected.update(
        fit_end_exclusive="2020-01-01",
        uses_outcomes=False,
        training_diagnostics_sha256=sha(LIBRARY / "training_diagnostics.json"),
    )
    write_json(P / "balanced_selection.json", selected)
    pools = dict(parent["pools"])
    pools["balanced"] = selected["selected"]
    pools["new168_only"] = names[:61] + names[93:]
    for block, families in CFG["new_factor_blocks"].items():
        pools["branch_" + block] = names[:61] + [
            n for n in names[93:] if meta[n]["family"] in families
        ]
    assert set().union(
        *(set(pools["branch_" + b][61:]) for b in CFG["new_factor_blocks"])
    ) == set(names[93:])
    jobs = []
    for variant, params in CFG["paired_xgboost"].items():
        for pool in ["base", "full"]:
            jobs.append(
                dict(
                    name=f"{pool}_{variant}", pool=pool, model="xgboost", params=params
                )
            )
    for variant, params in CFG["full_only_xgboost"].items():
        jobs.append(
            dict(name="full_" + variant, pool="full", model="xgboost", params=params)
        )
    for block in CFG["new_factor_blocks"]:
        jobs.append(
            dict(
                name="branch_" + block,
                pool="branch_" + block,
                model="xgboost",
                params={},
            )
        )
    jobs.append(
        dict(name="new168_only", pool="new168_only", model="xgboost", params={})
    )
    for model in CFG["balanced_models"]:
        jobs.append(
            dict(name="balanced_" + model, pool="balanced", model=model, params={})
        )
    assert len(jobs) == 16 and len({j["name"] for j in jobs}) == 16
    z = np.load(PARENT / "inputs/context.npz")
    dates = z["dates"]
    assert_research_dates(dates, end="2020-01-01")
    rng = np.random.default_rng(CFG["diagnostics"]["random_seed"])
    indices = np.concatenate(
        [
            np.sort(
                rng.choice(
                    np.arange(d.start, d.stop),
                    min(
                        CFG["diagnostics"]["sample_per_training_date"], d.stop - d.start
                    ),
                    replace=False,
                )
            )
            for d in daily_slices(dates)
        ]
    )
    np.save(P / "training_sample_indices.npy", indices)
    (P / "previous_report.md.gz").write_bytes(
        gzip.compress((ROOT / "PROJECT.md").read_bytes(), mtime=0)
    )
    protocol = dict(
        fingerprint=fp,
        created_utc=datetime.now(timezone.utc).isoformat(),
        jobs=jobs,
        pools=pools,
        training_rows=parent["training_rows"],
        training_dates=parent["training_dates"],
        training_sample_rows=len(indices),
        selection_uses_outcomes=False,
        holdout_accessed=False,
        original_training_last_signal=str(dates.max()),
        research_start="2020-01-01",
        research_end_exclusive="2025-01-01",
        expected_test=parent["expected_test"],
    )
    write_json(P / "protocol.json", protocol)
    print(
        "Frozen design",
        len(jobs),
        "fits; pools",
        {k: len(v) for k, v in pools.items()},
        flush=True,
    )
    return protocol


def feature_matrix(matrix, columns):
    if columns == list(range(matrix.shape[1])):
        return matrix
    return np.take(matrix, columns, axis=1)


def fit_one(job):
    protocol = json.loads((P / "protocol.json").read_text())
    path = P / "fit_cache" / f"{job['name']}.npz"
    fp = dict(protocol_sha256=sha(P / "protocol.json"), recipe=job)
    if path.with_suffix(".json").exists():
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert receipt["fingerprint"] == fp and sha(path) == receipt["sha256"]
        return
    cols = [protocol["pools"]["full"].index(n) for n in protocol["pools"][job["pool"]]]
    train, test = MATRICES
    x = feature_matrix(train, cols)
    v = feature_matrix(test, cols)
    cfg = yaml.safe_load((ROOT / CFG["reference"]).read_text())["models"]
    kind = job["model"]
    options = {
        "ridge": lambda: Ridge(alpha=0.01 * WEIGHTS.sum()),
        "rf": lambda: RandomForestRegressor(
            **{**cfg["rf"], **job["params"]}, n_jobs=16
        ),
        "xgboost": lambda: XGBRegressor(
            **{**cfg["xgboost"], **job["params"]},
            objective="reg:squarederror",
            n_jobs=16,
        ),
    }
    with threadpool_limits(limits=16), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = options[kind]()
        model.fit(x, Y, sample_weight=WEIGHTS)
        pred = model.predict(v)
        training_pred = model.predict(x[SAMPLE])
    if any("converge" in str(w.message).lower() for w in caught):
        raise ValueError(f"{job['name']} did not converge")
    assert np.isfinite(pred).all() and np.isfinite(training_pred).all()
    dest = P / "models" / f"{job['name']}.joblib"
    dest.parent.mkdir(exist_ok=True)
    joblib.dump(model, dest)
    path.parent.mkdir(exist_ok=True)
    np.savez(
        path,
        prediction=pred.astype(float),
        training_sample_prediction=training_pred.astype(float),
    )
    write_json(
        path.with_suffix(".json"),
        dict(
            fingerprint=fp,
            sha256=sha(path),
            model_sha256=sha(dest),
            parameters=model.get_params(),
            warnings=[str(w.message) for w in caught],
            factor_columns=protocol["pools"][job["pool"]],
        ),
    )
    print("Fit finished", job["name"], flush=True)


def load_prediction(name):
    protocol = json.loads((P / "protocol.json").read_text())
    jobs = {j["name"]: j for j in protocol["jobs"]}
    if name in jobs:
        path = P / "fit_cache" / f"{name}.npz"
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert receipt["fingerprint"] == dict(
            protocol_sha256=sha(P / "protocol.json"), recipe=jobs[name]
        )
        assert sha(path) == receipt["sha256"]
        with np.load(path) as z:
            return z["prediction"]
    root = (
        ROOT / "data/processed/a_share_platform_study_v28"
        if name.startswith("base_")
        else PARENT
    )
    path = root / "fit_cache" / f"{name}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    assert sha(path) == receipt["sha256"]
    release = json.loads((root / "release.json").read_text())
    assert release["artifacts"][
        str(path.with_suffix(".json").relative_to(ROOT))
    ] == sha(path.with_suffix(".json"))
    with np.load(path) as z:
        return z[name]


def finish():
    if (P / "scores/manifest.json").exists():
        return
    protocol = json.loads((P / "protocol.json").read_text())
    ctx = np.load(PARENT / "inputs/context.npz")
    dates = ctx["test_dates"]
    risk = ctx["risk"]
    assert_research_dates(dates)
    table = pq.ParquetFile(PARENT / "inputs/test_keys.parquet").read()
    codes = table["security_id"].to_numpy()
    assert np.array_equal(dates, table["trade_date"].to_numpy())
    names = CONTROLS + [j["name"] for j in protocol["jobs"]]
    pred = {n: load_prediction(n) for n in names}
    raw_ranks = {n: ranks(v, dates) for n, v in pred.items()}
    final = {n: v + 0.65 * risk for n, v in raw_ranks.items()}
    for name in CFG["smoothing"]["apply_to"]:
        smoothed = causal_rank_smooth(
            raw_ranks[name], dates, codes, CFG["smoothing"]["weights"]
        )
        final[name + "_smooth"] = ranks(smoothed, dates) + 0.65 * risk
    ensemble = np.mean(
        [raw_ranks[n] for n in ["full_xgboost", "full_columns20", "full_guarded"]],
        axis=0,
    )
    final["full_fixed_ensemble"] = ranks(ensemble, dates) + 0.65 * risk
    source = PARENT / "scores"
    old_m = json.loads((source / "manifest.json").read_text())
    old = pq.ParquetFile(source / old_m["scores"]["path"]).read(
        columns=[n + "_score" for n in CONTROLS]
    )
    for n in CONTROLS:
        np.testing.assert_array_equal(final[n], old[n + "_score"].to_numpy())
    study = Study(
        np.empty((len(table), 0)),
        table["y"].to_numpy(),
        dates,
        table["known"].to_numpy(),
        table.drop(["y", "known"]),
        {},
    )
    root = P / "scores"
    root.mkdir(exist_ok=True)
    receipt = score_output(
        root, Path("fitted"), final, study, 0, protocol["expected_test"], 30
    )
    meta = {
        k: old_m[k]
        for k in [
            "minimum_listing_age_days",
            "listing_notices_sha256",
            "listing_age_source_sha256",
        ]
    }
    write_json(
        root / "manifest.json",
        dict(
            **meta,
            **receipt,
            strategies={f"rankx_attr_{n}": n + "_score" for n in final},
            protocol_sha256=sha(P / "protocol.json"),
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            exact_control_score_checks=CONTROLS,
        ),
    )
    print("Scores complete", len(final), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase", choices=["prepare", "fit", "scores", "all"], default="all"
    )
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    protocol = prepare()
    if a.phase in ("fit", "all"):
        MATRICEs = None
        MATRICES = (
            np.load(PARENT / "inputs/train.npy"),
            np.load(PARENT / "inputs/test.npy"),
        )
        for x in MATRICES:
            x.setflags(write=False)
        ctx = np.load(PARENT / "inputs/context.npz")
        DATES = ctx["dates"]
        Y = training_targets(ctx["y"], DATES, "demeaned")
        _, counts = np.unique(DATES, return_counts=True)
        WEIGHTS = np.repeat(len(DATES) / (len(counts) * counts), counts)
        SAMPLE = np.load(P / "training_sample_indices.npy")
        with ProcessPoolExecutor(
            max_workers=a.workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            list(pool.map(fit_one, protocol["jobs"]))
    if a.phase in ("scores", "all"):
        finish()
