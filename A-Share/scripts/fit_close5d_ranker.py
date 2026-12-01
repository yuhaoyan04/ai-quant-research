"""Query-weighted ranking losses on matured pre-2020 returns only."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
import yaml
from xgboost import XGBRanker

from quant_research.close1d_baselines import daily_slices, load_study, score_output
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from fit_close1d_screened_rf import research_target
from build_close5d_sharpe_scores import ranks
from stage_close1d_research_replay import load_json

CONFIG = ROOT / "config/close5d_ranking_v7.yaml"


def run(threads=16):
    cfg = yaml.safe_load(CONFIG.read_text())
    output = ROOT / cfg["output"]
    if (output / "manifest.json").exists():
        return
    base = yaml.safe_load((ROOT / cfg["inputs"]).read_text())
    root = ROOT / base["prepared_research"]
    m = load_json(root / "manifest.json")
    assert not m["holdout_materialized"] and all(int(y) < 2025 for y in m["partitions"])
    assert m["config_sha256"] == sha256_file(ROOT / cfg["inputs"])
    study, m = research_target(load_study(root, m, "rankx"), m, "vwap5d")
    mask = study.masks["2020"]
    first = int(np.searchsorted(study.dates, np.datetime64("2020-01-01")))
    assert study.known[mask].max() < np.datetime64("2020-01-01")
    dates = study.dates[mask]
    y = study.y[mask]
    x = study.x[mask]
    _, counts = np.unique(dates, return_counts=True)
    # NDCG uses a fixed ten-level relevance scale inside each training query.
    graded = np.empty(len(y))
    for d in daily_slices(dates):
        graded[d] = np.minimum(
            9, np.floor(10 * (rankdata(y[d], method="average") - 0.5) / len(y[d]))
        )
    predictions = {}
    for objective in cfg["objectives"]:
        name = objective.split(":")[1]
        model = XGBRanker(**cfg["parameters"], objective=objective, n_jobs=threads)
        model.fit(
            x,
            graded if name == "ndcg" else y,
            group=counts,
            sample_weight=np.ones(len(counts)),
        )
        predictions[name] = model.predict(study.x[first:])
        print(name, "fitted", flush=True)
    parent = ROOT / "data/processed/a_share_pipeline_scores_v6"
    old = load_json(parent / "manifest.json")
    path = parent / old["scores"]["path"]
    assert not old["holdout_accessed"] and sha256_file(path) == old["scores"]["sha256"]
    fields = ["security_id", "trade_date", "available_date"]
    book = pq.read_table(path, columns=[*fields, "liquid_reference_score"])
    assert book.select(fields).equals(study.keys.slice(first).select(fields))
    reference = ranks(book["liquid_reference_score"].to_numpy(), study.dates[first:])
    for name, pred in list(predictions.items()):
        predictions[f"mix_{name}"] = 0.75 * reference + 0.25 * ranks(
            pred, study.dates[first:]
        )
    result = score_output(
        output,
        Path("fitted"),
        predictions,
        study,
        first,
        m["folds"]["2020"]["test"],
        30,
    )
    receipt = {
        **old,
        **result,
        "factor_columns": m["factor_columns"],
        "strategies": {
            f"rankx_ranking_{name}_vwap5d": f"{name}_score" for name in predictions
        },
        "training_rows": int(mask.sum()),
        "training_last_known": str(study.known[mask].max()),
        "training_queries": len(counts),
        "ranking_config_sha256": sha256_file(CONFIG),
        "query_weights": "equal_one_per_day",
        "parameters": cfg["parameters"],
    }
    (output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=16):
        run()
