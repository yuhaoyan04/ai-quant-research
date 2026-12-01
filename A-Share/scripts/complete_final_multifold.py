"""Post-fit scoring, fold-specific controllers and matched execution.

Fit receipts remain immutable. The context reader accepts its persisted date
index directly; model algorithms and fit cohorts are unchanged.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import time
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from quant_research.multifold_protocol import matured_mask
from fit_rich_factor_study import write_json
import fit_final_multifold as fit
from fit_final_multifold import P, CFG
from run_final_multifold import replay_fold


def controller(year):
    root = P / f"fold_{year}" / "controller"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "manifest.json").exists():
        return
    inputs = json.loads((P / "inputs/manifest.json").read_text())
    ctx = np.load(P / "inputs/context.npz")
    keys = (
        pq.ParquetFile(P / "inputs/keys.parquet")
        .read(columns=["trade_date", "security_id"])
        .to_pandas(date_as_object=False)
    )
    market = ROOT / CFG["market_context"]
    audit = json.loads((market / "reconstruction_audit.json").read_text())
    assert sha(market / "audit_context.parquet") == audit["context_sha256"]
    mm = json.loads((market / "manifest.json").read_text())
    features = mm["context_columns"]
    frame = pd.read_parquet(market / "audit_context.parquet")
    if "trade_date" in frame:
        frame = frame.set_index("trade_date")
    if frame.index.name != "trade_date":
        raise ValueError("Market context has no signal-date index")
    frame = frame[features]
    frame.index = pd.to_datetime(frame.index)
    valid = matured_mask(ctx["dates"], ctx["known5"], ctx["y5"], f"{year}-01-01")
    target = (
        pd.Series(ctx["y5"][valid], index=pd.to_datetime(ctx["dates"][valid]))
        .groupby(level=0)
        .mean()
        .reindex(frame.index)
    )
    mask = target.notna() & (frame.index < pd.Timestamp(f"{year}-01-01"))
    med = frame.loc[mask].median().fillna(0)
    filled = frame.fillna(med)
    means = filled.loc[mask].mean()
    scale = filled.loc[mask].std(ddof=0).replace(0, 1)
    x = ((filled - means) / scale).clip(-8, 8).to_numpy()
    model = Ridge(alpha=0.01 * mask.sum())
    model.fit(x[mask], target[mask])
    trainpred = model.predict(x[mask])
    lo, hi = np.quantile(trainpred, [0.25, 0.75])
    trainexp = 0.2 + 0.8 * np.clip((trainpred - lo) / max(hi - lo, 1e-8), 0, 1)
    test = frame.index >= pd.Timestamp(f"{year}-01-01")
    prediction = model.predict(x[test])
    exposure = 0.2 + 0.8 * np.clip((prediction - lo) / max(hi - lo, 1e-8), 0, 1)
    table = pd.DataFrame(
        dict(
            trade_date=frame.index[test],
            external_ridge=exposure,
            external_constant=np.full(test.sum(), trainexp.mean()),
        )
    )
    table.to_parquet(root / "exposures.parquet", index=False)
    joblib.dump(model, root / "ridge.joblib")
    write_json(
        root / "manifest.json",
        dict(
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            training_cutoff_exclusive=f"{year}-01-01",
            last_label_known=str(ctx["known5"][valid].max()),
            training_dates=int(mask.sum()),
            context_columns=features,
            medians=med.to_dict(),
            means=means.to_dict(),
            scales=scale.to_dict(),
            calibration={"q25": lo, "q75": hi},
            constant_exposure=float(trainexp.mean()),
            exposure={
                "path": "exposures.parquet",
                "sha256": sha(root / "exposures.parquet"),
            },
            source_context_sha256=sha(market / "audit_context.parquet"),
        ),
    )
    print("Market controller fitted", year, flush=True)


def run(workers=12):
    fit.controller = controller
    futures = []
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        for year in CFG["folds"]:
            while len(list((P / f"fold_{year}/fit_cache").glob("*.json"))) < 11:
                time.sleep(10)
            fit.scores(year)
            controller(year)
            futures.append(pool.submit(replay_fold, (year, workers)))
        for future in futures:
            future.result()
    print("All five folds completed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    run(p.parse_args().workers)
