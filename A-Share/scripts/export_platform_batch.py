"""Materialize completed fit caches for pipelined replay, without reading outcomes."""

import json
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from build_close5d_sharpe_scores import ranks

P = ROOT / "data/processed/a_share_platform_study_v28"


def export(names, output):
    if (output / "manifest.json").exists():
        return
    prepared = ROOT / "data/processed/a_share_seasoned_inputs_repaired_v24"
    pm = json.loads((prepared / "manifest.json").read_text())
    keys = []
    risk = []
    factors = ["volatility_60d", "downside_volatility_60d", "market_residual_vol_60d"]
    for year in range(2020, 2025):
        info = pm["partitions"][str(year)]["files"]["rankx"]
        path = prepared / info["path"]
        assert sha256_file(path) == info["sha256"]
        t = pq.ParquetFile(path).read(
            columns=[
                "security_id",
                "trade_date",
                "instrument_id",
                "available_date",
                *factors,
            ]
        )
        keys.append(
            t.select(["security_id", "trade_date", "instrument_id", "available_date"])
        )
        risk.append(-np.column_stack([t[c].to_numpy() for c in factors]).mean(axis=1))
    table = pa.concat_tables(keys)
    dates = table["trade_date"].to_numpy()
    risk = np.concatenate(risk)
    source = {}
    fingerprint = None
    protocol = json.loads((P / "protocol.json").read_text())
    for name in names:
        if name.startswith("ensemble_"):
            full = P / "scores"
            m = json.loads((full / "manifest.json").read_text())
            path = full / m["scores"]["path"]
            assert sha256_file(path) == m["scores"]["sha256"]
            selected = pq.ParquetFile(path).read(
                columns=["security_id", "trade_date", f"{name}_score"]
            )
            assert selected.select(["security_id", "trade_date"]).equals(
                table.select(["security_id", "trade_date"])
            )
            values = selected[f"{name}_score"].to_numpy()
            source[name] = sha256_file(full / "manifest.json")
        else:
            cache_name = (
                name.rsplit("_", 2)[0] + "_factor"
                if name.endswith("_direction_equal")
                else (
                    name.rsplit("_", 2)[0] + "_factor"
                    if name.endswith("_ic_weight")
                    else name
                )
            )
            path = P / "fit_cache" / f"{cache_name}.npz"
            receipt = json.loads(path.with_suffix(".json").read_text())
            assert sha256_file(path) == receipt["sha256"]
            common = {k: v for k, v in receipt["fingerprint"].items() if k != "recipe"}
            assert all(protocol[k] == v for k, v in common.items())
            if fingerprint is not None:
                assert fingerprint == common
            fingerprint = common
            with np.load(path) as archive:
                prediction = archive[name]
            assert len(prediction) == len(table)
            values = ranks(prediction.astype(float), dates) + 0.65 * risk
            source[name] = receipt["sha256"]
        table = table.append_column(f"{name}_score", pa.array(values))
    output.mkdir(parents=True, exist_ok=True)
    path = output / "scores.parquet"
    pq.write_table(table, path, compression="zstd")
    meta = {
        k: pm[k]
        for k in [
            "minimum_listing_age_days",
            "listing_notices_sha256",
            "listing_age_source_sha256",
        ]
    }
    out = {
        **meta,
        "holdout_accessed": False,
        "scores": {"path": "scores.parquet", "sha256": sha256_file(path)},
        "strategies": {f"rankx_platform_{name}": f"{name}_score" for name in names},
        "fit_cache_hashes": source,
        "fit_protocol_sha256": sha256_file(P / "protocol.json"),
        "outcomes_read": False,
    }
    (output / "manifest.json").write_text(json.dumps(out, indent=2) + "\n")
