"""Reuse unchanged 2020-2024 execution bars only after verifying repaired raw fields."""

from pathlib import Path
import json
import os
import shutil
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from stage_close1d_research_replay import DAILY as LEGACY_DAILY, load_json


def seed_market(cfg):
    output = ROOT / cfg["output"] / "repaired_execution_seed"
    if (output / "manifest.json").exists():
        ready = load_json(output / "manifest.json")
        assert ready["daily_manifest_sha256"] == sha256_file(
            ROOT / cfg["daily"] / "manifest.json"
        )
        return output
    with exclusive_lock(output.parent / ".seed_market.lock"):
        if (output / "manifest.json").exists():
            return output
        daily = ROOT / cfg["daily"]
        new = load_json(daily / "manifest.json")
        old = load_json(LEGACY_DAILY / "manifest.json")
        fields = [
            "instrument_id",
            "security_id",
            "trade_date",
            "pre_close",
            "close",
            "is_st",
            "observed_trade",
            "trade_status",
            "qfq_return_1d",
        ]
        hashes = {}
        for year in range(2019, 2025):
            rel = f"daily/year={year}/data.parquet"
            assert sha256_file(daily / rel) == new["partitions"][rel]["sha256"]
            assert sha256_file(LEGACY_DAILY / rel) == old["partitions"][rel]["sha256"]
            a = pq.ParquetFile(daily / rel).read(columns=fields)
            b = pq.ParquetFile(LEGACY_DAILY / rel).read(columns=fields)
            assert a.equals(
                b
            ), f"Execution/risk/status fields changed in {year}; regenerate execution seed instead of reusing"
            hashes[str(year)] = new["partitions"][rel]["sha256"]
        parent = ROOT / cfg["execution"]["reuse_market"]
        m = load_json(parent / "manifest.json")
        assert not m["holdout_accessed"] and m["last_session"] == "2024-12-31"
        assert sha256_file(parent / "market.parquet") == m["files"]["market.parquet"]
        output.mkdir(parents=True, exist_ok=True)
        path = output / "market.parquet"
        if not path.exists():
            try:
                os.link(parent / "market.parquet", path)
            except OSError:
                shutil.copyfile(parent / "market.parquet", path)
        m.update(
            daily_manifest_sha256=sha256_file(daily / "manifest.json"),
            parent_manifest_sha256=sha256_file(parent / "manifest.json"),
            unchanged_execution_fields=fields,
            verified_research_partitions=hashes,
            legacy_daily_manifest_sha256=sha256_file(LEGACY_DAILY / "manifest.json"),
        )
        (output / "manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    return output
