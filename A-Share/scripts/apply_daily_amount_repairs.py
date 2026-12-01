"""Publish daily research snapshots with independently verified turnover repairs."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2, rmtree
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from build_minute_qfq import DEFAULT, save_json
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


ROOT = DEFAULT.parent
DATE_AND_CODE = ["instrument_id", "trade_date"]
FIELDS = [*DATE_AND_CODE, "volume", "original_amount", "corrected_amount"]


def amend_table(table: pa.Table, amendments: pd.DataFrame) -> pa.Table:
    keys = table.select([*DATE_AND_CODE, "volume", "amount"]).to_pandas()
    keys["trade_date"] = pd.to_datetime(keys["trade_date"]).dt.strftime("%Y-%m-%d")
    rows = amendments.merge(keys.reset_index(names="row"), on=DATE_AND_CODE, how="left",
                            validate="one_to_one", suffixes=("_expected", "_actual"))
    if (rows["row"].isna().any() or not rows["volume_expected"].eq(rows["volume_actual"]).all()
            or not np.isclose(rows["original_amount"], rows["amount"], atol=0.005, rtol=0).all()):
        raise ValueError("An amount repair does not match the previous daily record")
    index = rows["row"].to_numpy(dtype=np.int64)
    new_amount = rows["corrected_amount"].to_numpy(dtype=np.float64)
    volume = rows.get("corrected_volume", rows["volume_expected"])
    replacements = {"amount": new_amount}
    if "corrected_volume" in rows:
        replacements["volume"] = volume.to_numpy(dtype=np.int64)
    if "vwap_est" in table.schema.names:
        replacements["vwap_est"] = new_amount / volume.to_numpy(dtype=np.float64)
    for name, values in replacements.items():
        col_index = table.schema.get_field_index(name)
        before = table.column(col_index)
        data = before.to_numpy().copy()
        mask = before.is_null().to_numpy().copy()
        data[index] = values
        mask[index] = False
        field = table.schema.field(col_index)
        table = table.set_column(col_index, field, pa.array(data, mask=mask, type=field.type))
    return table


def publish(before: Path, output: Path, witness: Path, rows: pd.DataFrame,
            *, manifest_name: str, parent_sha: str | None = None, regular_session: bool = False) -> dict:
    baseline = before / manifest_name
    manifest = json.loads(baseline.read_text())
    witness_key = "verified_regular_sessions" if regular_session else "verified_amount_repairs"
    witness_name = f"{witness_key}.parquet"
    if regular_session:
        correct_exchange = rows["instrument_id"].str.startswith("bj.").all()
        volume = rows["corrected_volume"]
        amount = rows["corrected_amount"]
        lower_volume = volume.gt(0) & volume.lt(rows["volume"]) & volume.eq(volume.round())
        lower_amount = amount.gt(0) & amount.lt(rows["original_amount"])
        if manifest_name != "daily_manifest.json" or not correct_exchange or not (lower_volume & lower_amount).all():
            raise ValueError("Expected lower verified Beijing totals for the intraday reference")
    repair = {"rows": len(rows), "sha256": sha256_file(witness), "previous_manifest_sha256": sha256_file(baseline)}
    parent_field = "upstream_manifest_sha256" if manifest_name == "daily_manifest.json" else "input_manifest_sha256"
    if output.exists():
        existing = json.loads((output / manifest_name).read_text())
        if (existing.get(witness_key) != repair or (parent_sha and existing[parent_field] != parent_sha)
                or sha256_file(output / witness_name) != repair["sha256"]):
            raise ValueError(f"Daily reference already exists with different inputs: {output}")
        return existing
    by_year = dict(tuple(rows.groupby(rows["trade_date"].str.slice(0, 4))))
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as scratch:
        stage = Path(scratch) / "snapshot"
        amended = 0
        for original in sorted(before.glob("daily/year=*/data.parquet")):
            relative = original.relative_to(before)
            dest = stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            year = original.parent.name.removeprefix("year=")
            if year not in by_year:
                dest.symlink_to(os.path.relpath(original, output / relative.parent))
                continue
            record = manifest.get("partitions", {}).get(relative.as_posix())
            if record is not None and sha256_file(original) != record["sha256"]:
                raise ValueError(f"Unverified prior daily partition: {relative}")
            patch = by_year[year]
            data = amend_table(pq.ParquetFile(original).read(), patch)
            pq.write_table(data, dest, compression="zstd", row_group_size=65_536)
            if record is not None:
                record.update({"sha256": sha256_file(dest), "bytes": dest.stat().st_size})
            amended += len(patch)
        if amended != len(rows):
            raise ValueError("Some amount repairs did not match an annual partition")
        witnesses = {witness_name: (witness, repair["sha256"])}
        if regular_session and "verified_amount_repairs" in manifest:
            name = "verified_amount_repairs.parquet"
            witnesses[name] = (before / name, manifest["verified_amount_repairs"]["sha256"])
        for name, (source, digest) in witnesses.items():
            copy2(source, stage / name)
            if sha256_file(stage / name) != digest:
                raise ValueError(f"Daily reference witness changed during publishing: {name}")
        manifest[witness_key] = repair
        timestamp_field = "sessions_verified_at_utc" if regular_session else "amount_repaired_at_utc"
        manifest[timestamp_field] = datetime.now(timezone.utc).isoformat()
        if parent_sha:
            manifest[parent_field] = parent_sha
        save_json(stage / manifest_name, manifest)
        output.mkdir()
        try:
            files = [*sorted(stage.glob("daily/year=*/data.parquet")),
                     *(stage / name for name in witnesses), stage / manifest_name]
            for file in files:
                target = output / file.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                file.replace(target)
        except BaseException:
            rmtree(output)
            raise
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--witness", type=Path, required=True)
    args = parser.parse_args()
    corrections = pd.read_parquet(args.witness, columns=FIELDS)
    corrections["trade_date"] = pd.to_datetime(corrections["trade_date"]).dt.strftime("%Y-%m-%d")
    values = corrections[["volume", "original_amount", "corrected_amount"]].to_numpy(dtype=np.float64)
    if (corrections.empty or corrections[DATE_AND_CODE].isna().any().any()
            or corrections.duplicated(DATE_AND_CODE).any() or not np.isfinite(values).all() or not (values > 0).all()):
        raise ValueError("Expected unique, positive, finite daily amount repairs")
    with exclusive_lock(ROOT / ".daily_amount_repairs.lock"):
        parent = None
        for prefix, name in (("daily_pit", "manifest.json"), ("daily_qfq", "manifest.json"),
                             ("minute_qfq", "daily_manifest.json")):
            before = ROOT / f"{prefix}_code_changes_v1"
            output = ROOT / f"{prefix}_amount_verified_v1"
            manifest = publish(before, output, args.witness, corrections, manifest_name=name, parent_sha=parent)
            parent = sha256_file(output / name)
            print(output.name, manifest["verified_amount_repairs"], flush=True)
