"""Publish the daily research panel under the BaoStock availability assumption."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from quant_research.daily_factors import DEFAULT_OUTPUT as V1_ROOT, FACTOR_GROUPS, KEY_COLUMNS
from quant_research.daily_factors_v2 import DEFAULT_OUTPUT as V2_ROOT, GROUPS as MARKET_GROUPS
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


VERSION = "daily_factors_v3"
DEFAULT_OUTPUT = V2_ROOT.parent / VERSION
FINANCIAL_INPUTS = ("pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm")
FINANCIAL_GROUPS = {group: FACTOR_GROUPS[group] for group in ("value", "quality")}
FINANCIAL_FACTORS = tuple(name for names in FINANCIAL_GROUPS.values() for name in names)
GROUPS = {**MARKET_GROUPS, **FINANCIAL_GROUPS}


def combine_partition(market: pa.Table, finance: pa.Table) -> pa.Table:
    if not market.select(KEY_COLUMNS).equals(finance.select(KEY_COLUMNS)):
        raise ValueError("Market and financial factors have different keys or availability dates")
    for name in FINANCIAL_FACTORS:
        market = market.append_column(name, finance[name])
    return market


def build(stage: Path) -> dict:
    v1_path, v2_path = V1_ROOT / "manifest.json", V2_ROOT / "manifest.json"
    v1_sha, v2_sha = sha256_file(v1_path), sha256_file(v2_path)
    v1, v2 = (json.loads(path.read_text(encoding="utf-8")) for path in (v1_path, v2_path))
    if (v1["version"] != V1_ROOT.name or v2["version"] != V2_ROOT.name
            or v2["upstream_manifest_sha256"]["v1"] != v1_sha
            or v1["raw_manifest_sha256"] != v2["raw_manifest_sha256"]
            or v1["partitions"].keys() != v2["partitions"].keys()
            or v2["financial_timing_audit"]["verified_next_open_rows"] != v2["rows"]):
        raise ValueError("Expected matching factor versions with verified market availability")

    def write_partition(relative: str) -> tuple[str, dict]:
        if not re.fullmatch(r"daily/year=\d{4}/data\.parquet", relative):
            raise ValueError(f"Invalid partition path: {relative}")
        market_path, finance_path = V2_ROOT / relative, V1_ROOT / relative
        checked_hash(market_path, v2["partitions"][relative]["sha256"])
        checked_hash(finance_path, v1["partitions"][relative]["sha256"])
        market = pq.ParquetFile(market_path).read()
        finance = pq.ParquetFile(finance_path).read(columns=[*KEY_COLUMNS, *FINANCIAL_FACTORS])
        result = combine_partition(market, finance)
        entry = v2["partitions"][relative]
        counts = {name: len(result) - result[name].null_count for name in FINANCIAL_FACTORS}
        if (len(result) != entry["rows"]
                or counts != {name: v1["partitions"][relative]["non_null"][name] for name in FINANCIAL_FACTORS}):
            raise ValueError(f"Upstream coverage mismatches: {relative}")
        target = stage / relative
        target.parent.mkdir(parents=True)
        pq.write_table(result, target, compression="zstd", row_group_size=65_536)
        print(f"{target.parent.name}  {len(result):,} rows", flush=True)
        return relative, {"rows": len(result), "non_null": {**entry["non_null"], **counts},
                          "sha256": sha256_file(target)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        partitions = dict(pool.map(write_partition, v2["partitions"]))
    return {
        "version": VERSION, "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "builder_sha256": sha256_file(Path(__file__)),
        "raw_manifest_sha256": v2["raw_manifest_sha256"],
        "upstream_manifest_sha256": {V1_ROOT.name: v1_sha, V2_ROOT.name: v2_sha},
        "start_date": v2["start_date"], "end_date": v2["end_date"],
        "rows": v2["rows"], "observed_rows": v2["observed_rows"],
        "factor_groups": GROUPS,
        "settings": {**v2["settings"], "financial_inputs": {
            "vendor": "BaoStock", "source_columns": FINANCIAL_INPUTS,
            "assumption": "the vendor used financial information available as of each quote date",
            "disclosure_timing_independently_verified": False,
            "factor_availability": "first market session after trade_date; available_date <= decision_date",
        }},
        "non_null": {name: sum(entry["non_null"][name] for entry in partitions.values())
                     for names in GROUPS.values() for name in names},
        "partitions": partitions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    output = parser.parse_args().output.resolve()
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        if output.exists():
            parser.error(f"Output already exists: {output}")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary)
            manifest = build(stage)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            output.mkdir()
            try:
                for relative in manifest["partitions"]:
                    target = output / relative
                    target.parent.mkdir(parents=True)
                    (stage / relative).replace(target)
                (stage / "manifest.json").replace(output / "manifest.json")
            except BaseException:
                rmtree(output)
                raise
    print(f"{manifest['rows']:,} rows saved to {output}")


if __name__ == "__main__":
    main()
