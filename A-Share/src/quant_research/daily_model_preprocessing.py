"""Build chronological model inputs from the audited A-share daily panel."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from quant_research.daily_execution_labels import DEFAULT_OUTPUT as LABEL_ROOT, FACTORS as FACTOR_ROOT
from quant_research.daily_execution_labels import KEYS, LABELS
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT
from quant_research.preprocessing import preprocess_cross_section


VERSION = "daily_model_preprocessing_v1"
DEFAULT_OUTPUT = FACTOR_ROOT.parent / VERSION
CONFIG = ROOT / "config/daily_model_preprocessing.yaml"
MODEL_KEYS = ("instrument_id", "security_id", "trade_date", "available_date", "session_id")
TARGET_HORIZONS = {name: end - start for name, (_, start, _, end) in LABELS.items() if start == 1 and end > 1}
KNOWN_DATES = ("label1d_known_date", "label5d_known_date")
TARGET_DATES = ("entry_date", "exit1d_date", "exit5d_date", *KNOWN_DATES)


@dataclass(frozen=True)
class Split:
    name: str
    start: date
    end: date
    label_cutoff: date


def make_splits(first: date, last: date, snapshot_known: date, train_end: date,
                validation_end: date) -> tuple[Split, ...]:
    if not first <= train_end < validation_end < last < snapshot_known:
        raise ValueError("Split dates must be ordered and each split must cover signal history")
    day = timedelta(days=1)
    return (Split("train", first, train_end, train_end),
            Split("validation", train_end + day, validation_end, validation_end),
            Split("test", validation_end + day, last, snapshot_known))


def mask_targets(labels: pa.Table, cutoff: date) -> tuple[pa.Table, dict[str, int]]:
    result = labels.select([*MODEL_KEYS, *TARGET_DATES])
    ready = {h: pc.less_equal(labels[f"label{h}d_known_date"], cutoff) for h in (1, 5)}
    purged = {}
    for name, horizon in TARGET_HORIZONS.items():
        original = labels[name]
        target = pc.if_else(ready[horizon], original, pa.scalar(None, type=original.type))
        result = result.append_column(name, target)
        purged[name] = target.null_count - original.null_count
    return result, purged


def write_partition(stage: Path, kind: str, split: str, year: str, table: pa.Table) -> tuple[str, str]:
    relative = f"{kind}/split={split}/year={year}/data.parquet"
    path = stage / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", row_group_size=65_536)
    return relative, sha256_file(path)


def summarize(splits: tuple[Split, ...], parts: list[dict]) -> dict[str, dict]:
    summary = {}
    for split in splits:
        group = [p for p in parts if p["split"] == split.name]
        if not group:
            raise ValueError(f"No eligible rows in the {split.name} split")
        summary[split.name] = {
            "configured_start_date": str(split.start), "configured_end_date": str(split.end),
            "label_known_through": str(split.label_cutoff),
            "first_signal_date": min(p["first_signal_date"] for p in group),
            "last_signal_date": max(p["last_signal_date"] for p in group),
            "sessions": sum(p["sessions"] for p in group), "rows": sum(p["rows"] for p in group),
            "non_null": {name: sum(p["non_null"][name] for p in group) for name in TARGET_HORIZONS},
            "purged_non_null": {name: sum(p["purged_non_null"][name] for p in group) for name in TARGET_HORIZONS},
        }
    return summary


def build(stage: Path, factor_root: Path, label_root: Path, config: Path, workers: int) -> dict:
    fm_path, lm_path = factor_root / "manifest.json", label_root / "manifest.json"
    factor_manifest, label_manifest = (json.loads(p.read_text(encoding="utf-8")) for p in (fm_path, lm_path))
    upstream = {"factors": sha256_file(fm_path), "labels": sha256_file(lm_path)}
    if (upstream["factors"] != label_manifest["factor_manifest_sha256"]
            or factor_manifest["partitions"].keys() != label_manifest["partitions"].keys()
            or factor_manifest["rows"] != label_manifest["rows"]):
        raise ValueError("Factor and label manifests refer to different data")

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    mad = float(cfg["mad_multiplier"])
    minimum = int(cfg["minimum_cross_section_size"])
    if not np.isfinite(mad) or mad <= 0 or minimum < 2 or workers < 1:
        raise ValueError("Expected positive MAD multiplier, at least two securities and one or more workers")
    calendar = ROOT / "data/a_share_full/calendar.parquet"
    calendar_hash = checked_hash(calendar, label_manifest["calendar_sha256"])
    dates = pq.read_table(calendar, filters=[("is_open", "=", "1")])["cal_date"].to_pylist()
    sessions = np.sort(np.asarray(dates, dtype="datetime64[D]"))
    first, last = (date.fromisoformat(factor_manifest[key]) for key in ("start_date", "end_date"))
    end_session = np.searchsorted(sessions, np.datetime64(last))
    if end_session + 1 >= len(sessions) or sessions[end_session] != np.datetime64(last):
        raise ValueError("The last observation must have a known next market session")
    splits = make_splits(first, last, sessions[end_session + 1].item(),
                         date.fromisoformat(str(cfg["train_end"])), date.fromisoformat(str(cfg["validation_end"])))
    factor_names = [name for names in factor_manifest["factor_groups"].values() for name in names]
    if not factor_names or len(set(factor_names)) != len(factor_names):
        raise ValueError("Factor groups must provide a nonempty list of unique factors")
    derived = [f"{name}__{suffix}" for name in factor_names for suffix in ("z", "missing")]

    def process(relative: str) -> list[dict]:
        match = re.fullmatch(r"daily/year=(\d{4})/data\.parquet", relative)
        if match is None:
            raise ValueError(f"Unexpected upstream partition: {relative}")
        year = match[1]
        fs, ls = factor_root / relative, label_root / relative
        checked_hash(fs, factor_manifest["partitions"][relative]["sha256"])
        checked_hash(ls, label_manifest["partitions"][relative]["sha256"])
        factors = pq.ParquetFile(fs).read(columns=[*KEYS, *factor_names])
        labels = pq.ParquetFile(ls).read(columns=[*KEYS, *TARGET_DATES, *TARGET_HORIZONS])
        if not factors.select(KEYS).equals(labels.select(KEYS)):
            raise ValueError(f"Factor and label keys differ: {relative}")
        eligible = pc.and_(factors["observed_trade"], factors["canonical_security_day"])
        factors, labels = factors.filter(eligible), labels.filter(eligible)
        session_id = factors["session_id"].to_numpy()
        if (np.any(session_id < 0) or np.any(session_id + 1 >= len(sessions))
                or not np.array_equal(sessions[session_id], factors["trade_date"].to_numpy())
                or not np.array_equal(sessions[session_id + 1], factors["available_date"].to_numpy())):
            raise ValueError(f"Feature dates do not match the market calendar: {relative}")

        signal_dates = factors["trade_date"].to_pandas(date_as_object=False)
        enough = signal_dates.groupby(signal_dates, sort=False).transform("size").ge(minimum).to_numpy()
        factors, labels = factors.filter(enough), labels.filter(enough)
        if not len(factors):
            return []
        values = factors.select(["trade_date", *factor_names]).to_pandas(date_as_object=False)
        result = preprocess_cross_section(values, factor_names, date_column="trade_date", mad_multiplier=mad)
        features = factors.select(MODEL_KEYS)
        for name in derived:
            features = features.append_column(name, pa.array(result.features[name]))
        audit = pa.Table.from_pandas(result.audit, preserve_index=False)
        audit = audit.set_column(audit.schema.get_field_index("trade_date"), "trade_date",
                                 pc.cast(audit["trade_date"], pa.date32()))
        parts = []
        for split in splits:
            def in_split(dates: pa.ChunkedArray) -> pa.ChunkedArray:
                return pc.and_(pc.greater_equal(dates, split.start), pc.less_equal(dates, split.end))

            rows = in_split(features["trade_date"])
            x = features.filter(rows)
            if not len(x):
                continue
            targets, purged = mask_targets(labels.filter(rows), split.label_cutoff)
            audit_part = audit.filter(in_split(audit["trade_date"]))
            days = pc.count_distinct(x["trade_date"]).as_py()
            if len(audit_part) != days * len(factor_names) or not x.select(MODEL_KEYS).equals(targets.select(MODEL_KEYS)):
                raise ValueError(f"Audit or target alignment differs: {year} {split.name}")
            files = dict(write_partition(stage, kind, split.name, year, table)
                         for kind, table in (("features", x), ("targets", targets), ("audit", audit_part)))
            span = pc.min_max(x["trade_date"]).as_py()
            parts.append({"split": split.name, "year": year, "rows": len(x), "sessions": days,
                          "first_signal_date": str(span["min"]), "last_signal_date": str(span["max"]),
                          "input_observed_rows": int(eligible.to_numpy().sum()), "audit_rows": len(audit_part),
                          "non_null": {name: len(x) - targets[name].null_count for name in TARGET_HORIZONS},
                          "purged_non_null": purged, "files": files})
        if sum(p["rows"] for p in parts) != len(factors):
            raise ValueError(f"Split ranges dropped eligible dates: {year}")
        print(f"year={year}  {len(factors):,} features", flush=True)
        return parts

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = [part for group in pool.map(process, sorted(factor_manifest["partitions"])) for part in group]
    return {"version": VERSION, "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "builder_sha256": sha256_file(Path(__file__)), "config_sha256": sha256_file(config),
            "preprocessor_sha256": sha256_file(Path(preprocess_cross_section.__code__.co_filename)),
            "upstream_manifest_sha256": upstream, "calendar_sha256": calendar_hash,
            "rows": sum(p["rows"] for p in parts), "feature_columns": derived, "factors": factor_names,
            "target_horizons": TARGET_HORIZONS, "keys": MODEL_KEYS, "upstream_observed_rows": factor_manifest["observed_rows"],
            "settings": {"split_on": "trade_date", "minimum_cross_section_size": minimum, "mad_multiplier": mad,
                         "universe": "canonical observed signal rows, before filtering any target",
                         "normalization": "per-date median/MAD clipping, median imputation, sample z-score and missing flag",
                         "target_maturity": "each label's known date must be on or before its split cutoff"},
            "splits": summarize(splits, parts), "partitions": parts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--factor-source", type=Path, default=FACTOR_ROOT)
    parser.add_argument("--label-source", type=Path, default=LABEL_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        if output.exists():
            parser.error(f"Output already exists: {output}")
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
            stage = Path(directory)
            manifest = build(stage, args.factor_source, args.label_source, args.config, args.workers)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            output.mkdir()
            try:
                for part in manifest["partitions"]:
                    for relative in part["files"]:
                        dest = output / relative
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        (stage / relative).replace(dest)
                (stage / "manifest.json").replace(output / "manifest.json")
            except BaseException:
                rmtree(output)
                raise
    print(f"{manifest['rows']:,} features published to {output}", flush=True)


if __name__ == "__main__":
    main()
