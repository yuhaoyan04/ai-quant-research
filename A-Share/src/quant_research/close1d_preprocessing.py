"""Materialize the research-only features and expanding splits for close1d."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata
import yaml

from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT
from quant_research.listing_status import read_listing_notices, restrictions_at


CONFIG = ROOT / "config/daily_dataset_splits.yaml"
KEYS = ("security_id", "trade_date")
FEATURE_META = (*KEYS, "instrument_id", "available_date", "observed_trade")
TARGET_META = (*KEYS, "entry_date", "exit1d_date", "label1d_known_date")
TRANSFORMS = ("rankx", "zscore")
INDUSTRY_META = ("industry_broad_code", "industry_snapshot_date", "industry_update_date")
SECTOR_CONTEXT = ("sector_momentum_median_20d", "sector_positive_return_share",
                  "sector_momentum_dispersion_20d", "sector_turnover_surprise_median")
TAIL_CONTEXT = ("tail_vwap_vs_daily_vwap", "close_vs_preclose1455", "tail_vwap_vs_preclose1455",
                "close_location_daily", "close_vs_daily_vwap")
RISK_CONTEXT = ("momentum_20d_per_vol", "momentum_120d_per_vol", "reversal_5d_per_vol", "downside_vol_share_60d",
                "amount_trend_20_60d", "industry_size_relative_momentum_20d",
                "industry_size_relative_reversal_5d", "industry_size_relative_roe")


def screen_signal_rows(table: pa.Table, blocked_by_day: dict, end: date, *,
                       require_signal_trade: bool = False,
                       first_trade_dates: pd.Series | None = None,
                       minimum_listing_age_days: int = 0) -> tuple[np.ndarray, dict]:
    """Use signal-close ST status and listing notices available by the next session."""
    execution = table["available_date"].to_numpy()
    status = table["is_st"].to_numpy()
    codes = table["security_id"].to_numpy()
    closed_study = execution >= np.datetime64(end)
    st = status == 1
    unknown = (status != 0) & ~st
    blocked = np.zeros(len(table), dtype=bool)
    for day, ids in blocked_by_day.items():
        if ids:
            rows = execution == np.datetime64(day)
            blocked[rows] = np.isin(codes[rows], tuple(ids))
    keep = ~(closed_study | st | unknown | blocked)
    audit = {
        "input_rows": len(table), "st": int((st & ~closed_study).sum()),
        "unknown_st": int((unknown & ~closed_study).sum()),
        "known_listing_restriction": int((blocked & ~closed_study).sum()),
        "execution_outside_research": int(closed_study.sum()),
    }
    if require_signal_trade:
        no_trade = ~table["observed_trade"].to_numpy() | (table["trade_status"].to_numpy() == 0)
        audit["excluded_signal_halt_or_no_trade"] = int((keep & no_trade).sum())
        keep &= ~no_trade
    if minimum_listing_age_days:
        first = pd.Series(table["instrument_id"].to_numpy()).map(first_trade_dates).to_numpy(dtype="datetime64[D]")
        known_age = ~np.isnat(first) & (first <= table["trade_date"].to_numpy())
        seasoned = known_age & ((execution - first) >= np.timedelta64(minimum_listing_age_days, "D"))
        audit["excluded_recent_listing"] = int((keep & known_age & ~seasoned).sum())
        audit["excluded_unknown_listing_age"] = int((keep & ~known_age).sum())
        keep &= seasoned
    audit["excluded_total"] = int((~keep).sum())
    return keep, audit


def impute_screened_day(values: np.ndarray) -> None:
    """Fill only missing cells from finite donors in the already-screened cross section."""
    missing = np.isnan(values)
    cols = np.flatnonzero(missing.any(axis=0))
    if not len(cols):
        return
    donors = values[:, cols]
    donors[~np.isfinite(donors)] = np.nan
    valid = np.isfinite(donors).any(axis=0)
    medians = np.zeros(len(cols))
    if valid.any():
        with np.errstate(over="ignore"):
            medians[valid] = np.nanmedian(donors[:, valid], axis=0)
        overflow = np.isinf(medians)
        if overflow.any():
            medians[overflow] = np.nanmedian(donors[:, overflow] / 2, axis=0) * 2
    rows, local_cols = np.nonzero(missing[:, cols])
    values[rows, cols[local_cols]] = medians[local_cols]


def transform_day(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transform a complete signal-day matrix, retaining ties and inf order."""
    if not len(values) or np.isnan(values).any():
        raise ValueError("Expected a nonempty, imputed factor cross section")
    ranks = np.zeros_like(values)
    if len(values) > 1:
        ranks = 2 * (rankdata(values, axis=0, method="average") - 1) / (len(values) - 1) - 1

    finite = np.isfinite(values)
    count = np.maximum(finite.sum(axis=0), 1)
    scale = np.max(np.abs(values), axis=0, where=finite, initial=0)
    # Rescaling before the moments also keeps large finite inputs safe to square.
    scaled = np.divide(values, np.where(scale > 0, scale, 1), out=np.zeros_like(values), where=finite)
    mean = scaled.sum(axis=0) / count
    centered = np.subtract(scaled, mean, out=np.zeros_like(values), where=finite)
    std = np.sqrt(np.square(centered).sum(axis=0) / count)
    z = np.divide(centered, std, out=np.zeros_like(values), where=std > 0)
    bounds = 1 + np.max(np.abs(z), axis=0)
    np.copyto(z, bounds, where=np.isposinf(values))
    np.copyto(z, -bounds, where=np.isneginf(values))
    return ranks, z


def raw_units(values: np.ndarray) -> np.ndarray:
    """Keep finite values in native units and encode infinity beyond the finite extrema."""
    finite = np.isfinite(values)
    magnitude = np.maximum(1, np.max(np.abs(values), axis=0, where=finite, initial=0))
    hi = np.maximum(0, np.max(values, axis=0, where=finite, initial=-np.inf))
    lo = np.minimum(0, np.min(values, axis=0, where=finite, initial=np.inf))
    raw = values.copy()
    np.copyto(raw, hi + magnitude * 1e-5, where=np.isposinf(values))
    np.copyto(raw, lo - magnitude * 1e-5, where=np.isneginf(values))
    return raw


def known_industry(frame: pd.DataFrame) -> pd.Series:
    available = (frame.industry_snapshot_date.le(frame.trade_date)
                 & frame.industry_update_date.le(frame.trade_date))
    return frame.industry_broad_code.where(available)


def industry_relative(table: pa.Table, names: list[str]) -> np.ndarray:
    """Subtract group medians using only the industry record visible on the signal day."""
    frame = table.select(["trade_date", *INDUSTRY_META, *names]).to_pandas(date_as_object=False)
    finite = frame[names].where(np.isfinite(frame[names]))
    medians = finite.groupby([frame.trade_date, known_industry(frame)], sort=False).transform("median")
    return (finite - medians).to_numpy()


def sector_context(table: pa.Table) -> np.ndarray:
    names = ["momentum_20d", "qfq_return_1d", "turnover_surprise_20d"]
    frame = table.select(["trade_date", *INDUSTRY_META, *names]).to_pandas(date_as_object=False)
    values = frame[names].where(np.isfinite(frame[names]))
    values["qfq_return_1d"] = values.qfq_return_1d.gt(0).astype(float).where(values.qfq_return_1d.notna())
    groups = values.groupby([frame.trade_date, known_industry(frame)], sort=False)
    count = groups.transform("count")
    return np.column_stack([
        groups.momentum_20d.transform("median").where(count.momentum_20d.ge(5)),
        groups.qfq_return_1d.transform("mean").where(count.qfq_return_1d.ge(5)),
        groups.momentum_20d.transform("std", ddof=0).where(count.momentum_20d.ge(5)),
        groups.turnover_surprise_20d.transform("median").where(count.turnover_surprise_20d.ge(5)),
    ])


def tail_context(table: pa.Table, endpoints: pd.DataFrame) -> np.ndarray:
    names = ["instrument_id", "trade_date", "close", "high", "low", "amount", "volume"]
    frame = table.select(names).to_pandas(date_as_object=False).merge(
        endpoints, on=["instrument_id", "trade_date"], how="left", validate="one_to_one", sort=False,
    )

    def positive(name):
        column = frame[name]
        return column.where(np.isfinite(column) & column.gt(0))

    close, high, low = (positive(name) for name in ("close", "high", "low"))
    near, tail = (positive(name) for name in ("preclose1455", "tail_vwap"))
    vwap = positive("amount") / positive("volume")
    spread = high - low
    location = ((2 * close - high - low) / spread.where(spread.gt(0))).where(~spread.eq(0), 0)
    return np.column_stack([tail / vwap - 1, close / near - 1, tail / near - 1, location, close / vwap - 1])


def unadjusted_endpoints(endpoints: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    values = endpoints.merge(scales, on=["instrument_id", "trade_date"], how="left", validate="one_to_one")
    fields = ["preclose1455", "tail_vwap"]
    needed = values[fields].notna().any(axis=1)
    scale = values.pop("qfq_multiplier")
    if ((~np.isfinite(scale) | scale.le(0)) & needed).any():
        raise ValueError("A valid minute quote requires its original adjustment scale")
    values[fields] = values[fields].div(scale, axis=0)
    return values


def risk_context(table: pa.Table) -> np.ndarray:
    names = ["momentum_20d", "momentum_120d", "reversal_5d", "volatility_20d", "volatility_60d",
             "downside_volatility_60d", "amount_mean_20d", "amount_mean_60d", "log_float_mcap", "roe_proxy"]
    frame = table.select(["trade_date", *INDUSTRY_META, *names]).to_pandas(date_as_object=False)
    v = frame[names].where(np.isfinite(frame[names]))
    vol20 = v.volatility_20d.where(v.volatility_20d.gt(1e-6))
    vol60 = v.volatility_60d.where(v.volatility_60d.gt(1e-6))
    relative = v[["momentum_20d", "reversal_5d", "roe_proxy"]]
    cap = v.log_float_mcap.groupby(frame.trade_date, sort=False).rank(pct=True)
    buckets = np.minimum(2, np.floor(3 * cap))
    groups = relative.groupby([frame.trade_date, known_industry(frame), buckets], sort=False)
    residual = (relative - groups.transform("median")).where(groups.transform("count").ge(10))
    return np.column_stack([v.momentum_20d / vol20, v.momentum_120d / vol60, v.reversal_5d / vol20,
                            v.downside_volatility_60d / vol60, v.amount_mean_20d / v.amount_mean_60d.where(v.amount_mean_60d.gt(0)) - 1,
                            residual])


def write_partition(output: Path, relative: str, table: pa.Table) -> dict:
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    try:
        pq.write_table(table, partial, compression="zstd", row_group_size=65_536)
        digest = sha256_file(partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return {"path": relative, "sha256": digest}


def build(output: Path, config_path: Path, workers: int) -> dict:
    config_digest = sha256_file(config_path)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    r = cfg["research"]
    start, end = r["start_inclusive"], r["end_exclusive"]
    boundaries = r["train_test_boundaries"]
    if (end != cfg["holdout"]["start_inclusive"] or end != date(end.year, 1, 1) or not boundaries
            or boundaries != sorted(set(boundaries)) or not start < boundaries[0] <= boundaries[-1] < end
            or any(d != date(d.year, 1, 1) for d in boundaries)):
        raise ValueError("Expected sorted annual boundaries within research and a separate holdout")
    transforms = tuple(cfg["scoring"]["transforms"])
    if (cfg["timing"]["target"] != "close1d" or not transforms or len(set(transforms)) != len(transforms)
            or not set(transforms) <= {*TRANSFORMS, "raw"}):
        raise ValueError("Expected supported feature transforms for the close1d protocol")
    mode = cfg["features"]["cross_section"]
    if (mode not in {"all_canonical_security_days", "known_non_st_and_no_listing_restriction"}
            or cfg["features"]["label_filter_stage"] != "after_cross_section_transform"):
        raise ValueError("Expected a supported cross section and label filters after feature transforms")
    screened = mode == "known_non_st_and_no_listing_restriction"
    require_signal_trade = not cfg["features"]["retain_nontrading_rows"]
    minimum_age = cfg["features"].get("minimum_listing_age_days", 0)
    if type(minimum_age) is not int or minimum_age < 0 or (require_signal_trade or minimum_age) and not screened:
        raise ValueError("Trade and listing-age rules require supported screened settings")
    coverage_path = (ROOT / cfg["features"]["listing_age_source"]).resolve() if minimum_age else None
    coverage_digest = sha256_file(coverage_path) if coverage_path is not None else None
    first_trade_dates = None
    if coverage_path is not None:
        coverage = pd.read_parquet(coverage_path, columns=["instrument_id", "first_trade_date"],
                                   filters=[("first_trade_date", "<", str(end))])
        first_trade_dates = pd.to_datetime(coverage.set_index("instrument_id", verify_integrity=True).first_trade_date)
    listing_file = (ROOT / cfg["features"]["listing_notices"]).resolve() if screened else None
    listing_digest = sha256_file(listing_file) if listing_file is not None else None
    notices = read_listing_notices(listing_file, end - timedelta(days=1))
    source = (ROOT / cfg["panel"]).resolve()
    if output == source or output in source.parents or source in output.parents:
        raise ValueError("Output must be separate from the source panel")
    source_manifest = source / "manifest.json"
    input_digest = sha256_file(source_manifest)
    upstream = json.loads(source_manifest.read_text(encoding="utf-8"))
    native_factors = upstream["factor_columns"]
    relative_factors = cfg["features"].get("industry_relative_factors", [])
    sector = cfg["features"].get("sector_context", False)
    risk = cfg["features"].get("risk_context", False)
    tail_manifest = cfg["features"].get("tail_context_manifest")
    added = [*(f"industry_relative_{name}" for name in relative_factors),
             *(SECTOR_CONTEXT if sector else ()), *(TAIL_CONTEXT if tail_manifest else ()),
             *(RISK_CONTEXT if risk else ())]
    factors = [*native_factors, *added]
    if (not factors or len(set(factors)) != len(factors)
            or set(relative_factors) - set(native_factors) or added and not screened
            or set(factors) & {*FEATURE_META, *TARGET_META, *upstream["target_columns"]}
            or "close1d" not in upstream["target_columns"]):
        raise ValueError("Expected a unique factor allowlist separate from keys and targets")
    years = list(range(start.year, (end - timedelta(days=1)).year + 1))
    tail_receipt = None
    if tail_manifest:
        tail_manifest = (ROOT / tail_manifest).resolve()
        tail_receipt = json.loads(tail_manifest.read_text(encoding="utf-8"))
        tail_path = tail_manifest.parent / tail_receipt["security_days"]
        checked_hash(tail_path, tail_receipt["sha256"])
        scale_root = ROOT / "data/processed/minute_qfq_session_disclosed_v1"
        scale_manifest = json.loads((scale_root / "daily_manifest.json").read_text(encoding="utf-8"))
        if scale_manifest["upstream_manifest_sha256"] != tail_receipt["qfq_manifest_sha256"]:
            raise ValueError("Minute endpoints and adjustment scales have different daily inputs")

    def process(year: int) -> tuple[str, dict]:
        relative = f"daily/year={year}/data.parquet"
        receipt = upstream["partitions"][relative]
        path = source / relative
        checked_hash(path, receipt["sha256"])
        columns = list(dict.fromkeys([*FEATURE_META, "canonical_security_day", *TARGET_META, "close1d", *native_factors]))
        if relative_factors or sector or risk:
            columns.extend(INDUSTRY_META)
        if sector:
            columns.append("qfq_return_1d")
        scale_hash = None
        if tail_receipt:
            columns.extend(["close", "high", "low", "amount", "volume"])
        if screened:
            columns.append("is_st")
        if require_signal_trade:
            columns.append("trade_status")
        table = pq.ParquetFile(path).read(columns=columns)
        dates = table["trade_date"].to_numpy()
        if (not len(table) or len(table) != receipt["rows"] or np.isnat(dates).any()
                or not np.all(dates.astype("datetime64[Y]") == np.datetime64(str(year)))
                or np.any(dates[1:] < dates[:-1]) or not pc.all(table["canonical_security_day"]).as_py()
                or table["canonical_security_day"].null_count
                or table["security_id"].null_count or table["observed_trade"].null_count
                or table.select(KEYS).to_pandas().duplicated().any()):
            raise ValueError(f"Noncanonical, unordered or duplicate input keys in {relative}")
        use = (dates >= np.datetime64(start)) & (dates < np.datetime64(end))
        if not use.all():
            table, dates = table.filter(pa.array(use)), dates[use]
        if not len(table):
            raise ValueError(f"No research dates in {relative}")
        available = table["available_date"].to_numpy()
        entry = table["entry_date"].to_numpy()
        exit_ = table["exit1d_date"].to_numpy()
        known = table["label1d_known_date"].to_numpy()
        y = table["close1d"].to_numpy()
        finite_target = np.isfinite(y)
        if (not np.all(available > dates)
                or not np.all(((available == entry) & (entry < exit_) & (exit_ < known))[finite_target])):
            raise ValueError(f"Invalid close1d timeline in {relative}")

        screening = None
        if screened:
            blocked = {day: restrictions_at(notices, day).no_buy for day in np.unique(available).tolist() if day < end}
            keep, screening = screen_signal_rows(table, blocked, end, require_signal_trade=require_signal_trade,
                                                 first_trade_dates=first_trade_dates,
                                                 minimum_listing_age_days=minimum_age)
            if not keep.any():
                raise ValueError(f"No eligible signal rows in {relative}")
            table = table.filter(pa.array(keep))
            dates, known, y, finite_target = dates[keep], known[keep], y[keep], finite_target[keep]

        extra = []
        if relative_factors:
            extra.append(industry_relative(table, relative_factors))
        if sector:
            extra.append(sector_context(table))
        if tail_receipt:
            endpoints = pd.read_parquet(
                tail_path, columns=["instrument_id", "trade_date", "preclose1455", "tail_vwap"],
                filters=[("trade_date", ">=", pd.Timestamp(year, 1, 1)),
                         ("trade_date", "<", pd.Timestamp(year + 1, 1, 1))],
            )
            scale_path = scale_root / relative
            scale_hash = sha256_file(scale_path)
            scales = pq.ParquetFile(scale_path).read(columns=["instrument_id", "trade_date", "qfq_multiplier"]
                                                      ).to_pandas(date_as_object=False)
            endpoints = unadjusted_endpoints(endpoints, scales)
            if sha256_file(scale_path) != scale_hash:
                raise ValueError("Minute adjustment scales changed during preprocessing")
            extra.append(tail_context(table, endpoints))
        if risk:
            extra.append(risk_context(table))
        matrix = np.column_stack([*(table[name].to_numpy() for name in native_factors), *extra])
        observed_extra = dict(zip(added, np.isfinite(matrix[:, len(native_factors):]).sum(axis=0).tolist(), strict=True))
        matrices = {name: np.empty(matrix.shape, order="F") for name in transforms}
        day_changes = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
        for left, right in zip(day_changes[:-1], day_changes[1:], strict=True):
            if screened:
                impute_screened_day(matrix[left:right])
            values = matrix[left:right]
            if set(TRANSFORMS) & matrices.keys():
                for name, result in zip(TRANSFORMS, transform_day(values), strict=True):
                    if name in matrices:
                        matrices[name][left:right] = result
            if "raw" in matrices:
                matrices["raw"][left:right] = raw_units(values)
        if any(not np.isfinite(values).all() for values in matrices.values()):
            raise ValueError(f"Non-finite transformed features in {relative}")

        files = {}
        for name, values in matrices.items():
            features = table.select(FEATURE_META)
            for index, factor in enumerate(factors):
                features = features.append_column(factor, pa.array(values[:, index]))
            files[name] = write_partition(output, f"features/{name}/year={year}/data.parquet", features)

        scored = finite_target & (known < np.datetime64(end))
        target = table.select(TARGET_META).append_column("close1d", pa.array(y, mask=~scored))
        target = target.append_column("score_eligible", pa.array(scored))
        training = {}
        for boundary in boundaries:
            if year >= boundary.year:
                continue
            use_train = scored & (dates < np.datetime64(boundary)) & (known < np.datetime64(boundary))
            target = target.append_column(f"train_{boundary.year}_eligible", pa.array(use_train))
            training[str(boundary.year)] = int(use_train.sum())
        files["targets"] = write_partition(output, f"targets/year={year}/data.parquet", target)
        rows = len(table)
        print(f"{year}: {rows:,} signal rows, {int(scored.sum()):,} research labels", flush=True)
        return str(year), {
            "rows": rows, "dates": len(day_changes) - 1,
            "nontrading_rows": rows - int(pc.sum(table["observed_trade"]).as_py()),
            "scorable_rows": int(scored.sum()), "finite_input_labels": int(finite_target.sum()),
            "labels_purged_at_research_end": int((finite_target & ~scored).sum()),
            "training_eligible": training, "source_sha256": receipt["sha256"], "files": files,
            **({"valid_added_factor_rows": observed_extra} if added else {}),
            **({"minute_scale_sha256": scale_hash} if scale_hash else {}),
            **({"screening": screening} if screened else {}),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        partitions = dict(pool.map(process, years))

    folds = {}
    for boundary in boundaries:
        fold = str(boundary.year)
        train_years = [str(year) for year in years if year < boundary.year]
        test_years = [str(year) for year in years if year >= boundary.year]
        folds[fold] = {
            "train": {
                "start_inclusive": str(start), "end_exclusive": str(boundary),
                "label_known_before": str(boundary), "years": train_years, "mask": f"train_{fold}_eligible",
                "rows": sum(partitions[year]["rows"] for year in train_years),
                "eligible_rows": sum(partitions[year]["training_eligible"][fold] for year in train_years),
            },
            "test": {
                "start_inclusive": str(boundary), "end_exclusive": str(end),
                "label_known_before": str(end), "years": test_years, "mask": "score_eligible",
                "rows": sum(partitions[year]["rows"] for year in test_years),
                "eligible_rows": sum(partitions[year]["scorable_rows"] for year in test_years),
            },
        }
    if sha256_file(source_manifest) != input_digest or sha256_file(config_path) != config_digest:
        raise ValueError("Input manifest or experiment configuration changed during the build")
    if listing_file is not None and sha256_file(listing_file) != listing_digest:
        raise ValueError("Listing notices changed during the build")
    if coverage_path is not None and sha256_file(coverage_path) != coverage_digest:
        raise ValueError("Listing age source changed during the build")
    if tail_receipt:
        checked_hash(tail_path, tail_receipt["sha256"])
    return {
        "protocol": cfg["protocol"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_panel": str(source), "source_manifest_sha256": input_digest,
        "config_sha256": config_digest, "builder_sha256": sha256_file(Path(__file__)),
        "rows": sum(part["rows"] for part in partitions.values()),
        "dates": sum(part["dates"] for part in partitions.values()),
        "key_columns": KEYS, "factor_columns": factors, "transforms": transforms,
        "target": "close1d", "holdout_start_inclusive": str(end),
        "cross_section": mode, "listing_notices_sha256": listing_digest,
        "industry_relative_factors": relative_factors,
        "sector_context_factors": list(SECTOR_CONTEXT) if sector else [],
        "tail_context_factors": list(TAIL_CONTEXT) if tail_receipt else [],
        "risk_context_factors": list(RISK_CONTEXT) if risk else [],
        "tail_context_source_sha256": tail_receipt["sha256"] if tail_receipt else None,
        "require_signal_trade": require_signal_trade, "minimum_listing_age_days": minimum_age,
        "listing_age_source_sha256": coverage_digest,
        "holdout_materialized": False, "partitions": partitions, "folds": folds,
    }


def read_split(output: Path, fold: str, role: str, transform: str) -> Iterator[tuple[pa.Table, pa.Table]]:
    """Yield annual (features, targets); train is filtered, test retains all scores."""
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if role not in ("train", "test") or transform not in manifest["transforms"]:
        raise ValueError("Expected a train/test role and a published transform")
    split = manifest["folds"][fold][role]
    for year in split["years"]:
        files = manifest["partitions"][year]["files"]
        x = pq.ParquetFile(output / files[transform]["path"]).read()
        y = pq.ParquetFile(output / files["targets"]["path"]).read(columns=[*TARGET_META, "close1d", split["mask"]])
        if not x.select(KEYS).equals(y.select(KEYS)):
            raise ValueError(f"Features and labels have mismatched keys for {year}")
        if role == "train":
            x, y = x.filter(y[split["mask"]]), y.filter(y[split["mask"]])
        yield x, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("At least one worker is required")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output = (ROOT / cfg["prepared_research"]).resolve()
    with exclusive_lock(output.parent / f".{output.name}.lock"):
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            parser.error(f"Output already published: {output}")
        manifest = build(output, args.config, args.workers)
        partial = manifest_path.with_suffix(".partial")
        partial.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        partial.replace(manifest_path)
    print(f"{manifest['rows']:,} research rows published to {output}", flush=True)


if __name__ == "__main__":
    main()
