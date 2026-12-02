"""Stage strictly bounded score targets and the two relevant five-minute bars."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.stats import rankdata

from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


DATA = ROOT / "data/processed"
MINUTES = DATA / "a_share_research_20060104_20261125_v1/five_minute"
DAILY = DATA / "a_share_daily_20100104_20261125_median_v2"
V1 = DATA / "a_share_close1d_baselines_v1"
V2 = DATA / "a_share_close1d_baselines_v2"
OUTPUT = DATA / "a_share_close1d_replay_market_v2"
START = date(2020, 1, 2)
END = date(2024, 12, 31)
SPLIT = "2020"
KEYS = ["instrument_id", "trade_date"]
PREFIX = np.array([*range(575, 691, 5), *range(785, 886, 5)])
FIELDS = ["security_id", *KEYS, "pre_close", "close", "is_st", "observed_trade"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_frame(path: Path, frame: pd.DataFrame) -> None:
    partial = path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), partial, compression="zstd")
    partial.replace(path)


def get_sessions() -> pd.DatetimeIndex:
    calendar = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet", columns=["cal_date"],
        filters=[("is_open", "=", "1"), ("cal_date", ">=", str(START)), ("cal_date", "<=", str(END))],
    )
    return pd.DatetimeIndex(pd.to_datetime(calendar["cal_date"])).sort_values()


def score_targets(sessions: pd.DatetimeIndex, depth: int) -> tuple[pd.DataFrame, dict]:
    """Keep a deeper order-preserving prefix so the known-status filter can fill Top 100."""
    revised = load_json(V2 / "manifest.json")
    previous = load_json(V1 / "composites.json")
    fitted = load_json(V1 / "fitted.json")
    if any(v["holdout_accessed"] for v in (revised, previous, fitted)):
        raise ValueError("Expected sealed study-only score artifacts")
    last_signal = sessions[-4].date()  # label1d_known_date is t+3
    key = ["trade_date", "security_id", "available_date"]
    found, selected, provenance = None, [], {}
    for transform in revised["partitions"]:
        files = (
            (V2, revised["partitions"][transform][SPLIT]["scores"], ["direction_equal"]),
            (V1, previous["partitions"][transform][SPLIT]["scores"], ["ic_weight"]),
            (V1, fitted["partitions"][transform][SPLIT]["scores"], revised["fitted"]),
        )
        for root, receipt, names in files:
            path = root / receipt["path"]
            digest = sha256_file(path)
            if digest != receipt["sha256"]:
                raise ValueError(f"Score content differs from its receipt: {path}")
            provenance[str(path.relative_to(ROOT))] = digest
            cols = [name + "_score" for name in names]
            table = pq.read_table(path, columns=[*key, *cols],
                                  filters=[("trade_date", ">=", START), ("trade_date", "<=", last_signal)])
            keys = table.select(key)
            if found is None:
                found = keys
                day = pd.DatetimeIndex(pd.to_datetime(found["trade_date"].to_numpy()))
                exe = pd.DatetimeIndex(pd.to_datetime(found["available_date"].to_numpy()))
                ids = found["security_id"].to_numpy()
                ix = sessions.get_indexer(day)
                if (ix < 0).any() or not np.array_equal(sessions[ix + 1], exe):
                    raise ValueError("Scores do not use the next open session")
                starts = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, len(day)]
                if not np.array_equal(day[starts[:-1]], sessions[:-3]):
                    raise ValueError("Score dates do not cover all eligible research sessions")
                orders = [(a, b, np.argsort(ids[a:b], kind="stable")) for a, b in zip(starts[:-1], starts[1:])]
            elif not found.equals(keys):
                raise ValueError("Candidate score keys differ")
            for name, col in zip(names, cols, strict=True):
                score = table[col].to_numpy()
                if not np.isfinite(score).all():
                    raise ValueError(f"Nonfinite scores for {transform}/{name}")
                idx = np.concatenate([a + tie[np.argsort(-score[a:b][tie], kind="stable")[:depth]] for a, b, tie in orders])
                selected.append(pd.DataFrame({"strategy": f"{transform}_{name}", "trade_date": exe[idx],
                                              "signal_date": day[idx], "security_id": ids[idx], "score": score[idx]}))
    return pd.concat(selected, ignore_index=True), provenance


def screened_score_targets(source: Path, sessions: pd.DatetimeIndex, depth: int,
                           normalize: bool = False, names: set[str] | None = None, complete_decisions: bool = False,
                           evaluation_authorization: Path | None = None) -> tuple[pd.DataFrame, dict, dict]:
    manifest = source / "manifest.json"
    receipt = load_json(manifest)
    strategies = {name: col for name, col in receipt["strategies"].items() if names is None or name in names}
    scope = None
    if evaluation_authorization is not None:
        from quant_research.holdout_authorization import evaluation_scope
        scope = evaluation_scope(evaluation_authorization, START, END)
    if (receipt["holdout_accessed"] and scope is None) or not receipt["listing_notices_sha256"] or not strategies:
        raise ValueError("Expected a screened research-only score receipt")
    path = source / receipt["scores"]["path"]
    digest = sha256_file(path)
    if digest != receipt["scores"]["sha256"]:
        raise ValueError(f"Screened score content differs from its receipt: {path}")
    scores = pd.read_parquet(
        path, columns=["trade_date", "security_id", "available_date", *strategies.values()],
        filters=[("trade_date", ">=", START), ("trade_date", "<=", (sessions[-2] if complete_decisions else sessions[-4]).date())],
    )
    for col in ("trade_date", "available_date"):
        scores[col] = pd.to_datetime(scores[col])
    if scope is not None:
        from quant_research.holdout_authorization import validate_frozen_forecast
        validate_frozen_forecast(scores.trade_date, receipt, scope)
    ix = sessions.get_indexer(scores["trade_date"])
    if (not np.array_equal(scores["trade_date"].unique(), sessions[:-1] if complete_decisions else sessions[:-3])
            or (ix < 0).any() or not np.array_equal(sessions[ix + 1], scores["available_date"])
            or scores.duplicated(["trade_date", "security_id"]).any()
            or not np.isfinite(scores[list(strategies.values())].to_numpy()).all()):
        raise ValueError("Invalid screened score dates, keys or values")
    bars = scores.trade_date.to_numpy()
    security = scores.security_id.to_numpy()
    values = scores[list(strategies.values())].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(bars[1:] != bars[:-1]) + 1, len(bars)]
    selections, normalized = [], []
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        by_id = np.argsort(security[left:right], kind="stable")
        full = values[left:right][by_id]
        chosen = np.argsort(-full, axis=0, kind="stable")[:depth]
        selections.append(left + by_id[chosen])
        if normalize:
            std = full.std(axis=0)
            centered = full - full.mean(axis=0)
            z = np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)
            sized = (2 * (rankdata(full, method="average", axis=0) - 1) / (len(full) - 1) - 1
                     if len(full) > 1 else np.zeros_like(full))
            normalized.append((np.take_along_axis(z, chosen, axis=0), np.take_along_axis(sized, chosen, axis=0)))
    chosen_rows = np.concatenate(selections)
    if normalize:
        zscores, ranks = (np.concatenate(parts) for parts in zip(*normalized, strict=True))
    targets = []
    for i, name in enumerate(strategies):
        rows = chosen_rows[:, i]
        top = pd.DataFrame({"strategy": name, "trade_date": scores.available_date.to_numpy()[rows],
                            "signal_date": bars[rows], "security_id": security[rows], "score": values[rows, i]})
        if normalize:
            top["score_zscore"], top["score_rank"] = zscores[:, i], ranks[:, i]
        targets.append(top)
    extra = {"listing_notices_sha256": receipt["listing_notices_sha256"], "strategies": sorted(strategies)}
    if receipt.get("minimum_listing_age_days"):
        extra.update(minimum_listing_age_days=receipt["minimum_listing_age_days"],
                     listing_age_source_sha256=receipt["listing_age_source_sha256"])
    return pd.concat(targets, ignore_index=True), {str(path): digest, str(manifest): sha256_file(manifest)}, extra


def read_daily(wanted: set[str]) -> pd.DataFrame:
    manifest = load_json(DAILY / "manifest.json")
    frames = []
    for year in range(START.year, END.year + 1):
        part = f"daily/year={year}/data.parquet"
        path = DAILY / part
        if sha256_file(path) != manifest["partitions"][part]["sha256"]:
            raise ValueError(f"Daily input hash mismatch: {path}")
        t = pq.ParquetFile(path).read(columns=FIELDS)
        take = pc.is_in(t["security_id"], value_set=pa.array(sorted(wanted)))
        frames.append(t.filter(take).to_pandas(date_as_object=False))
    result = pd.concat(frames, ignore_index=True)
    result["trade_date"] = pd.to_datetime(result["trade_date"])
    if result.duplicated(["security_id", "trade_date"]).any() or not result.trade_date.between(str(START), str(END)).all():
        raise ValueError("Unexpected daily market keys or uncovered period")
    return result


def minute_market(daily: pd.DataFrame, workers: int) -> pd.DataFrame:
    manifest = load_json(MINUTES / "manifest.json")
    index = pd.read_parquet(
        MINUTES / manifest["security_days"], columns=[*KEYS, "bar_partition"],
        filters=[("trade_date", ">=", pd.Timestamp(START)), ("trade_date", "<=", pd.Timestamp(END))],
    )
    index["trade_date"] = pd.to_datetime(index["trade_date"])
    requested = daily[KEYS].merge(index, on=KEYS, how="inner", validate="one_to_one")
    columns = [*KEYS, "timestamp", "close", "low", "high", "shares", "amount", "quote_valid", "trades_valid"]
    def extract(job) -> pd.DataFrame:
        part, rows = job
        path = MINUTES / manifest["bar_partitions"][str(int(part))]["path"]
        t = pq.read_table(path, columns=columns, use_threads=False,
                          filters=[("trade_date", ">=", rows.trade_date.min()),
                                   ("trade_date", "<=", rows.trade_date.max())])
        groups = t.select(KEYS).to_pandas()
        groups["trade_date"] = pd.to_datetime(groups["trade_date"])
        allowed = pd.MultiIndex.from_frame(groups).isin(pd.MultiIndex.from_frame(rows[KEYS]))
        minute = t["timestamp"].to_numpy().astype("datetime64[m]")
        clock = (minute - minute.astype("datetime64[D]")).astype(int)
        quote = t["quote_valid"].to_numpy()
        valid = t["trades_valid"].to_numpy()
        shares = t["shares"].to_numpy()
        # A zero-volume exclusion requires all 45 pre-cutoff bars to be present and valid.
        prefix = allowed & (clock <= 885) & np.isin(clock, PREFIX)
        code, distinct = pd.factorize(pd.MultiIndex.from_frame(groups), sort=False)
        n = np.bincount(code[prefix & quote & valid], minlength=len(distinct))
        active = np.bincount(code[prefix & valid & (shares > 0)], minlength=len(distinct))
        zero = distinct.to_frame(index=False, name=KEYS).loc[(n == len(PREFIX)) & (active == 0)]
        zero["prefix_zero"] = True
        pre = allowed & (clock == 885) & quote
        ref = t.select([*KEYS, "close"]).filter(pre).to_pandas().rename(columns={"close": "decision_quote"})
        ref["trade_date"] = pd.to_datetime(ref["trade_date"])
        last = t.select([*KEYS, "low", "high", "shares", "amount", "quote_valid", "trades_valid"]).filter(
            allowed & (clock == 895)).to_pandas()
        last["trade_date"] = pd.to_datetime(last["trade_date"])
        if zero.empty:
            return ref.merge(last, on=KEYS, how="outer", validate="one_to_one").assign(prefix_zero=False)
        return ref.merge(last, on=KEYS, how="outer", validate="one_to_one").merge(
            zero, on=KEYS, how="outer", validate="one_to_one")

    jobs = list(requested.groupby("bar_partition", sort=False))
    print(f"Staging {len(requested):,} selected stock-days from {len(jobs):,} files", flush=True)
    if not jobs:
        return daily.assign(decision_quote=np.nan, low=np.nan, high=np.nan, shares=np.nan, amount=np.nan,
                            quote_valid=None, trades_valid=None, prefix_zero=False)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = []
        for count, result in enumerate(pool.map(extract, jobs), 1):
            frames.append(result)
            if count % 1_000 == 0:
                print(f"Read {count:,}/{len(jobs):,} minute partitions", flush=True)
    minutes = pd.concat(frames, ignore_index=True)
    if minutes.duplicated(KEYS).any() or not minutes.trade_date.between(str(START), str(END)).all():
        raise ValueError("Unexpected minute market keys or uncovered period")
    return daily.merge(minutes, on=KEYS, how="left", validate="one_to_one")


def stage_market(required: set[str], workers: int, reuse: Path | None, sources: dict) -> pd.DataFrame:
    previous = None
    if reuse is not None:
        receipt = load_json(reuse / "manifest.json")
        if (receipt["holdout_accessed"] or receipt["first_session"] != str(START)
                or receipt["last_session"] != str(END) or any(receipt.get(k) != v for k, v in sources.items())
                or sha256_file(reuse / "market.parquet") != receipt["files"]["market.parquet"]):
            raise ValueError("Existing market files differ from the sealed research inputs")
        previous = pd.read_parquet(reuse / "market.parquet", filters=[("security_id", "in", sorted(required))])
        required = required - set(previous["security_id"])
        if not required:
            return previous
    market = minute_market(read_daily(required), workers)
    # The archive supplies an earliest known observation as a listing-age proxy.
    coverage = pd.read_parquet(ROOT / "data/a_share_full/instrument_coverage.parquet",
                               columns=["instrument_id", "first_trade_date"],
                               filters=[("first_trade_date", "<=", str(END))])
    coverage["first_trade_date"] = pd.to_datetime(coverage["first_trade_date"])
    market = market.merge(coverage, on="instrument_id", how="left", validate="many_to_one")
    return market if previous is None else pd.concat([previous, market], ignore_index=True)


def main() -> None:
    global DAILY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--depth", type=int, default=768)
    parser.add_argument("--reuse-market", type=Path)
    parser.add_argument("--daily", type=Path, default=DAILY)
    parser.add_argument("--screened-scores", type=Path, action="append")
    parser.add_argument("--normalize-scores", action="store_true")
    parser.add_argument("--strategy", action="append", help="Keep only these screened score columns")
    parser.add_argument("--complete-decisions", action="store_true")
    args = parser.parse_args()
    DAILY = args.daily.resolve()
    if args.depth < 100 or args.workers < 1:
        parser.error("Use at least 100 candidate rows and one worker")
    if args.strategy and not args.screened_scores:
        parser.error("Strategy filtering requires screened scores")
    output = args.output
    with exclusive_lock(output / ".build.lock"):
        manifest = output / "manifest.json"
        if manifest.exists():
            parser.error(f"Already published: {manifest}")
        sessions = get_sessions()
        extra = {}
        if args.screened_scores is None:
            targets, hashes = score_targets(sessions, args.depth)
        else:
            blocks, hashes, names = [], {}, set()
            selected = set(args.strategy) if args.strategy else None
            for score_source in args.screened_scores:
                if selected is not None and selected.isdisjoint(load_json(score_source / "manifest.json")["strategies"]):
                    continue
                block, source_hashes, metadata = screened_score_targets(score_source, sessions, args.depth,
                                                                       args.normalize_scores, selected, args.complete_decisions)
                candidates = set(metadata.pop("strategies"))
                if (extra and extra != metadata) or names & candidates:
                    raise ValueError("Screened score sources must have the same stock-pool controls and unique names")
                extra = metadata
                names.update(candidates)
                hashes.update(source_hashes)
                blocks.append(block)
            if selected is not None and selected != names:
                raise ValueError("Missing an explicitly requested score source")
            extra["strategies"] = sorted(names)
            targets = pd.concat(blocks, ignore_index=True)
        required = set(targets["security_id"])
        print(f"{len(required):,} securities in candidate prefixes; {len(sessions):,} research sessions", flush=True)
        sources = {"minute_index_manifest_sha256": sha256_file(MINUTES / "manifest.json"),
                   "daily_manifest_sha256": sha256_file(DAILY / "manifest.json")}
        market = stage_market(required, args.workers, args.reuse_market, sources)
        write_frame(output / "targets.parquet", targets)
        write_frame(output / "market.parquet", market)
        receipt = {"score_hashes": hashes, "builder_sha256": sha256_file(Path(__file__)), **extra,
                   "normalized_scores": args.normalize_scores, "complete_decisions": args.complete_decisions,
                   "first_session": str(START), "last_session": str(END),
                   "sessions": [str(d.date()) for d in sessions], "candidate_depth": args.depth,
                   "target_rows": len(targets), "market_security_days": len(market), **sources,
                   "reused_market_sha256": None if args.reuse_market is None else sha256_file(args.reuse_market / "market.parquet"),
                   "files": {p: sha256_file(output / p) for p in ("targets.parquet", "market.parquet")},
                   "holdout_accessed": False}
        partial = manifest.with_suffix(".partial")
        partial.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        partial.replace(manifest)
        print(f"Published {manifest}", flush=True)


if __name__ == "__main__":
    main()
