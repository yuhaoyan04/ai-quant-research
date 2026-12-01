"""Supervise the pinned intraday archives until the five-minute snapshot passes coverage checks."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from subprocess import CalledProcessError, Popen, run
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from audit_intraday_5m import BEIJING_BLOCKS, audit, publish_accepted_endpoints, seal_bars
from build_intraday_5m_qfq import DEFAULT as FIVE, MINUTE_ROOT, save_json
from build_bse_5m_archive import ALIGNED as BEIJING, RAW as BEIJING_RAW, REPAIR_ALIGNED as BEIJING_REPAIR
from build_bse_5m_archive import REPAIR_RAW as BEIJING_REPAIR_RAW
from build_early_minute_repair import WORK as EARLY_REPAIR
from build_minute_fallback_5m import ARCHIVE as ALTERNATE, ARCHIVE_HISTORY, OUTPUT as ALTERNATE_ALIGNED
from build_minute_fallback_suncong import OUTPUT as SUNCONG_REPAIR, RAW as SUNCONG_RAW
from build_minute_fallback_zip import OUTPUT as ZIP_ALIGNED
from build_minute_qfq import BASE
from build_trade_history_repair import OUTPUT as TRADE_HISTORY, RAW as TRADE_HISTORY_RAW
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


ARCHIVES = {
    "early": BASE / "minute_early_5m_v1",
    "history": BASE / "minute_open_archive_v1",
    "supplement": BASE / "minute_early_supplement_v1",
    "trades": BASE / "trades_latest_2026_v1",
    "historical_trades": TRADE_HISTORY_RAW,
    "alternative": ALTERNATE,
    "alternative_history": ARCHIVE_HISTORY,
    "yuanbosz": BASE / "minute_yuanbosz_archive_v1",
}
LATEST = BASE / "minute_latest_2026_v1"
SUPPLEMENT = MINUTE_ROOT / "minute/source=early_supplement"
LABELS = FIVE.parent / "daily_execution_labels_v5"
CODE_CHANGES = ROOT / "config/historical_stock_code_changes.csv"
REVISED_QFQ = FIVE.parent / "daily_qfq_code_changes_v1"
REVISED_DAILY = FIVE.parent / "minute_qfq_code_changes_v1"
REVISED_FIVE = FIVE.parent / "intraday_5m_qfq_code_changes_v1"
AMOUNT_QFQ = FIVE.parent / "daily_qfq_amount_verified_v1"
AMOUNT_DAILY = FIVE.parent / "minute_qfq_amount_verified_v1"
SESSION_DAILY = FIVE.parent / "minute_qfq_session_verified_v1"
DISCLOSED_SESSION_DAILY = FIVE.parent / "minute_qfq_session_disclosed_v1"
BSE_SESSION_FILES = BASE / "bse_session_reference_v1"
ZIP_QUEUE = FIVE / "confirmed_history_gap_queue.parquet"
ZIP_QUEUE_PROGRESS = ZIP_ALIGNED / f"{ZIP_QUEUE.stem}_progress.json"
ANNUAL_REPAIR = MINUTE_ROOT / "acceptance_candidates/annual_history"
ANNUAL_ALIGNED = FIVE / "candidates/annual_history"
ZIP_REPAIR = MINUTE_ROOT / "acceptance_candidates/zip_history"
ZIP_REPAIR_ALIGNED = FIVE / "candidates/zip_history"
BEIJING_REPAIR_ALIGNED = FIVE / "candidates/bj_history"
ACCEPTANCE_BACKLOG = FIVE / "acceptance_backlog.parquet"
ZIP_REPAIR_PROGRESS = ZIP_REPAIR / f"{ACCEPTANCE_BACKLOG.stem}_progress.json"
EXTRA_REPAIR_STATUS = {"sse_old_codes": "acceptance_backlog_progress.json", "bse_old_codes": "acceptance_backlog_progress.json",
                       "bse_odd_lots": "progress.json", "yuanbosz": "progress.json",
                       "yuanbosz_rounded_lots": "progress.json", "wstock_trial": "progress.json",
                       "suncong": "progress.json", "suncong_odd_lots": "progress.json"}
SUNCONG_REQUEST = SUNCONG_RAW / "request.parquet"
SUNCONG_ALIGNED = FIVE / "candidates/suncong"
SH_REPAIR = MINUTE_ROOT / "acceptance_candidates/sh_late"
SH_REPAIR_STATUS = BASE / "minute_sh_5m_repair_v1/progress.json"
SH_ALIGNED = FIVE / "candidates/sh_late"
SH_RETRY_RAW = BASE / "minute_sh_5m_final_retry_v1"
SH_RETRY = MINUTE_ROOT / "acceptance_candidates/sh_final_retry"
SH_RETRY_ALIGNED = FIVE / "candidates/sh_final_retry"
TRADE_HISTORY_ALIGNED = FIVE / "candidates/historical_executions"
PERMANENT = ("HTTP 401", "HTTP 403", "HTTP 404", "HTTP 410")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def has_owner(path: Path) -> bool:
    try:
        original = path.read_bytes()
    except FileNotFoundError:
        return False
    try:
        pid = int(json.loads(original)["pid"])
        if Path(f"/proc/{pid}/cmdline").read_bytes():
            return True
    except (ValueError, KeyError):
        return True
    except FileNotFoundError:
        pass
    try:
        if path.read_bytes() == original:
            path.unlink()
    except FileNotFoundError:
        pass
    return False


def download_command(folder: Path, source: dict, settings: dict) -> list[str]:
    args = ["scripts/download_minute_archive.py", "--output", str(folder),
            "--repo", source["repo"], "--revision", source["revision"],
            "--workers", str(settings["workers"]), "--request-interval", str(settings["request_interval_seconds"])]
    if "selection_sha256" in source:
        args += ["--include-paths", str(folder / "selected_paths.txt")]
    if "trade_dates" in source:
        return [*args, "--modelscope-trades", *source["trade_dates"]]
    for prefix in source["prefixes"]:
        args += ["--prefix", prefix]
    return [*args, "--suffix", source["suffix"]]


def archive_counts(folder: Path, files: list[dict], progress: dict, active: bool) -> tuple[int, int]:
    if active and len(files) > 100:
        return progress.get("verified_files", 0), progress.get("verified_bytes", 0)
    sizes = [(folder / item["path"]).stat().st_size for item in files if (folder / item["path"]).is_file()]
    return len(sizes), sum(sizes)


def key_codes(table: pa.Table) -> np.ndarray:
    codes = table["instrument_id"].to_pandas()
    exchange = codes.str[:2].map({"sh": 0, "sz": 1, "bj": 2}).to_numpy(dtype=np.int64)
    ticker = codes.str[3:].to_numpy(dtype=np.int64)
    date = table["trade_date"].to_numpy().astype("datetime64[D]").astype(np.int64)
    return ((exchange * 1_000_000 + ticker) << 32) | date


def write_missing_stock_days(output: Path, daily_root: Path) -> int:
    keys = ["instrument_id", "trade_date"]
    aligned = [key_codes(pq.ParquetFile(receipt.parent / "endpoints.parquet").read(columns=keys))
               for receipt in sorted(output.glob("audit/source=*/**/manifest.json"))]
    present = np.concatenate([*aligned, np.array([np.iinfo(np.int64).max])])
    present.sort()
    final = output / "missing_stock_days.parquet"
    staging = final.with_suffix(".parquet.tmp")
    daily_parts = sorted(daily_root.glob("daily/year=*/data.parquet"))
    schema = pq.ParquetFile(daily_parts[0]).read(columns=keys).schema
    count = 0
    with pq.ParquetWriter(staging, schema, compression="zstd") as writer:
        for path in daily_parts:
            table = pq.ParquetFile(path).read(columns=keys)
            expected = key_codes(table)
            missing = present[np.searchsorted(present, expected)] != expected
            count += int(missing.sum())
            writer.write_table(table.filter(pa.array(missing)))
    staging.replace(final)
    return count


def publish_labels(price_manifest: dict, endpoints: Path, daily_prices: Path | None = None) -> dict:
    while has_owner(LABELS.parent / f".{LABELS.name}.lock"):
        time.sleep(10)
    prior = read_json(LABELS / "manifest.json")
    if (prior.get("intraday_source_sha256", {}).get("adjusted_minute_endpoints") == price_manifest["sha256"]
            and prior.get("qfq_manifest_sha256") == price_manifest["qfq_manifest_sha256"]):
        return prior
    args = [sys.executable, "-u", "-m", "quant_research.daily_execution_labels", "--daily-fallbacks",
            "--minute-endpoints", str(endpoints), "--auction-prices",
            str(BASE / "auction_sample_recent_v1/auction_prices.parquet")]
    if daily_prices is not None:
        args.extend(["--qfq-source", str(daily_prices), "--from-prices-only"])
    if not LABELS.exists():
        run([*args, "--output", str(LABELS)], cwd=ROOT, check=True)
    else:
        with TemporaryDirectory(prefix="a-share-labels-") as temp:
            stage = Path(temp) / "labels"
            run([*args, "--output", str(stage)], cwd=ROOT, check=True)
            manifest = read_json(stage / "manifest.json")
            with exclusive_lock(LABELS.parent / f".{LABELS.name}.lock"):
                for relative in [*manifest["partitions"], "manifest.json"]:
                    target = LABELS / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    candidate = target.with_suffix(target.suffix + ".refresh")
                    copyfile(stage / relative, candidate)
                    candidate.replace(target)
    return read_json(LABELS / "manifest.json")


def verify_release(archives: dict, jobs: dict) -> dict:
    for name in ("trades", "daily", "supplement", "five"):
        args = [arg for arg in jobs[name][1] if arg != "--follow"]
        run([sys.executable, "-u", *args, *(["--publish"] if name == "five" else [])], cwd=ROOT, check=True)
    endpoint = read_json(FIVE / "endpoints.json")
    if endpoint["sha256"] != sha256_file(FIVE / "endpoints.parquet"):
        raise ValueError("Five-minute endpoint checksum mismatch")
    coverage = endpoint["coverage_by_year_exchange"]
    missing = write_missing_stock_days(FIVE, MINUTE_ROOT)
    fallback = {}
    alternatives = {"annual_five_minute": ("scripts/build_minute_fallback_5m.py", ALTERNATE_ALIGNED),
                    "annual_one_minute_zip": ("scripts/build_minute_fallback_zip.py", ZIP_ALIGNED)}
    for name, (command, directory) in alternatives.items():
        if not missing:
            break
        if directory == ALTERNATE_ALIGNED and archives.get("alternative", {}).get("state") != "complete":
            continue
        try:
            run([sys.executable, "-u", command, "--missing", str(FIVE / "missing_stock_days.parquet")],
                cwd=ROOT, check=True)
        except CalledProcessError as error:
            fallback[name] = {"error": str(error)}
            continue
        fallback[name] = read_json(directory / (
            "missing_stock_days_progress.json" if directory == ZIP_ALIGNED else "progress.json"))
        if fallback[name].get("accepted", 0):
            run([sys.executable, "-u", "scripts/build_intraday_5m_qfq.py", "--publish"], cwd=ROOT, check=True)
            endpoint = read_json(FIVE / "endpoints.json")
            if endpoint["sha256"] != sha256_file(FIVE / "endpoints.parquet"):
                raise ValueError("Fallback endpoint checksum mismatch")
            coverage = endpoint["coverage_by_year_exchange"]
            missing = write_missing_stock_days(FIVE, MINUTE_ROOT)
    if missing != sum(row["missing_stock_days"] for row in coverage):
        raise ValueError("Security-day coverage does not match the endpoint manifest")
    output, daily, daily_prices = FIVE, MINUTE_ROOT, None
    revised = read_json(REVISED_DAILY / "daily_manifest.json")
    if revised:
        if revised["upstream_manifest_sha256"] != sha256_file(REVISED_QFQ / "manifest.json"):
            raise ValueError("Corrected minute reference points to a different daily price snapshot")
        while has_owner(REVISED_FIVE / ".acceptance.lock"):
            time.sleep(10)
        run([sys.executable, "-u", "scripts/rebase_intraday_code_changes.py", "--source", str(FIVE),
             "--output", str(REVISED_FIVE), "--daily", str(REVISED_DAILY), "--code-changes", str(CODE_CHANGES)],
            cwd=ROOT, check=True)
        output, daily, daily_prices = REVISED_FIVE, REVISED_DAILY, REVISED_QFQ
    amount_reference = read_json(AMOUNT_DAILY / "daily_manifest.json")
    if amount_reference:
        base = amount_reference["verified_amount_repairs"]["previous_manifest_sha256"]
        if (base != sha256_file(daily / "daily_manifest.json")
                or amount_reference["upstream_manifest_sha256"] != sha256_file(AMOUNT_QFQ / "manifest.json")):
            raise ValueError("Amount repairs are based on a different daily price snapshot")
        daily, daily_prices = AMOUNT_DAILY, AMOUNT_QFQ
    for session_daily in (DISCLOSED_SESSION_DAILY, SESSION_DAILY):
        session_reference = read_json(session_daily / "daily_manifest.json")
        if not session_reference:
            continue
        base = session_reference["verified_regular_sessions"]["previous_manifest_sha256"]
        if (base != sha256_file(daily / "daily_manifest.json")
                or session_reference["upstream_manifest_sha256"] != sha256_file(daily_prices / "manifest.json")):
            raise ValueError("Regular-session totals are based on a different daily price snapshot")
        daily = session_daily
        break
    accepted = audit(output, daily)
    expected = accepted["expected_stock_days"]
    blocks = BEIJING_BLOCKS if daily == DISCLOSED_SESSION_DAILY else None
    if accepted["state"] != "passed":
        if not accepted["shard_errors"] and not accepted["unexpected_stock_days"]:
            with exclusive_lock(output / ".acceptance.lock"):
                publish_accepted_endpoints(output, daily, accepted, workers=8,
                                           beijing_blocks=blocks, daily_prices=daily_prices)
        return {"state": "source_gaps" if accepted["missing_stock_days"] else "acceptance_open",
                "expected_stock_days": expected, "accepted_stock_days": accepted["accepted_stock_days"],
                "accepted_daily_total_differences": accepted["accepted_daily_total_differences"],
                "missing_stock_days": accepted["missing_stock_days"],
                "invalid_stock_days": accepted["invalid_stock_days"], "fallback": fallback}
    with exclusive_lock(output / ".build.lock"):
        sealed = seal_bars(output, daily, accepted, beijing_blocks=blocks)
    endpoint_path = sealed / "endpoints.parquet"
    sealed_endpoint = read_json(sealed / "endpoints.json")
    if sha256_file(endpoint_path) != sealed_endpoint["sha256"]:
        raise ValueError("Sealed endpoint checksum mismatch")
    labels = publish_labels(sealed_endpoint, endpoint_path, daily_prices)
    if labels["intraday_source_sha256"]["adjusted_minute_endpoints"] != sealed_endpoint["sha256"]:
        raise ValueError("Labels and five-minute endpoints come from different builds")
    for relative, item in labels["partitions"].items():
        if sha256_file(LABELS / relative) != item["sha256"]:
            raise ValueError(f"Label partition checksum mismatch: {relative}")
    release = {"state": "complete", "expected_stock_days": expected, "missing_stock_days": 0, "invalid_stock_days": 0,
               "snapshot_sha256": accepted["snapshot_sha256"], "bars_manifest_sha256": sha256_file(sealed / "bars_manifest.json"),
               "sealed_path": str(sealed.relative_to(FIVE.parent)), "endpoint_sha256": sealed_endpoint["sha256"],
               "label_manifest_sha256": sha256_file(LABELS / "manifest.json")}
    save_json(FIVE / "release_manifest.json", release)
    return {**release, "fallback": fallback}


def main() -> None:
    inventories = {name: record for name, path in ARCHIVES.items() if (record := read_json(path / "inventory.json"))}
    jobs = {
        "trades": (LATEST / ".build.lock", ["scripts/build_minutes_from_trade_archive.py", "--archive",
                   str(ARCHIVES["trades"]), "--output", str(LATEST), "--follow"]),
        "historical_trades": (TRADE_HISTORY / ".build.lock", ["scripts/build_trade_history_repair.py", "--follow"]),
        "align_historical_trades": (TRADE_HISTORY_ALIGNED / ".build.lock", ["scripts/build_intraday_5m_qfq.py",
                                    "--candidate", str(TRADE_HISTORY), "--candidate-source", "trades_1m",
                                    "--output", str(TRADE_HISTORY_ALIGNED)]),
        "bse_session_disclosed": (BSE_SESSION_FILES / ".build.lock", ["scripts/build_bse_session_reference.py",
                                  "--use-block-trades"]),
        "daily": (MINUTE_ROOT / ".build.lock", ["scripts/build_minute_qfq.py", "--follow"]),
        "supplement": (SUPPLEMENT / ".build.lock", ["scripts/build_early_minute_supplement.py"]),
        "beijing": (BEIJING / ".build.lock", ["scripts/build_bse_5m_archive.py"]),
        "fallback": (ALTERNATE_ALIGNED / ".build.lock", ["scripts/build_minute_fallback_5m.py", "--confirmed-history"]),
        "zip": (ZIP_ALIGNED / ".build.lock", ["scripts/build_minute_fallback_zip.py", "--missing", str(ZIP_QUEUE)]),
        "annual_repair": (ANNUAL_REPAIR / ".build.lock", ["scripts/build_minute_fallback_5m.py", "--missing",
                          str(ACCEPTANCE_BACKLOG), "--through", "2026-08-06", "--output", str(ANNUAL_REPAIR)]),
        "align_repairs": (ANNUAL_ALIGNED / ".build.lock", ["scripts/build_intraday_5m_qfq.py", "--candidate",
                          str(ANNUAL_REPAIR), "--output", str(ANNUAL_ALIGNED)]),
        "zip_repair": (ZIP_REPAIR / ".build.lock", ["scripts/build_minute_fallback_zip.py", "--missing",
                       str(ACCEPTANCE_BACKLOG), "--repair-history", "--output", str(ZIP_REPAIR)]),
        "early_repair": (EARLY_REPAIR / ".build.lock", ["scripts/build_early_minute_repair.py"]),
        "bj_repair": (BEIJING_REPAIR / ".build.lock", ["scripts/build_bse_5m_archive.py", "--missing", str(ACCEPTANCE_BACKLOG)]),
        "align_bj_repairs": (BEIJING_REPAIR_ALIGNED / ".build.lock", ["scripts/build_intraday_5m_qfq.py", "--candidate",
                             str(BEIJING_REPAIR), "--candidate-source", "bj_5m", "--output", str(BEIJING_REPAIR_ALIGNED)]),
        "sh_late": (SH_REPAIR / ".build.lock", ["scripts/build_bse_5m_archive.py", "--missing", str(ACCEPTANCE_BACKLOG), "--exchange", "sh"]),
        "align_sh": (SH_ALIGNED / ".build.lock", ["scripts/build_intraday_5m_qfq.py", "--candidate",
                     str(SH_REPAIR), "--candidate-source", "fallback_5m", "--output", str(SH_ALIGNED)]),
        "collect_sh_retry": (SH_RETRY / ".build.lock", ["scripts/build_bse_5m_archive.py", "--exchange", "sh",
                             "--missing", str(SH_RETRY_RAW / "request.parquet"), "--page-size", "480",
                             "--raw-output", str(SH_RETRY_RAW), "--output", str(SH_RETRY)]),
        "align_sh_retry": (SH_RETRY_ALIGNED / ".build.lock", ["scripts/build_intraday_5m_qfq.py", "--candidate",
                           str(SH_RETRY), "--candidate-source", "fallback_5m", "--output", str(SH_RETRY_ALIGNED)]),
        "align_zip_repairs": (ZIP_REPAIR_ALIGNED / ".build.lock", ["scripts/build_intraday_5m_qfq.py", "--candidate",
                              str(ZIP_REPAIR), "--candidate-source", "fallback_1m", "--output", str(ZIP_REPAIR_ALIGNED)]),
        "collect_suncong": (SUNCONG_REPAIR / ".build.lock", ["scripts/build_minute_fallback_suncong.py", "--missing",
                            str(SUNCONG_REQUEST)]),
        "align_suncong": (SUNCONG_ALIGNED / ".build.lock", ["scripts/build_intraday_5m_qfq.py", "--candidate",
                           str(SUNCONG_REPAIR), "--candidate-source", "fallback_1m", "--output", str(SUNCONG_ALIGNED)]),
        "five": (FIVE / ".build.lock", ["scripts/build_intraday_5m_qfq.py", "--follow"]),
    }
    children: dict[str, Popen] = {}
    retry: dict[str, tuple[int, int, float]] = {}
    result = {}
    last_verified = ()
    recheck_at = 0.0
    last_audit = ()
    next_audit = 0.0
    status_path = FIVE / "supervision.json"

    def active(name: str, lock: Path) -> bool:
        child = children.get(name)
        return (child is not None and child.poll() is None) or has_owner(lock)

    def restart(name: str, args: list[str], files_ready: int) -> bool:
        before, tries, after = retry.get(name, (-1, 0, 0))
        if files_ready > before:
            tries, after = 0, 0
        if name == "download_trades" and tries >= 5 and time.monotonic() >= after + 3600:
            tries, after = 0, 0
        if time.monotonic() < after or tries >= 5:
            return tries < 5
        print(f"Starting {name} at {files_ready} files", flush=True)
        children[name] = Popen([sys.executable, "-u", *args], cwd=ROOT)
        retry[name] = files_ready, tries + 1, time.monotonic() + min(60 * 2 ** tries, 900)
        return True

    monitor_lock = FIVE / ".monitor.lock"
    if has_owner(monitor_lock):
        raise RuntimeError("Another intraday supervisor is already running")
    with exclusive_lock(monitor_lock):
        while True:
            archives = {}
            pending = False
            for name, folder in ARCHIVES.items():
                if name not in inventories:
                    continue
                current = read_json(folder / "progress.json")
                files = inventories[name]["files"]
                live = active(f"download_{name}", folder / ".download.lock")
                count, size = archive_counts(folder, files, current, live)
                errors = {path: error for path, error in current.get("errors", {}).items() if not (folder / path).is_file()}
                permanent = sum(error.startswith(PERMANENT) for error in errors.values())
                expected_bytes = sum(item["bytes"] for item in files)
                state = "complete" if count == len(files) and size == expected_bytes else "running"
                if not live and state != "complete":
                    can_retry = permanent < len(files) - count and restart(
                        f"download_{name}", download_command(folder, inventories[name]["source"], current), count)
                    state = "retrying" if can_retry else "source_blocked"
                archives[name] = {"state": state, "files": count, "expected_files": len(files), "bytes": size,
                                  "expected_bytes": expected_bytes, "errors": len(errors), "permanent_errors": permanent}
                if name == "trades":
                    partial_bytes = 0
                    for part in folder.glob("*/*.partial"):
                        try:
                            partial_bytes += part.stat().st_size
                        except FileNotFoundError:
                            continue
                    archives[name]["partial_bytes"] = partial_bytes
                pending |= live or state == "retrying"

            stages = {name: active(name, lock) for name, (lock, _) in jobs.items()}
            bj = read_json(BEIJING_RAW / "progress.json")
            bj_repair = read_json(BEIJING_REPAIR_RAW / "progress.json")
            sh_repair = read_json(SH_REPAIR_STATUS)
            sh_aligned = read_json(SH_ALIGNED / "progress.json")
            sh_ready = sh_repair.get("verified_files", 0)
            sh_remaining = sh_ready - sh_aligned.get("sources", {}).get("fallback_5m", {}).get("partitions", 0)
            sh_finished = sh_repair.get("state") in ("complete", "pass_finished")
            requested = bj.get("expected_files")
            bj_ready = bj.get("verified_files", 0)
            if not stages["beijing"] and (requested is None or requested > bj_ready):
                retrying = restart("beijing", jobs["beijing"][1], bj_ready)
                pending |= retrying
                stages["beijing"] = active("beijing", BEIJING / ".build.lock")
            archives["beijing"] = {"state": "complete" if bj.get("state") == "complete"
                                   else "running" if stages["beijing"] else "source_blocked",
                                   "files": bj_ready, "expected_files": requested,
                                   "expected_stock_days": bj.get("expected_stock_days"),
                                   "matched_stock_days": bj.get("matched_stock_days"),
                                   "errors": len(bj.get("errors", {}))}
            suncong_ready = read_json(SUNCONG_REPAIR / "progress.json").get("state") == "pass_finished"
            sh_retry = read_json(SH_RETRY_RAW / "progress.json")
            sh_retry_ready = sh_retry.get("state") in ("complete", "pass_finished")
            historical_archive = archives.get("historical_trades", {})
            historical_repair = read_json(TRADE_HISTORY / "progress.json")
            block_archive = read_json(BSE_SESSION_FILES / "block_trades/progress.json")
            uses = {"trades": archives["trades"]["state"] in ("running", "retrying"),
                    "historical_trades": historical_archive.get("files", 0) > historical_repair.get("checked_files", 0),
                    "align_historical_trades": historical_archive.get("state") == "complete"
                                               and historical_repair.get("state") == "pass_finished"
                                               and historical_repair.get("checked_files") == historical_archive["files"]
                                               and not (TRADE_HISTORY_ALIGNED / "progress.json").is_file(),
                    "bse_session_disclosed": block_archive.get("state") == "complete"
                                             and not (DISCLOSED_SESSION_DAILY / "daily_manifest.json").is_file(),
                    "daily": any(archives[k]["state"] in ("running", "retrying") for k in ("early", "history"))
                             or stages["trades"],
                    "supplement": archives["supplement"]["state"] in ("running", "retrying"),
                    "fallback": archives.get("alternative", {}).get("state") == "complete"
                                and not (ALTERNATE_ALIGNED / "history_progress.json").exists(),
                    "zip": ZIP_QUEUE.is_file() and read_json(ZIP_QUEUE_PROGRESS).get("state") != "pass_finished",
                    "annual_repair": ACCEPTANCE_BACKLOG.is_file() and not (ANNUAL_REPAIR / "progress.json").exists(),
                    "align_repairs": (ANNUAL_REPAIR / "progress.json").is_file()
                                     and not (ANNUAL_ALIGNED / "progress.json").exists(),
                    "zip_repair": ACCEPTANCE_BACKLOG.is_file() and not stages["zip"]
                                  and read_json(ZIP_REPAIR_PROGRESS).get("state") != "pass_finished",
                    "early_repair": ACCEPTANCE_BACKLOG.is_file()
                                    and read_json(EARLY_REPAIR / "progress.json").get("state") != "pass_finished",
                    "bj_repair": ACCEPTANCE_BACKLOG.is_file() and bj_repair.get("state") not in ("complete", "pass_finished"),
                    "align_bj_repairs": bj_repair.get("state") in ("complete", "pass_finished")
                                        and not (BEIJING_REPAIR_ALIGNED / "progress.json").exists(),
                    "sh_late": ACCEPTANCE_BACKLOG.is_file() and not sh_finished,
                    "align_sh": sh_remaining >= 25 or (sh_finished and sh_remaining > 0),
                    "collect_sh_retry": (SH_RETRY_RAW / "request.parquet").is_file() and not sh_retry_ready,
                    "align_sh_retry": sh_retry_ready and not (SH_RETRY_ALIGNED / "progress.json").is_file(),
                    "align_zip_repairs": read_json(ZIP_REPAIR_PROGRESS).get("state") == "pass_finished"
                                         and not (ZIP_REPAIR_ALIGNED / "progress.json").exists(),
                    "collect_suncong": SUNCONG_REQUEST.is_file() and not suncong_ready,
                    "align_suncong": suncong_ready and not (SUNCONG_ALIGNED / "progress.json").exists(),
                    "five": any(stages[name] for name in ("trades", "daily", "supplement", "beijing", "fallback", "zip"))}
            progress = read_json(FIVE / "progress.json")
            partitions = sum(s["partitions"] for s in progress.get("sources", {}).values())
            candidates = sum(1 for _ in FIVE.glob("candidates/*/audit/source=*/**/manifest.json"))
            for name, (lock, args) in jobs.items():
                if uses.get(name) and not stages[name]:
                    pending |= restart(name, args, sh_ready if name in ("sh_late", "align_sh") else partitions)
                    stages[name] = active(name, lock)
            extra_repairs = {"sh_late": {"input": sh_repair, "aligned": sh_aligned},
                             "sh_final_retry": {"input": sh_retry,
                                                "aligned": read_json(SH_RETRY_ALIGNED / "progress.json")},
                             "historical_trades": {"input": historical_repair,
                                                   "aligned": read_json(TRADE_HISTORY_ALIGNED / "progress.json")}}
            for name, progress_name in EXTRA_REPAIR_STATUS.items():
                source = MINUTE_ROOT / "acceptance_candidates" / name
                aligned = FIVE / "candidates" / name
                stages[name] = has_owner(source / ".build.lock") or has_owner(aligned / ".build.lock")
                extra_repairs[name] = {"input": read_json(source / progress_name), "aligned": read_json(aligned / "progress.json")}
            snapshot = {"updated_utc": datetime.now(timezone.utc).isoformat(), "archives": archives,
                        "stages_active": stages, "aligned": progress.get("sources", {}),
                        "fallback_checks": {"annual_five_minute": read_json(ALTERNATE_ALIGNED / "history_progress.json"),
                                            "annual_recent_candidates": read_json(FIVE / "candidates/annual_2026/progress.json"),
                                            "annual_historical_candidates": read_json(ANNUAL_REPAIR / "progress.json"),
                                            "zip_historical_candidates": read_json(ZIP_REPAIR_PROGRESS),
                                            "early_five_minute_repair": read_json(EARLY_REPAIR / "5m/progress.json"),
                                            "early_one_minute_repair": read_json(EARLY_REPAIR / "1m/progress.json"),
                                            "beijing_historical_repair": bj_repair,
                                            "annual_one_minute_zip": read_json(ZIP_ALIGNED / "history_2010.json"),
                                            "historical_gap_queue": read_json(ZIP_QUEUE_PROGRESS), **extra_repairs}}
            stages["beijing_session_reference"] = has_owner(BSE_SESSION_FILES / ".build.lock")
            stages["beijing_block_trades"] = has_owner(BSE_SESSION_FILES / "block_trades/.download.lock")
            daily_session_files = read_json(BSE_SESSION_FILES / "inventory.json")
            snapshot["beijing_session_reference"] = {
                "downloaded_instruments": len(daily_session_files.get("files", {})),
                "expected_instruments": daily_session_files.get("expected_instruments"),
                "downloaded_block_pages": len(block_archive.get("files", {})),
                "expected_block_pages": block_archive.get("expected_pages")}
            session_shas = tuple(sha256_file(manifest) if manifest.is_file() else None
                                 for directory in (SESSION_DAILY, DISCLOSED_SESSION_DAILY)
                                 for manifest in [directory / "daily_manifest.json"])
            signature = (*[a["files"] for a in archives.values()], *session_shas, candidates, partitions)
            audit_lock = FIVE / ".acceptance.lock"
            auditing = active("acceptance", audit_lock)
            audit_signature = (partitions, candidates)
            if (pending or any(stages.values())) and not auditing and last_audit != audit_signature and time.monotonic() >= next_audit:
                children["acceptance"] = Popen([sys.executable, "-u", "scripts/audit_intraday_5m.py"], cwd=ROOT)
                auditing = True
                last_audit = audit_signature
                next_audit = time.monotonic() + 900
            snapshot["stages_active"]["acceptance"] = auditing
            snapshot["acceptance"] = read_json(FIVE / "acceptance_progress.json")
            needs_retry = result.get("state") == "validation_failed" or any(
                part.get("error") or part.get("failed_partitions", 0)
                for part in result.get("fallback", {}).values())
            if pending or auditing or any(stages.values()):
                result = {"state": "running"}
                last_verified = ()
            elif signature != last_verified or (needs_retry and time.monotonic() >= recheck_at):
                save_json(status_path, {**snapshot, "state": "validating"})
                try:
                    result = verify_release(archives, jobs)
                except (CalledProcessError, ValueError, OSError, KeyError, RuntimeError) as error:
                    result = {"state": "validation_failed", "error": str(error)}
                recheck_at = time.monotonic() + 900
                last_verified = (*signature[:-1], sum(s["partitions"] for s in
                                 read_json(FIVE / "progress.json").get("sources", {}).values()))
                print(result, flush=True)
            save_json(status_path, {**snapshot, **result})
            if result["state"] == "complete":
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
