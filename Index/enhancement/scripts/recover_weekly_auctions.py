"""Fetch and reconcile missing weekly opening tapes; resume only verified blocks."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import file_digest
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd

import build_opening_auction
from build_opening_auction import matches
from download_opening_tapes import REPO, REVISION
from index_build.archive_download import download_parquet, write_json
from index_build.weekly_enhancement import rebalance_dates
from index_paths import ENHANCEMENT, WORKSPACE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calendar", type=Path, default=ENHANCEMENT / "data/inception/20261125/calendar.csv")
    parser.add_argument("--daily", type=Path, default=WORKSPACE / "A-Share/data/processed/a_share_audited_research_v60/history.parquet")
    parser.add_argument("--coverage", type=Path, default=ENHANCEMENT / "analysis/csi1000-physical-weekly-v1/auction_coverage.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--file-workers", type=int, default=3)
    parser.add_argument("--range-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Optional bounded acquisition pilot, never full coverage")
    parser.add_argument("--report-output", type=Path, help="New final coverage and preflight directory")
    parser.add_argument("--readiness", type=Path, default=ENHANCEMENT / "analysis/csi1000-readiness-repair-v2/readiness_calendar.csv")
    parser.add_argument("--base-auction-dirs", type=Path, nargs="+", help="Existing verified extracts to include in the final report")
    parser.add_argument("--entitlement-inventory", type=Path, default=WORKSPACE / "A-Share/data/processed/a_share_entitlements_v60/entitlement_inventory.json")
    args = parser.parse_args()
    if args.report_output is not None and (args.report_output.exists() or not args.base_auction_dirs):
        parser.error("Finalization needs a new report directory and the existing extract directories")
    if not 1 <= args.file_workers <= 8 or not 1 <= args.range_workers <= 16 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive limits and bounded worker counts")
    sessions = pd.Index(pd.read_csv(args.calendar, dtype=str).trade_date)
    required = rebalance_dates(sessions, "2020-01-02", "2024-12-31")
    previous = json.loads(args.coverage.read_bytes())
    if previous.get("holdout_accessed") is not False:
        parser.error("Coverage must exclude the enhanced-strategy holdout")
    dates = sorted(required - {row["trade_date"] for row in previous["auction_days"]})
    selected = dates[:args.limit] if args.limit is not None else dates
    args.output.mkdir(parents=True, exist_ok=True)
    with args.daily.open("rb") as file:
        daily_sha = file_digest(file, "sha256").hexdigest()
    with Path(build_opening_auction.__file__).open("rb") as file:
        extractor_sha = file_digest(file, "sha256").hexdigest()
    claim = {"revision": REVISION, "daily_sha256": daily_sha, "required_missing_dates": dates, "selected_dates": selected}
    request = args.output / "request.json"
    if request.exists() and json.loads(request.read_bytes()) != claim:
        parser.error("Resume request differs from the original acquisition")
    write_json(request, claim)

    def recover(day):
        stem = day.replace("-", "")
        target = args.output / "source" / stem / "逐笔成交.parquet"
        url = f"https://www.modelscope.cn/datasets/{REPO}/resolve/{REVISION}/{stem}/{quote('逐笔成交.parquet')}"
        source = download_parquet(url, target, workers=args.range_workers)
        output = args.output / "extracts" / stem
        output.mkdir(parents=True, exist_ok=True)
        path = output / "opening_auction.parquet"
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_bytes())
            with path.open("rb") as file:
                current_sha = file_digest(file, "sha256").hexdigest()
            if (manifest["daily_sha256"] != daily_sha or manifest["revision"] != REVISION
                    or manifest["matches_sha256"] != current_sha or manifest["days"][0]["tape_sha256"] != source["sha256"]):
                raise ValueError(f"Changed completed auction extract on {day}")
            if manifest.get("extractor_sha256") == extractor_sha:
                return manifest["days"][0]
        daily = pd.read_parquet(args.daily, columns=["security_id", "instrument_id", "open", "volume"],
                                filters=[("trade_date", "=", pd.Timestamp(day)), ("canonical_security_day", "=", True),
                                         ("observed_trade", "=", True), ("open", ">", 0)])
        daily = daily.loc[daily.instrument_id.str.startswith(("sh.", "sz."))].reset_index(drop=True)
        stocks, stats = matches(target, day, daily)
        if stocks.empty:
            raise ValueError(f"No verified auction records on {day}")
        stocks.to_parquet(path, index=False)
        with path.open("rb") as file:
            extract_sha = file_digest(file, "sha256").hexdigest()
        stats["tape_sha256"] = source["sha256"]
        write_json(manifest_path, {"provider": "ModelScope", "repo": REPO, "revision": REVISION,
                                   "sample_only": True, "holdout_accessed": False, "daily_sha256": daily_sha,
                                   "matches_sha256": extract_sha, "extractor_sha256": extractor_sha, "days": [stats]})
        return stats

    completed, failed = {}, {}
    with ThreadPoolExecutor(max_workers=args.file_workers) as pool:
        tasks = {pool.submit(recover, day): day for day in selected}
        for task in as_completed(tasks):
            day = tasks[task]
            try:
                completed[day] = task.result()
                print(json.dumps(completed[day], ensure_ascii=False), flush=True)
            except Exception as error:
                failed[day] = f"{type(error).__name__}: {error}"
                print(json.dumps({"trade_date": day, "error": failed[day]}, ensure_ascii=False), flush=True)
            write_json(args.output / "progress.json", {"completed": completed, "failed": failed,
                       "required_missing": len(dates), "selected": len(selected), "holdout_accessed": False,
                       "extractor_sha256": extractor_sha})
    if args.report_output is not None:
        from summarize_auction_recovery import summarize

        coverage, preflight = summarize(args.output, args.base_auction_dirs, args.calendar, args.readiness,
                                        args.entitlement_inventory, args.report_output)
        print(json.dumps({"observed_weekly_openings": coverage["observed_weekly_openings"],
                          "data_sealed": preflight["data_sealed"], "status": preflight["status"]}), flush=True)
    raise SystemExit(2 if failed or (args.report_output is not None and preflight["status"] == "blocked") else 0)


if __name__ == "__main__":
    main()
