"""Download published minute bars at a fixed Hub revision with bounded requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from threading import Event, Lock, local
from urllib.parse import quote, urlparse

import requests
import pyarrow.parquet as pq

from quant_research.forward_data import exclusive_lock
from quant_research.ingest import ROOT


HUB = "https://huggingface.co"
REPO = "neigezhu/china-a-share-1min-ohlcv"
REVISION = "ba589a11534825044fe5a6b84838f50ba8d8d188"
DEFAULT_ROOT = ROOT / "data/a_share_full/minute_open_archive_v1"
MODELSCOPE = "https://www.modelscope.cn"
TRADE_REPO = "venvoo/china-a-share-l2-level2-limit-order-book-tick-data"
TRADE_REVISION = "74052b8ecfa3266e71754b506321ac062a6a059a"
TRADE_CHUNK_BYTES = 64 * 2**20


def publish(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def inventory(repo: str, revision: str, prefixes: list[str], suffix: str) -> list[dict]:
    files = {}
    with requests.Session() as session:
        for prefix in prefixes:
            url = f"{HUB}/api/datasets/{repo}/tree/{revision}/{quote(prefix, safe='')}?recursive=true&limit=1000"
            while url:
                with session.get(url, timeout=(15, 60)) as response:
                    response.raise_for_status()
                    for item in response.json():
                        path = item["path"]
                        if item["type"] == "file" and path.endswith(suffix):
                            if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
                                raise ValueError(f"Invalid remote path: {path}")
                            files[path] = {"path": path, "bytes": item["size"], "sha256": item.get("lfs", {}).get("oid"),
                                           "git_oid": item["oid"]}
                    url = response.links.get("next", {}).get("url")
                    if url and urlparse(url).netloc != "huggingface.co":
                        raise ValueError("Unexpected inventory pagination host")
                if url:
                    time.sleep(0.5)
    if not files:
        raise ValueError("Archive contains no matching data files")
    # Interleave exchanges and years so an interrupted download has broad coverage.
    return sorted(files.values(), key=lambda item: hashlib.sha256(item["path"].encode()).digest())


def trade_inventory(repo: str, revision: str, start: str, end: str,
                    selected: set[str] | None = None) -> list[dict]:
    calendar = ROOT / "data/a_share_full/calendar.parquet"
    dates = pq.read_table(calendar, columns=["cal_date"], filters=[("is_open", "=", "1"),
                          ("cal_date", ">=", start), ("cal_date", "<=", end)])["cal_date"].to_pylist()
    if selected:
        dates = [day for day in dates if f"{day.replace('-', '')}/逐笔成交.parquet" in selected]
    files = []
    api = f"{MODELSCOPE}/api/v1/datasets/{repo}/repo/tree"
    with requests.Session() as session:
        for day in dates:
            with session.get(api, params={"Revision": revision, "Root": day.replace("-", ""),
                                          "PageSize": 10, "PageNumber": 1}, timeout=(12, 20)) as response:
                response.raise_for_status()
                records = response.json()["Data"]["Files"]
            trades = [r for r in records if r["Name"] == "逐笔成交.parquet"]
            if len(trades) != 1 or not trades[0]["Sha256"]:
                raise ValueError(f"Expected one checksummed trade file for {day}")
            file = trades[0]
            files.append({"path": file["Path"], "bytes": file["Size"], "sha256": file["Sha256"]})
            time.sleep(0.25)
    return list(reversed(files))


def run(args: argparse.Namespace) -> None:
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(root / ".download.lock"):
        manifest = root / "inventory.json"
        trades = args.modelscope_trades
        if trades:
            source = {"provider": "ModelScope", "repo": args.repo or TRADE_REPO,
                      "revision": args.revision or TRADE_REVISION, "trade_dates": trades}
            host = MODELSCOPE
        else:
            source = {"repo": args.repo or REPO, "revision": args.revision or REVISION,
                      "prefixes": args.prefix or ["data/stock_1m"], "suffix": args.suffix}
            host = HUB
        selected = set()
        if args.include_paths:
            selected = set(args.include_paths.read_text(encoding="utf-8").splitlines()) - {""}
            source["selection_sha256"] = hashlib.sha256("\n".join(sorted(selected)).encode()).hexdigest()
        if manifest.exists():
            prior = json.loads(manifest.read_text(encoding="utf-8"))
            if prior["source"] != source:
                raise ValueError("Local archive is tied to a different source revision or selection")
            files = prior["files"]
        else:
            files = (trade_inventory(source["repo"], source["revision"], *trades, selected=selected) if trades
                     else inventory(source["repo"], source["revision"], source["prefixes"], args.suffix))
            if selected:
                files = [item for item in files if item["path"] in selected]
                if {item["path"] for item in files} != selected:
                    raise ValueError("Some selected archive paths are missing from the inventory")
            publish(manifest, {"source": source, "files": files})

        total_bytes = sum(item["bytes"] for item in files)
        complete = [item for item in files if (root / item["path"]).is_file()]
        if any((root / item["path"]).stat().st_size != item["bytes"] for item in complete):
            raise ValueError("A completed local file has a different length than the inventory")
        present = {item["path"] for item in complete}
        done, received = len(complete), sum(item["bytes"] for item in complete)
        failed: dict[str, str] = {}
        stop, gate = Event(), Lock()
        client = local()
        next_start = 0.0
        root_status = root / "progress.json"

        def progress(status: str) -> None:
            publish(root_status, {"source": source, "state": status, "updated_utc": datetime.now(timezone.utc).isoformat(),
                                  "workers": args.workers, "request_interval_seconds": args.request_interval,
                                  "expected_files": len(files), "expected_bytes": total_bytes, "verified_files": done,
                                  "verified_bytes": received, "errors": failed})
            print(f"{status}: {done:,}/{len(files):,} files, {received / 1e9:.3f}/{total_bytes / 1e9:.3f} GB", flush=True)

        def fetch(item: dict) -> tuple[dict, str | None]:
            nonlocal next_start
            path = root / item["path"]
            url = f"{host}/datasets/{source['repo']}/resolve/{source['revision']}/{quote(item['path'])}"
            part = path.with_suffix(path.suffix + ".partial")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not hasattr(client, "session"):
                client.session = requests.Session()
            problem = "transfer failed"
            attempt = 0
            while attempt < 3:
                offset = part.stat().st_size if trades and part.is_file() else 0
                if offset >= item["bytes"] and trades:
                    if offset == item["bytes"]:
                        with part.open("rb") as file:
                            if hashlib.file_digest(file, "sha256").hexdigest() == item["sha256"]:
                                part.replace(path)
                                return item, None
                    part.unlink()
                    offset = 0
                with gate:
                    delay = max(0.0, next_start - time.monotonic())
                    if stop.wait(delay):
                        return item, "paused"
                    next_start = time.monotonic() + args.request_interval
                try:
                    end = min(item["bytes"] - 1, offset + TRADE_CHUNK_BYTES - 1)
                    headers = {"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"} if trades else {}
                    address = url
                    params = None
                    if trades and attempt == 1:
                        address = f"{host}/api/v1/datasets/{source['repo']}/repo"
                        params = {"Revision": source["revision"], "FilePath": item["path"]}
                    with client.session.get(address, params=params, headers=headers, stream=True, timeout=(8, 35)) as response:
                        if response.status_code in (401, 403):
                            stop.set()
                            return item, f"HTTP {response.status_code}; access denied"
                        if response.status_code == 429:
                            problem = "HTTP 429; rate limited"
                            retry = response.headers.get("Retry-After", "")
                            with gate:
                                next_start = max(next_start, time.monotonic() + (int(retry) if retry.isdigit() else 90))
                            if attempt == 2:
                                stop.set()
                            attempt += 1
                            continue
                        if response.status_code in (404, 410):
                            return item, f"HTTP {response.status_code}"
                        response.raise_for_status()
                        if trades:
                            if (response.status_code != 206 or response.headers.get("Content-Range")
                                    != f"bytes {offset}-{end}/{item['bytes']}"):
                                raise OSError("unexpected range response")
                            written = offset
                            with part.open("ab" if offset else "wb") as output:
                                for block in response.iter_content(2**20):
                                    if written + len(block) > end + 1:
                                        raise OSError("range response exceeds its declared length")
                                    output.write(block)
                                    written += len(block)
                            if written != end + 1:
                                raise OSError("incomplete range response")
                            attempt = 0
                            continue
                        digest = (hashlib.sha256() if item["sha256"] else
                                  hashlib.sha1(f"blob {item['bytes']}\0".encode(), usedforsecurity=False))
                        with part.open("wb") as output:
                            for block in response.iter_content(2**20):
                                output.write(block)
                                digest.update(block)
                        if (part.stat().st_size == item["bytes"]
                                and digest.hexdigest() == (item["sha256"] or item["git_oid"])):
                            part.replace(path)
                            return item, None
                        problem = "length or digest mismatch"
                        if part.stat().st_size >= item["bytes"]:
                            part.unlink()
                except requests.RequestException as error:
                    problem = (f"HTTP {error.response.status_code}" if error.response is not None
                               else type(error).__name__)
                except OSError as error:
                    problem = f"{type(error).__name__}: {error}"
                finally:
                    if not trades:
                        part.unlink(missing_ok=True)
                if stop.wait(3 * (attempt + 1)):
                    return item, "paused"
                attempt += 1
            return item, problem

        progress("running")
        consecutive_failures = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            remaining = (item for item in files if item["path"] not in present)
            if trades:
                jobs = [pool.submit(fetch, item) for item in remaining]
                results = (job.result() for job in as_completed(jobs))
            else:
                results = pool.map(fetch, remaining)
            for n, (item, error) in enumerate(results, 1):
                if error is None:
                    done += 1
                    received += item["bytes"]
                    consecutive_failures = 0
                elif error != "paused":
                    failed[item["path"]] = error
                    consecutive_failures += 1
                    if consecutive_failures == 6:
                        stop.set()
                if (trades and error != "paused") or n % 50 == 0 or (error and error != "paused"):
                    progress("paused" if stop.is_set() else "running")
        progress("complete" if done == len(files) else "paused" if stop.is_set() else "incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="archive repository, with a default for each provider")
    parser.add_argument("--revision", help="fixed repository revision")
    parser.add_argument("--prefix", action="append")
    parser.add_argument("--include-paths", type=Path, help="optional newline-separated exact paths within the inventory")
    parser.add_argument("--suffix", default=".parquet")
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--request-interval", type=float, default=0.85)
    parser.add_argument("--modelscope-trades", nargs=2, metavar=("START", "END"),
                        help="download only the trade files for this inclusive range")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or not 0.15 <= args.request_interval < 3600:
        parser.error("Expected 1–12 workers and a finite positive request interval")
    run(args)
