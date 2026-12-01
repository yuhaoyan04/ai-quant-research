"""Download and verify the initial CSI index datasets."""

import argparse
import csv
import hashlib
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from shutil import rmtree
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import xlrd

from index_paths import ENHANCEMENT as PROJECT
SNAPSHOTS = PROJECT / "data" / "snapshots"
CSI = "https://www.csindex.com.cn"
INDICES = {
    "000852": ("中证1000", 1000, "2004-12-31", "2014-10-17", "semiannual"),
    "000300": ("沪深300", 300, "2004-12-31", "2005-04-08", "semiannual"),
    "000688": ("科创50", 50, "2019-12-31", "2020-07-23", "quarterly"),
}
DOCUMENTS = {"样本列表": "constituents", "样本权重": "weights", "指数估值": "valuations"}
EXCHANGES = {"上海证券交易所": "XSHG", "深圳证券交易所": "XSHE"}
SECURITY_FIELDS = (
    "as_of", "index_code", "index_name_zh", "index_name_en", "security_code",
    "security_name_zh", "security_name_en", "exchange", "exchange_name_zh",
    "exchange_name_en",
)
VALUATION_FIELDS = (
    "as_of", "index_code", "index_full_name_zh", "index_name_zh",
    "index_full_name_en", "index_name_en", "pe_total_shares", "pe_index_shares",
    "dividend_yield_total_pct", "dividend_yield_index_pct",
)
SECURITY_HEADER = ("日期", "指数代码", "指数名称", "指数英文名称", "成份券代码",
                   "成份券名称", "成份券英文名称", "交易所", "交易所英文名称")
VALUATION_HEADER = ("日期", "指数代码", "指数中文全称", "指数中文简称", "指数英文全称",
                    "指数英文简称", "市盈率1", "市盈率2", "股息率1", "股息率2")


def utc_now():
    return datetime.now(timezone.utc)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path, urls):
    failures = []
    for url in urls:
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": f"{CSI}/"})
            with urlopen(request, timeout=12) as response:
                contents = response.read()
                source = {
                    "url": response.geturl(),
                    "retrieved_at_utc": utc_now().isoformat(),
                    "last_modified": response.headers.get("Last-Modified"),
                }
            if path.suffix == ".xls" and not contents.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
                raise ValueError("response is not an XLS workbook")
            path.write_bytes(contents)
            return source
        except (OSError, ValueError) as exc:
            failures.append(f"{url} ({exc})")
    raise RuntimeError(f"{path.name}: " + " / ".join(failures))


def date_string(value):
    return datetime.strptime(str(value), "%Y%m%d").date().isoformat()


def read_workbook(path, expected_header):
    book = xlrd.open_workbook(path)
    sheet = book.sheet_by_index(0)
    header = sheet.row_values(0)
    if len(header) != len(expected_header) or any(
        not str(value).startswith(prefix) for value, prefix in zip(header, expected_header)
    ):
        raise ValueError(f"{path}: unexpected workbook header {header}")
    return [sheet.row_values(i) for i in range(1, sheet.nrows)]


def security_rows(path, code, count, kind):
    weighted = kind == "weights"
    header = SECURITY_HEADER + ("权重",) if weighted else SECURITY_HEADER
    rows = []
    for row in read_workbook(path, header):
        as_of, index_code, name_zh, name_en, security, sec_zh, sec_en, market, market_en = row[:9]
        if index_code != code or not re.fullmatch(r"[0-9]{6}", str(security)) or not sec_zh:
            raise ValueError(f"{path}: invalid security row {row}")
        values = [date_string(as_of), code, name_zh, name_en, security, sec_zh,
                  sec_en, EXCHANGES[market], market, market_en]
        if weighted:
            weight = float(row[9])
            if not 0 < weight <= 100:
                raise ValueError(f"{path}: invalid weight for {security}")
            values.append(weight)
        rows.append(values)
    if len(rows) != count or len({(row[7], row[4]) for row in rows}) != count:
        raise ValueError(f"{path}: expected {count} unique securities")
    if len({row[0] for row in rows}) != 1:
        raise ValueError(f"{path}: found multiple snapshot dates")
    if weighted and abs(math.fsum(row[-1] for row in rows) - 100) > count * 0.0005 + 0.005:
        raise ValueError(f"{path}: weights do not sum to 100% within rounding tolerance")
    return sorted(rows, key=lambda row: (row[7], row[4]))


def valuation_rows(path, code):
    rows = []
    for as_of, index_code, full_zh, short_zh, full_en, short_en, *metrics in read_workbook(
        path, VALUATION_HEADER
    ):
        if index_code != code or not all((full_zh, short_zh, full_en, short_en)):
            raise ValueError(f"{path}: invalid index identity for {as_of}")
        values = [float(value) for value in metrics]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}: invalid valuation for {as_of}")
        rows.append([date_string(as_of), code, full_zh, short_zh, full_en, short_en, *values])
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"{path}: missing or duplicate valuation dates")
    return sorted(rows, key=lambda row: row[0])


def load_index(root, code):
    raw = root / "raw" / code
    raw.mkdir(parents=True)
    catalog = raw / "catalog.json"
    url = f"{CSI}/csindex-home/indexInfo/index-details-data?fileLang=2&indexCode={code}"
    sources = {catalog.relative_to(root).as_posix(): fetch(catalog, [url, url])}
    response = json.loads(catalog.read_bytes())
    if response.get("code") != "200" or not response.get("data"):
        raise ValueError(f"{catalog}: official index catalogue unavailable")

    for label, kind in DOCUMENTS.items():
        url = response["data"][label][0]["filePath"]
        if urlsplit(url).scheme != "https" or urlsplit(url).hostname != "oss-ch.csindex.com.cn":
            raise ValueError(f"{catalog}: unexpected source URL {url}")
        canonical = url.split("?", 1)[0]
        query_date = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d")
        urls = [url, f"{canonical}?{query_date}", canonical]
        path = raw / f"{kind}.xls"
        sources[path.relative_to(root).as_posix()] = fetch(path, urls)

    short_name, count, base_date, launch_date, rebalance = INDICES[code]
    members = security_rows(raw / "constituents.xls", code, count, "constituents")
    weights = security_rows(raw / "weights.xls", code, count, "weights")
    valuations = valuation_rows(raw / "valuations.xls", code)
    latest = valuations[-1]
    if latest[3] != short_name or members[0][2] != short_name or weights[0][2] != short_name:
        raise ValueError(f"{code}: inconsistent index name")
    if members[0][0] == weights[0][0]:
        member_keys = [(row[7], row[4]) for row in members]
        weight_keys = [(row[7], row[4]) for row in weights]
        if member_keys != weight_keys:
            raise ValueError(f"{code}: constituent and weight universes differ on the same date")
    print(f"{short_name} {code}: {count} securities on {members[0][0]}, weights on {weights[0][0]}", flush=True)
    profile = [
        code, *latest[2:6], count, base_date, 1000, launch_date, "CNY", rebalance,
        members[0][0], weights[0][0], latest[0],
    ]
    return sources, members, weights, valuations, profile


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def download_snapshot():
    started_at = utc_now()
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    root = SNAPSHOTS / started_at.strftime("%Y%m%dT%H%M%S%fZ")
    root.mkdir()
    try:
        with ThreadPoolExecutor(max_workers=len(INDICES)) as pool:
            results = list(pool.map(lambda code: load_index(root, code), INDICES))

        for position, filename, fields in (
            (1, "constituents.csv", SECURITY_FIELDS),
            (2, "weights.csv", (*SECURITY_FIELDS, "weight_pct")),
            (3, "valuations.csv", VALUATION_FIELDS),
        ):
            write_csv(root / filename, fields, (row for result in results for row in result[position]))
        write_csv(root / "indices.csv", (
            "index_code", "index_full_name_zh", "index_name_zh", "index_full_name_en",
            "index_name_en", "constituent_count", "base_date", "base_value", "launch_date",
            "currency", "rebalance_frequency", "constituents_as_of", "weights_as_of",
            "valuation_latest_as_of",
        ), (result[4] for result in results))

        sources = {path: source for result in results for path, source in result[0].items()}
        manifest = {
            "schema_version": 1,
            "started_at_utc": started_at.isoformat(),
            "files": {
                path.relative_to(root).as_posix(): {
                    "sha256": sha256(path),
                    "bytes": path.stat().st_size,
                    **sources.get(path.relative_to(root).as_posix(), {}),
                }
                for path in sorted(root.rglob("*")) if path.is_file()
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify(root)
    except BaseException:
        rmtree(root)
        raise
    return root


def verify(root):
    manifest = json.loads((root / "manifest.json").read_bytes())
    files = manifest["files"]
    actual = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    } - {"manifest.json"}
    if actual != files.keys():
        raise ValueError(f"{root}: snapshot file list differs from manifest")
    for relative_path, expected in files.items():
        path = root / relative_path
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"{path}: snapshot integrity check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Verify an existing snapshot offline.")
    args = parser.parse_args()
    if args.verify:
        verify(args.verify)
        print(f"Verified: {args.verify}")
    else:
        print(f"Saved: {download_snapshot()}")


if __name__ == "__main__":
    main()
