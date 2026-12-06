"""Download only requested research dates from a pinned public Level-2 archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen


REPO = "venvoo/china-a-share-l2-level2-limit-order-book-tick-data"
REVISION = "74052b8ecfa3266e71754b506321ac062a6a059a"


def download(day, output, revision):
    relative = f"{day:%Y%m%d}/逐笔成交.parquet"
    source_url = f"https://www.modelscope.cn/datasets/{REPO}/resolve/{revision}/{quote(relative)}"
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    digest, size = sha256(), 0
    request = Request(source_url, headers={"Accept-Encoding": "identity"})
    with urlopen(request, timeout=45) as response, temporary.open("xb") as target:
        expected = response.headers.get("Content-Length")
        for piece in iter(lambda: response.read(8 * 1024 * 1024), b""):
            target.write(piece)
            digest.update(piece)
            size += len(piece)
    if expected and size != int(expected):
        raise ValueError(f"Unexpected download length on {day}")
    with temporary.open("rb") as target:
        if target.read(4) != b"PAR1":
            raise ValueError(f"Expected Parquet on {day}")
        target.seek(-4, 2)
        if target.read(4) != b"PAR1":
            raise ValueError(f"Truncated Parquet on {day}")
    temporary.replace(path)
    return {"path": relative, "bytes": size, "sha256": digest.hexdigest(), "source_url": source_url}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", required=True, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    days = sorted(date.fromisoformat(value) for value in args.dates)
    if (args.output.exists() or not re.fullmatch(r"[0-9a-f]{40}", args.revision)
            or len(days) != len(set(days)) or any(not 2020 <= day.year <= 2024 for day in days)):
        parser.error("Use unique 2020–2024 dates, a pinned revision and a new output directory")
    with ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(lambda day: download(day, args.output, args.revision), days))
    source = {"provider": "ModelScope", "repo": REPO, "revision": args.revision}
    (args.output / "inventory.json").write_text(json.dumps({"source": source, "files": files},
                                                           ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
