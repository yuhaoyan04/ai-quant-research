"""Resume immutable Parquet downloads with checked HTTP byte ranges."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shutil
import time
from urllib.request import Request, urlopen


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def remote_identity(url):
    request = Request(url, headers={"Range": "bytes=0-7", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=45) as response:
        extent = re.fullmatch(r"bytes 0-7/(\d+)", response.headers.get("Content-Range", ""))
        expected = response.headers.get("X-Linked-ETag", "").strip('"')
        prefix = response.read(9)
        if (response.status != 206 or not extent or not re.fullmatch(r"[0-9a-f]{64}", expected)
                or len(prefix) != 8 or prefix[:4] != b"PAR1"):
            raise ValueError("Expected a ranged Parquet response with a source SHA-256")
        return {"source_url": url, "bytes": int(extent[1]), "sha256": expected}


def checked_range(url, start, stop, size, expected_sha256):
    headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
    with urlopen(Request(url, headers=headers), timeout=45) as response:
        if (response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{size}"
                or response.headers.get("X-Linked-ETag", "").strip('"') != expected_sha256):
            raise ValueError("Source identity or HTTP range changed during download")
        payload = response.read(stop - start + 1)
    if len(payload) != stop - start:
        raise ValueError("Truncated or oversized HTTP range")
    return payload


def download_parquet(url, target: Path, *, workers=4, block_bytes=16 * 1024 * 1024):
    """Keep completed, hashed blocks on failure; never approve an unchecked file."""
    if not 1 <= workers <= 16 or block_bytes < 1:
        raise ValueError("Use 1–16 workers and a positive block size")
    target.parent.mkdir(parents=True, exist_ok=True)
    record = target.with_suffix(".source.json")
    chunks = target.with_suffix(".chunks")
    if target.exists() and record.exists():
        identity = json.loads(record.read_bytes())
        if (identity.get("source_url") != url or not re.fullmatch(r"[0-9a-f]{64}", str(identity.get("sha256")))
                or target.stat().st_size != identity.get("bytes") or digest(target) != identity["sha256"]):
            raise ValueError("Existing download does not match its immutable source")
        return identity
    for attempt in range(3):
        try:
            identity = remote_identity(url)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    if target.exists():
        if digest(target) != identity["sha256"]:
            raise ValueError("Existing download does not match its immutable source")
        write_json(record, identity)
        return identity
    chunks.mkdir(exist_ok=True)
    checkpoint = chunks / "source.json"
    claim = {**identity, "block_bytes": block_bytes}
    if checkpoint.exists() and json.loads(checkpoint.read_bytes()) != claim:
        raise ValueError("Resume metadata differs from the requested source")
    write_json(checkpoint, claim)
    size, expected = identity["bytes"], identity["sha256"]

    def fetch(start):
        stop = min(size, start + block_bytes)
        path = chunks / str(start)
        checksum = path.with_suffix(".sha256")
        if path.exists() and checksum.exists() and path.stat().st_size == stop - start:
            if digest(path) == checksum.read_text().strip():
                return path
        error = None
        for _ in range(3):
            try:
                payload = checked_range(url, start, stop, size, expected)
                temporary = path.with_suffix(".part")
                temporary.write_bytes(payload)
                temporary.replace(path)
                checksum.write_text(sha256(payload).hexdigest() + "\n")
                return path
            except (OSError, ValueError) as exc:
                error = exc
        raise error

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(fetch, range(0, size, block_bytes)))
    assembled = target.with_suffix(".assembling")
    with assembled.open("wb") as output:
        for part in parts:
            with part.open("rb") as file:
                shutil.copyfileobj(file, output)
    if assembled.stat().st_size != size or digest(assembled) != expected:
        raise ValueError("Assembled Parquet differs from the pinned source SHA-256")
    import pyarrow.parquet as pq

    pq.read_metadata(assembled)
    assembled.replace(target)
    write_json(record, identity)
    # Final original bytes are retained. Completed download blocks are expendable.
    shutil.rmtree(chunks)
    return identity
