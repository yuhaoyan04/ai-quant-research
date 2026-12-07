from hashlib import sha256
from io import BytesIO

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from index_build import archive_download as archive


def test_resume_checks_source_blocks_and_final_bytes(tmp_path, monkeypatch):
    out = BytesIO()
    pq.write_table(pa.table({"value": range(20)}), out)
    payload = out.getvalue()
    expected = sha256(payload).hexdigest()
    identity = {"source_url": "https://example.test/pinned/file", "bytes": len(payload), "sha256": expected}
    monkeypatch.setattr(archive, "remote_identity", lambda _: identity)
    requests = []
    fail = True

    def fetch(url, start, stop, size, digest):
        requests.append(start)
        assert size == len(payload) and digest == expected
        if fail and start == 128:
            raise OSError("temporary network failure")
        return payload[start:stop]

    monkeypatch.setattr(archive, "checked_range", fetch)
    target = tmp_path / "source.parquet"
    with pytest.raises(OSError):
        archive.download_parquet(identity["source_url"], target, workers=1, block_bytes=128)
    assert not target.exists()
    chunks = target.with_suffix(".chunks")
    assert (chunks / "0").exists()
    # A damaged local block is fetched again, rather than trusted on resume.
    (chunks / "0").write_bytes(b"x" * 128)
    fail = False
    requests.clear()
    archive.download_parquet(identity["source_url"], target, workers=1, block_bytes=128)
    assert 0 in requests and 128 in requests
    assert target.read_bytes() == payload
    assert not chunks.exists()
    target.write_bytes(payload[:-1] + b"x")
    with pytest.raises(ValueError, match="Existing download"):
        archive.download_parquet(identity["source_url"], target)


@pytest.mark.parametrize("extent,source_hash,payload", [
    ("bytes 0-2/6", "a" * 64, b"abc"),
    ("bytes 1-3/6", "b" * 64, b"abc"),
    ("bytes 1-3/6", "a" * 64, b"ab"),
])
def test_wrong_ranges_source_changes_and_truncation_are_rejected(monkeypatch, extent, source_hash, payload):
    class Response(BytesIO):
        status = 206
        headers = {"Content-Range": extent, "X-Linked-ETag": source_hash}

    monkeypatch.setattr(archive, "urlopen", lambda *a, **kw: Response(payload))
    with pytest.raises(ValueError):
        archive.checked_range("https://example.test/pinned/file", 1, 4, 6, "a" * 64)
