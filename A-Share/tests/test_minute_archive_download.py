from argparse import Namespace
from hashlib import sha256
import json
from pathlib import Path


def test_trade_archive_resumes_bounded_ranges_and_checks_the_finished_digest(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import download_minute_archive as downloader

    raw = b"PAR1test!"
    member = "20260902/逐笔成交.parquet"
    name = tmp_path / member
    name.parent.mkdir()
    part = name.with_suffix(".parquet.partial")
    part.write_bytes(raw[:3])
    dates = ["2026-09-02", "2026-09-02"]
    source = {"provider": "ModelScope", "repo": downloader.TRADE_REPO,
              "revision": downloader.TRADE_REVISION, "trade_dates": dates}
    (tmp_path / "inventory.json").write_text(json.dumps({"source": source, "files": [
        {"path": member, "bytes": len(raw), "sha256": sha256(raw).hexdigest()}]}))
    seen = []

    class Response:
        status_code = 206

        def __init__(self, first, last):
            self.headers = {"Content-Range": f"bytes {first}-{last}/{len(raw)}"}
            self.content = raw[first:last + 1]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def raise_for_status(self):
            return None

        def iter_content(self, _):
            yield self.content

    def get(_, address, *, headers, **kwargs):
        first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        seen.append((first, last))
        return Response(first, last)

    monkeypatch.setattr(downloader.requests.Session, "get", get)
    monkeypatch.setattr(downloader, "TRADE_CHUNK_BYTES", 4)
    args = Namespace(output=tmp_path, modelscope_trades=dates, repo=None, revision=None, include_paths=None,
                     workers=1, request_interval=0)
    downloader.run(args)
    assert seen == [(3, 6), (7, 8)]
    assert name.read_bytes() == raw
    assert not part.exists()


def test_wide_minute_archive_extracts_requested_days_and_rechecks_cached_ranges(tmp_path, monkeypatch):
    from threading import Lock

    import pandas as pd

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_minute_fallback_suncong as archive

    dates = pd.to_datetime(["2025-05-27", "2025-05-28"])
    times = dates + pd.Timedelta(hours=9, minutes=31)
    table = pd.DataFrame({"920489": [100, 200], "830799": [300, 400], "000001": [500, 600]}, index=times)
    file = tmp_path / "volume.parquet"
    table.to_parquet(file, index=True)
    data = file.read_bytes()
    item = {"path": file.name, "bytes": len(data), "sha256": sha256(data).hexdigest()}
    request = pd.DataFrame({"instrument_id": ["bj.920489", "bj.920799"], "trade_date": dates,
                            "archive_code": ["920489", "830799"]})
    ranges = []

    class Response:
        status_code = 206

        def __init__(self, start, end):
            self.headers = {"Content-Range": f"bytes {start}-{end}/{len(data)}"}
            self.content = data[start:end + 1]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def raise_for_status(self):
            return None

    def get(_, address, *, headers, **kwargs):
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        ranges.append((start, end))
        return Response(start, end)

    monkeypatch.setattr(archive.requests.Session, "get", get)
    monkeypatch.setattr(archive.time, "sleep", lambda _: None)
    result = archive.read_field("volume", request, tmp_path, item, Lock())
    assert list(result["volume"]) == [100, 400]
    assert list(result["instrument_id"]) == list(request["instrument_id"])
    assert len(ranges) == 5
    last_eight_bytes = tmp_path / "ranges/volume" / f"{len(data) - 8}-8.bin"
    last_eight_bytes.write_bytes(b"12345678")
    again = archive.read_field("volume", request, tmp_path, item, Lock())
    pd.testing.assert_frame_equal(again, result)
    assert ranges[-1] == (len(data) - 8, len(data) - 1)
    assert len(ranges) == 6
