"""Rebuild 1/5/10-session targets from archived traded-window endpoints and repair overlay."""

from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import assert_research_dates

OUTPUT = ROOT / "data/processed/a_share_platform_labels_v28"


def run():
    if (OUTPUT / "manifest.json").exists():
        return
    source = ROOT / "data/processed/a_share_execution_window_labels_v8"
    parent = json.loads((source / "manifest.json").read_text())
    assert (
        not parent["holdout_accessed"]
        and parent["research_end_exclusive"] == "2025-01-01"
    )

    def verify(c):
        p = source / c["path"]
        if sha256_file(p) != c["sha256"]:
            raise ValueError(p)
        return str(p)

    with ThreadPoolExecutor(max_workers=16) as pool:
        paths = list(pool.map(verify, parent["chunks"]))
    pa.set_cpu_count(8)
    points = ds.dataset(paths, format="parquet").to_table().to_pandas()
    repaired = ROOT / "data/processed/a_share_repaired_research_v24"
    patch = repaired / "five_minute/replacements.parquet"
    raw = pq.read_table(
        patch,
        filters=[
            ("trade_date", ">=", pd.Timestamp("2010-01-01")),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
        ],
    ).to_pandas()
    raw = raw.loc[raw.timestamp.dt.hour.eq(14) & raw.timestamp.dt.minute.eq(55)].copy()
    valid = (
        raw.quote_valid.eq(True)
        & raw.trades_valid.eq(True)
        & raw.amount.gt(0)
        & raw.shares.gt(0)
        & raw.qfq_multiplier.gt(0)
    )
    raw["execution_qfq_vwap"] = (raw.amount / raw.shares * raw.qfq_multiplier).where(
        valid
    )
    points = pd.concat(
        [points.loc[~points.security_id.eq("sz.000018")], raw[points.columns]],
        ignore_index=True,
    )
    points.trade_date = pd.to_datetime(points.trade_date)
    assert_research_dates(points.trade_date)
    assert not points.duplicated(["security_id", "trade_date"]).any()
    lookup = points.set_index(["security_id", "trade_date"])
    calpath = ROOT / "data/a_share_full/calendar.parquet"
    cal = pd.read_parquet(calpath, columns=["cal_date", "is_open"])
    dates = pd.to_datetime(cal.loc[cal.is_open.astype(str).eq("1"), "cal_date"])
    days = pd.DatetimeIndex(sorted(dates[dates.lt("2025-01-01")].unique()))

    def shift(index, n):
        ix = index + n
        result = np.full(len(ix), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        good = ix < len(days)
        result[good] = days.to_numpy()[ix[good]]
        return result

    parts = {}
    verified = 0
    for year in range(2010, 2025):
        dpath = repaired / f"daily/year={year}/data.parquet"
        f = (
            pq.ParquetFile(dpath)
            .read(columns=["security_id", "trade_date"])
            .to_pandas()
        )
        f.trade_date = pd.to_datetime(f.trade_date)
        ix = days.get_indexer(f.trade_date)
        assert (ix >= 0).all()
        f["entry_date"] = shift(ix, 1)
        a = lookup.reindex(
            pd.MultiIndex.from_arrays(
                [f.security_id, f.entry_date], names=lookup.index.names
            )
        )
        for h in (1, 5, 10):
            f[f"exit{h}d_date"] = shift(ix, h + 1)
            f[f"label{h}d_known_date"] = shift(ix, h + 2)
            b = lookup.reindex(
                pd.MultiIndex.from_arrays(
                    [f.security_id, f[f"exit{h}d_date"]], names=lookup.index.names
                )
            )
            p = a.execution_qfq_vwap.to_numpy()
            q = b.execution_qfq_vwap.to_numpy()
            ok = (
                np.isfinite(p)
                & np.isfinite(q)
                & (p > 0)
                & (q > 0)
                & (
                    a.qfq_segment_start_session.to_numpy()
                    == b.qfq_segment_start_session.to_numpy()
                )
                & f[f"label{h}d_known_date"].notna().to_numpy()
            )
            f[f"vwap{h}d"] = np.divide(q, p, out=np.full(len(p), np.nan), where=ok) - 1
        old = (
            pq.ParquetFile(
                ROOT
                / "data/processed/a_share_execution_window_labels_repaired_v24"
                / f"labels/year={year}/data.parquet"
            )
            .read(columns=["security_id", "trade_date", "vwap5d", "label5d_known_date"])
            .to_pandas()
        )
        old.trade_date = pd.to_datetime(old.trade_date)
        cmp = f.merge(
            old,
            on=["security_id", "trade_date"],
            suffixes=("", "_old"),
            validate="one_to_one",
        )
        expected = cmp.vwap5d_old.where(
            pd.to_datetime(cmp.label5d_known_date_old).lt("2025-01-01")
        ).to_numpy()
        np.testing.assert_allclose(
            cmp.vwap5d, expected, rtol=0, atol=1e-12, equal_nan=True
        )
        verified += len(cmp)
        p = OUTPUT / f"labels/year={year}/data.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        f.to_parquet(p, index=False)
        parts[str(year)] = {
            "path": str(p.relative_to(OUTPUT)),
            "sha256": sha256_file(p),
            "rows": len(f),
            "valid": {str(h): int(f[f"vwap{h}d"].notna().sum()) for h in (1, 5, 10)},
        }
        print("Labels reconstructed", year, flush=True)
    out = {
        "protocol": "platform_labels_v28",
        "holdout_accessed": False,
        "research_end_exclusive": "2025-01-01",
        "window": ["14:50", "14:55"],
        "definition": "signal t close; entry t+1; exit t+1+h; conservative known t+2+h; same security and QFQ segment; strictly positive traded endpoints",
        "partitions": parts,
        "parent_endpoints_sha256": sha256_file(source / "manifest.json"),
        "repair_minute_sha256": sha256_file(patch),
        "calendar_sha256": sha256_file(calpath),
        "verified_5d_rows": verified,
        "limitation": "Cached traded-window endpoints inherit source OHLC/amount quality flags, not independent tick/order-book verification.",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
