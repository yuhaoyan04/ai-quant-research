"""Calendar and multiplicative-return identities, independent of minute endpoint extraction."""

import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file


def run():
    root = ROOT / "data/processed/a_share_platform_labels_v28"
    m = json.loads((root / "manifest.json").read_text())
    cal = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet", columns=["cal_date", "is_open"]
    )
    days = pd.DatetimeIndex(
        sorted(
            pd.to_datetime(
                cal.loc[cal.is_open.astype(str).eq("1"), "cal_date"]
            ).unique()
        )
    )
    days = days[days < "2025-01-01"]
    blocks = []
    rows = 0
    finite = {h: 0 for h in (1, 5, 10)}
    for part in m["partitions"].values():
        p = root / part["path"]
        assert sha256_file(p) == part["sha256"]
        f = pq.ParquetFile(p).read().to_pandas()
        signal = days.get_indexer(pd.to_datetime(f.trade_date))
        entry = days.get_indexer(pd.to_datetime(f.entry_date))
        assert (signal >= 0).all()
        assert ((entry == -1) | (entry - signal == 1)).all()
        for h in (1, 5, 10):
            ex = days.get_indexer(pd.to_datetime(f[f"exit{h}d_date"]))
            known = days.get_indexer(pd.to_datetime(f[f"label{h}d_known_date"]))
            valid = f[f"vwap{h}d"].notna().to_numpy()
            assert not np.isinf(f[f"vwap{h}d"]).any()
            assert (
                (entry[valid] - signal[valid] == 1)
                & (ex[valid] - entry[valid] == h)
                & (known[valid] - ex[valid] == 1)
            ).all()
            assert (f.loc[valid, f"vwap{h}d"] > -1).all()
            finite[h] += int(valid.sum())
        blocks.append(f[["security_id", "trade_date", "vwap1d", "vwap5d", "vwap10d"]])
        rows += len(f)
    data = pd.concat(blocks, ignore_index=True)
    data.trade_date = pd.to_datetime(data.trade_date)
    lookup = data.set_index(["security_id", "trade_date"])
    ix = days.get_indexer(data.trade_date)

    def future(column, shift):
        shifted = np.full(len(data), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
        ok = ix + shift < len(days)
        shifted[ok] = days.to_numpy()[ix[ok] + shift]
        keys = pd.MultiIndex.from_arrays(
            [data.security_id, shifted], names=lookup.index.names
        )
        return lookup[column].reindex(keys).to_numpy()

    y1 = data.vwap1d.to_numpy()
    y5 = data.vwap5d.to_numpy()
    y10 = data.vwap10d.to_numpy()
    composite5 = 1 + y1
    for shift in (1, 2, 3, 4):
        composite5 *= 1 + future("vwap1d", shift)
    composite10 = (1 + y5) * (1 + future("vwap5d", 5))
    proofs = {}
    for h, expected, actual in [(5, composite5, 1 + y5), (10, composite10, 1 + y10)]:
        valid = np.isfinite(expected) & np.isfinite(actual)
        assert valid.sum() > 1000000
        np.testing.assert_allclose(
            expected[valid], actual[valid], rtol=1e-12, atol=1e-12
        )
        proofs[str(h)] = {
            "identities": int(valid.sum()),
            "maximum_absolute_error": float(
                np.max(abs(expected[valid] - actual[valid]))
            ),
        }
    out = {
        "rows_calendar_checked": rows,
        "finite_labels": finite,
        "return_composition": proofs,
        "labels_manifest_sha256": sha256_file(root / "manifest.json"),
        "holdout_accessed": False,
        "definition": "Five consecutive one-day gross returns compound to five-day gross return; two consecutive five-day gross returns compound to ten-day gross return, matched by stable security ID and exchange calendar.",
    }
    (root / "audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    run()
