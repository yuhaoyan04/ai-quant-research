"""Recalculate research close5d directly from raw tail bars and daily adjustment scales."""

import json
import sys

import numpy as np
import pandas as pd

from quant_research.data_audit_v75 import target_transforms
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256

KEYS = ["security_id", "trade_date"]


def read_panel(base, year):
    fields = KEYS + ["observed_trade", "qfq_multiplier", "qfq_segment_start_session",
                     "entry_date", "exit5d_date", "label5d_known_date", "close5d"]
    return pd.read_parquet(base / f"daily/year={year}/data.parquet", columns=fields)


def equal_numbers(actual, expected, context, atol=1e-12):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    matches = np.isclose(actual, expected, atol=atol, rtol=0, equal_nan=True)
    require(matches.all(), f"{context}: {np.count_nonzero(~matches)} mismatches, first indices {np.flatnonzero(~matches)[:5]}")
    return float(np.max(np.abs(actual[np.isfinite(expected)] - expected[np.isfinite(expected)]), initial=0))


def audit():
    base = ROOT / "data/processed/a_share_audited_research_v60"
    matrix = ROOT / "data/processed/a_share_end_to_end_v60/inputs"
    cutoff = pd.Timestamp("2025-01-01")
    calendar_path = ROOT / "data/a_share_full/calendar.parquet"
    release_path = ROOT / "data/processed/a_share_final_replay_v78/delivery_release.json"
    manifest = json.loads(release_path.read_text())["files"]
    inputs = [calendar_path, matrix / "keys.parquet", matrix / "close5d.npy", base / "raw_windows.parquet"]
    inputs += [base / f"daily/year={year}/data.parquet" for year in range(2010, 2025)]
    checked = {str(path.relative_to(ROOT)): sha256(path) for path in inputs}
    require(all(manifest.get(name) == digest for name, digest in checked.items()), "Label audit input differs from sealed release")
    calendar = pd.read_parquet(calendar_path,
                               filters=[("cal_date", "<", str(cutoff.date())), ("is_open", "=", "1")])
    days = pd.Series(pd.to_datetime(calendar.cal_date.sort_values(), format="%Y-%m-%d").to_numpy())
    require(days.is_unique, "Duplicate market sessions")
    offsets = pd.DataFrame({name: days.shift(-lag).to_numpy() for name, lag in
                            [("entry_date", 1), ("exit5d_date", 6), ("label5d_known_date", 7)]},
                           index=pd.DatetimeIndex(days))
    model = pd.read_parquet(matrix / "keys.parquet", columns=KEYS + ["close5d", "known5"])
    require(model.trade_date.lt(cutoff).all() and not model.duplicated(KEYS).any(), "Invalid model keys")
    targets = np.load(matrix / "close5d.npy", mmap_mode="r", allow_pickle=False)
    require(targets.shape == (len(model), 4), "Invalid target matrix shape")
    columns = KEYS + ["timestamp", "close", "shares", "amount", "quote_valid", "trades_valid"]
    report = []
    current = read_panel(base, 2010)
    for year in range(2010, 2025):
        following = read_panel(base, year + 1) if year < 2024 else current.iloc[:0]
        stop = min(f"{year + 1}-02-01", str(cutoff.date()))
        window = pd.read_parquet(base / "raw_windows.parquet", columns=columns,
                                 filters=[("trade_date", ">=", pd.Timestamp(year, 1, 1)),
                                          ("trade_date", "<", pd.Timestamp(stop))])
        quotes = window[["close", "shares", "amount"]].to_numpy(float)
        eligible = (window.quote_valid & window.trades_valid &
                    (window.timestamp - window.trade_date).eq(pd.Timedelta(hours=14, minutes=55)) &
                    np.isfinite(quotes).all(axis=1) & (quotes > 0).all(axis=1))
        require(not (window.quote_valid & window.trades_valid & window.shares.gt(0) & window.amount.gt(0) & ~eligible).any(),
                f"{year}: accepted minute bar fails clock/price/quantity check")
        prices = window.loc[eligible, KEYS + ["close"]].rename(columns={"close": "raw_tail"})
        daily = pd.concat([current, following.loc[following.trade_date.lt(stop)]], ignore_index=True)
        ep = daily[KEYS + ["observed_trade", "qfq_multiplier", "qfq_segment_start_session"]].merge(
            prices, on=KEYS, how="left", validate="one_to_one")
        ep["price"] = (ep.raw_tail * ep.qfq_multiplier).where(ep.observed_trade)
        ep = ep.set_index(KEYS)[["price", "qfq_segment_start_session"]]
        ticks = offsets.reindex(current.trade_date)
        require(current.trade_date.isin(days).all(), f"{year}: signal date outside calendar")
        for name in offsets:
            require(np.array_equal(current[name].to_numpy("datetime64[ns]"), ticks[name].to_numpy("datetime64[ns]"), equal_nan=True),
                    f"{year}: incorrect {name}")
        entry, exit = [ep.reindex(pd.MultiIndex.from_arrays([current.security_id, ticks[name]], names=KEYS))
                       .reset_index(drop=True) for name in ("entry_date", "exit5d_date")]
        same = entry.qfq_segment_start_session.notna() & entry.qfq_segment_start_session.eq(exit.qfq_segment_start_session)
        usable = (current.observed_trade.to_numpy() & same.to_numpy() &
                  ticks.label5d_known_date.notna().to_numpy() & np.isfinite(entry.price) &
                  np.isfinite(exit.price) & entry.price.gt(0) & exit.price.gt(0))
        y = (exit.price / entry.price - 1).where(usable).to_numpy()
        err = equal_numbers(current.close5d, y, f"{year}: daily close5d")
        idx = np.flatnonzero(model.trade_date.dt.year.to_numpy() == year)
        km = model.iloc[idx]
        location = pd.MultiIndex.from_frame(current[KEYS]).get_indexer(pd.MultiIndex.from_frame(km[KEYS]))
        require((location >= 0).all(), f"{year}: unmapped model key")
        require(km.known5.reset_index(drop=True).equals(current.label5d_known_date.iloc[location].reset_index(drop=True)),
                f"{year}: incorrect training availability")
        equal_numbers(km.close5d, y[location], f"{year}: training keys")
        date_codes = km.trade_date.to_numpy()
        require(km.trade_date.is_monotonic_increasing, "Model dates not sorted")
        cuts = np.r_[0, np.flatnonzero(date_codes[1:] != date_codes[:-1]) + 1, len(km)]
        matrix_error = max(equal_numbers(targets[idx[a:b]], target_transforms(y[location[a:b]]),
                                          f"{year}: matrix close5d") for a, b in zip(cuts[:-1], cuts[1:], strict=True))
        report.append(dict(year=year, rows=len(current), finite=int(np.isfinite(y).sum()),
                           missing=int(np.isnan(y).sum()), model_rows=len(idx), max_daily_error=err,
                           max_matrix_error=matrix_error))
        print(f"{year}: {len(current):,} daily labels checked", file=sys.stderr, flush=True)
        current = following
    return dict(status="PASS", cutoff_exclusive=str(cutoff.date()), years=report,
                release_sha256=sha256(release_path), code_sha256=sha256(__file__), verified_inputs=checked,
                rows=sum(r["rows"] for r in report), model_rows=sum(r["model_rows"] for r in report),
                finite=sum(r["finite"] for r in report), missing=sum(r["missing"] for r in report),
                label_rows_requiring_repair=0)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
