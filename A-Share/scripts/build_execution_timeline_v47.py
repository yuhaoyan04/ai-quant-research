"""Audit/rebuild scheduled open/near-close/VWAP labels on research-only inputs.

The candidate is explicitly blocked from production while v46 source-quality
findings remain unresolved. Legacy artifacts are never overwritten.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.execution_timeline import scheduled_returns
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_execution_timeline_v47"
SOURCE = ROOT / "data/processed/a_share_repaired_research_v24"
MINUTE = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
POINTS = ROOT / "data/processed/a_share_execution_window_labels_v8"


def run():
    P.mkdir(parents=True, exist_ok=True)
    pm = json.loads((POINTS / "manifest.json").read_text())
    assert not pm["holdout_accessed"] and pm["research_end_exclusive"] == "2025-01-01"
    files = []

    def verify(item):
        path = POINTS / item["path"]
        assert digest(path) == item["sha256"]
        return str(path)

    with ThreadPoolExecutor(max_workers=16) as pool:
        files = list(pool.map(verify, pm["chunks"]))
    points = (
        ds.dataset(files, format="parquet")
        .to_table(filter=ds.field("trade_date") < pd.Timestamp("2025-01-01"))
        .to_pandas()
    )
    # The accepted five-minute endpoint is used ONLY for its already adjusted
    # 14:55 close. Its old last-ten-minute VWAP is deliberately not used.
    near = pd.read_parquet(
        MINUTE / "security_days.parquet",
        columns=["instrument_id", "trade_date", "preclose1455"],
        filters=[
            ("trade_date", ">=", pd.Timestamp("2010-01-01")),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
        ],
    )
    patch = pd.read_parquet(
        SOURCE / "five_minute/replacements.parquet",
        filters=[
            ("trade_date", ">=", pd.Timestamp("2010-01-01")),
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
        ],
    )
    patch = patch.loc[patch.timestamp.dt.strftime("%H:%M").eq("14:55")].copy()
    positive = (
        patch.quote_valid & patch.trades_valid & patch.shares.gt(0) & patch.amount.gt(0)
    )
    patch["execution_qfq_vwap"] = (
        patch.amount / patch.shares * patch.qfq_multiplier
    ).where(positive)
    points = pd.concat(
        [points.loc[~points.security_id.eq("sz.000018")], patch[points.columns]],
        ignore_index=True,
    )
    near = pd.concat(
        [
            near.loc[~near.instrument_id.eq("sz.000018")],
            patch[["instrument_id", "trade_date", "qfq_close"]].rename(
                columns={"qfq_close": "preclose1455"}
            ),
        ],
        ignore_index=True,
    )
    for f in [points, near]:
        f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
    assert not points.duplicated(["security_id", "trade_date"]).any()
    # Presence of a valid 14:55 transaction VWAP certifies positive window
    # activity for the near-close endpoint, not merely a carried quote.
    points = points.merge(
        near, on=["instrument_id", "trade_date"], how="left", validate="one_to_one"
    )
    points.loc[points.execution_qfq_vwap.isna(), "preclose1455"] = np.nan
    frames = []
    inputs = {}
    cols = [
        "security_id",
        "instrument_id",
        "trade_date",
        "open",
        "close",
        "observed_trade",
        "canonical_security_day",
        "qfq_segment_start_session",
        "qfq_log_scale",
    ]
    for year in range(2010, 2025):
        path = SOURCE / f"daily/year={year}/data.parquet"
        f = pd.read_parquet(path, columns=cols)
        f = f.loc[f.canonical_security_day].copy()
        f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
        multpath = (
            ROOT
            / f"data/processed/minute_qfq_code_changes_v1/daily/year={year}/data.parquet"
        )
        mult = pd.read_parquet(
            multpath, columns=["security_id", "trade_date", "qfq_multiplier"]
        )
        mult.trade_date = pd.to_datetime(mult.trade_date).astype("datetime64[ns]")
        if year <= 2019:
            mult = pd.concat(
                [
                    mult.loc[~mult.security_id.eq("sz.000018")],
                    patch.loc[
                        patch.trade_date.dt.year.eq(year),
                        ["security_id", "trade_date", "qfq_multiplier"],
                    ],
                ],
                ignore_index=True,
            )
        f = f.merge(
            mult, on=["security_id", "trade_date"], how="left", validate="one_to_one"
        )
        f = f.merge(
            points[["security_id", "trade_date", "preclose1455", "execution_qfq_vwap"]],
            on=["security_id", "trade_date"],
            how="left",
            validate="one_to_one",
        )
        f["official_close"] = f.close * f.qfq_multiplier
        f["open"] = f.open * f.qfq_multiplier
        f["close"] = f.preclose1455
        f["vwap"] = f.execution_qfq_vwap
        f["segment"] = f.qfq_segment_start_session
        frames.append(
            f[
                [
                    "security_id",
                    "trade_date",
                    "open",
                    "close",
                    "vwap",
                    "official_close",
                    "segment",
                    "observed_trade",
                ]
            ]
        )
        inputs[str(path.relative_to(ROOT))] = digest(path)
        inputs[str(multpath.relative_to(ROOT))] = digest(multpath)
    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["trade_date", "security_id"]).reset_index(drop=True)
    cal = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet", columns=["cal_date", "is_open"]
    )
    days = pd.DatetimeIndex(
        pd.to_datetime(cal.loc[cal.is_open.astype(str).eq("1"), "cal_date"])
    )
    result = scheduled_returns(prices, days)
    assert len(result) == len(prices)
    stats = []
    comparisons = []
    parts = {}
    for year in range(2010, 2025):
        out = result.loc[result.trade_date.dt.year.eq(year)].copy()
        dest = P / f"labels/year={year}/data.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(dest, index=False)
        parts[str(year)] = dict(
            path=str(dest.relative_to(P)), sha256=digest(dest), rows=len(out)
        )
        stats.append(
            dict(
                year=year,
                rows=len(out),
                **{
                    name: int(out[name].notna().sum())
                    for name in [
                        "open1d",
                        "open5d",
                        "close1d",
                        "close5d",
                        "vwap1d",
                        "vwap5d",
                        "close_to_open",
                        "open_to_close",
                    ]
                },
            )
        )
        legacy = pd.read_parquet(
            SOURCE / f"daily/year={year}/data.parquet",
            columns=[
                "security_id",
                "trade_date",
                "open1d",
                "open5d",
                "close1d",
                "close5d",
                "label1d_known_date",
                "label5d_known_date",
            ],
        )
        legacy.trade_date = pd.to_datetime(legacy.trade_date).astype("datetime64[ns]")
        for h in [1, 5]:
            legacy.loc[
                pd.to_datetime(legacy[f"label{h}d_known_date"]).ge("2025-01-01"),
                [f"open{h}d", f"close{h}d"],
            ] = np.nan
        cmp = out.merge(
            legacy,
            on=["security_id", "trade_date"],
            suffixes=("", "_old"),
            validate="one_to_one",
        )
        for name in ["open1d", "open5d", "close1d", "close5d"]:
            a, b = cmp[name].to_numpy(), cmp[name + "_old"].to_numpy()
            both = np.isfinite(a) & np.isfinite(b)
            comparisons.append(
                dict(
                    year=year,
                    label=name,
                    paired=int(both.sum()),
                    differences=int((np.abs(a[both] - b[both]) > 1e-10).sum()),
                    old_only=int((np.isfinite(b) & ~np.isfinite(a)).sum()),
                    new_only=int((~np.isfinite(b) & np.isfinite(a)).sum()),
                )
            )
        oldpath = (
            ROOT
            / f"data/processed/a_share_platform_labels_v28/labels/year={year}/data.parquet"
        )
        old = pd.read_parquet(oldpath, columns=["security_id", "trade_date", "vwap5d"])
        old.trade_date = pd.to_datetime(old.trade_date).astype("datetime64[ns]")
        cmp = out.merge(
            old,
            on=["security_id", "trade_date"],
            suffixes=("", "_old"),
            validate="one_to_one",
        )
        active = prices.loc[
            prices.trade_date.dt.year.eq(year),
            ["security_id", "trade_date", "observed_trade"],
        ]
        cmp = cmp.merge(active, on=["security_id", "trade_date"], validate="one_to_one")
        expected = cmp.vwap5d_old.where(cmp.observed_trade)
        np.testing.assert_allclose(
            cmp.vwap5d, expected, atol=1e-12, rtol=0, equal_nan=True
        )
        print("labels verified", year, len(out), flush=True)
    pd.DataFrame(stats).to_csv(P / "coverage.csv", index=False)
    pd.DataFrame(comparisons).to_csv(P / "legacy_comparison.csv", index=False)
    write_json(
        P / "manifest.json",
        dict(
            protocol="scheduled_long_event_clock_v47",
            source_sha256=digest(Path(__file__)),
            timeline_source_sha256=digest(
                ROOT / "src/quant_research/execution_timeline.py"
            ),
            source_quality_passed=False,
            production_approved=False,
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            rows=len(result),
            partitions=parts,
            input_sha256=inputs,
            points_manifest_sha256=digest(POINTS / "manifest.json"),
            verified_vwap5d_all_signal_trade_rows=True,
            excluded_nontrading_signals=True,
            remaining_source_defects="v46 status/corporate-action audit unresolved; this is a timing candidate, not repaired source data",
            same_scale="Original within-segment adjustment anchor is shared for every endpoint; no future anchor level is used as an X feature.",
            fields="close1d/5d are positive-transaction 14:55 endpoints; official daily close is only the EOD mark; vwap is ONLY 14:50-14:55.",
            valuation="close_to_open and open_to_close are price components; actual strategy PnL must use old/new shares and a common prior NAV denominator",
        ),
    )


if __name__ == "__main__":
    run()
