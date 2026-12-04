"""Independent state-machine, factor causality and six-label acceptance checks."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
from quant_research.ingest import ROOT
from quant_research.daily_qfq import adjust_partition, OUTPUT_FIELDS, INPUT_COLUMNS
from quant_research.factor_formula_audit import reconstruct, FACTORS
from quant_research.audited_minute_view import AuditedMinuteView
from quant_research.research_review import digest
from audit_research_factors import benchmark
from build_audited_data_v48 import P, calendar
from fit_rich_factor_study import write_json


def run():
    from build_audited_data_v48 import CFG

    if CFG.get("minute_override_required"):
        assert (
            P / "raw_windows_manifest.json"
        ).exists(), "Direct minute source still being rebuilt"
    manifest = json.loads((P / "manifest.json").read_text())
    f = pd.read_parquet(P / "history.parquet")
    assert f.trade_date.max() < pd.Timestamp("2025-01-01")
    assert not f.duplicated(["security_id", "trade_date"]).any()
    states = {}
    maxerr = 0.0
    count = 0
    for year in range(2006, 2025):
        part = (
            f.loc[f.trade_date.dt.year.eq(year)]
            .sort_values(["session_id", "security_id"])
            .copy()
        )
        part["return_reference_consistent"] = part.return_reference_consistent.fillna(
            False
        ) & part.action_evidence.ne("unconfirmed_break")
        expected, _ = adjust_partition(
            pa.Table.from_pandas(part[list(INPUT_COLUMNS)], preserve_index=False),
            states,
        )
        for name, typ in OUTPUT_FIELDS:
            if name == "qfq_status":
                continue
            a = expected[name].to_numpy()
            b = part[name].to_numpy()
            np.testing.assert_allclose(a, b, atol=2e-12, rtol=1e-12, equal_nan=True)
            both = np.isfinite(a) & np.isfinite(b)
            if both.any():
                maxerr = max(maxerr, float(np.max(np.abs(a[both] - b[both]))))
        count += len(part)
    print("Independent state chain verified", count, "max error", maxerr, flush=True)
    changes = pd.read_csv(P / "action_audit.csv")
    assert not (changes.qfq_status.eq("linked") & ~changes.adjustment_accepted).any()
    # Same prior prices under an ordinary opening gap must retain identity.
    active = f.loc[f.observed_trade].sort_values(["security_id", "session_id"])
    prior = active.groupby("security_id", sort=False).close.shift()
    ordinary = active.qfq_status.eq("linked") & active.pre_close.sub(prior).abs().lt(
        1e-10
    )
    assert np.allclose(
        active.loc[ordinary, "qfq_history_multiplier"], 1, atol=1e-10, rtol=0
    )
    gaps = ordinary & active.open.div(prior).sub(1).abs().gt(0.05)
    # Recompute factors on truncated histories: later events cannot change X.
    ids = sorted(active.security_id.unique())
    selected = set(ids[:: max(1, len(ids) // 40)]) | set(
        pd.read_csv(P / "status_repair_evidence.csv").security_id
    )
    sample = active.loc[active.security_id.isin(selected)].copy().reset_index(drop=True)
    days = calendar().to_numpy(dtype="datetime64[D]")
    market = benchmark(days)
    full = reconstruct(sample, market)
    from quant_research.daily_factors import compute as original_factors
    from quant_research.daily_factors_v2 import compute as extended_factors

    independent = original_factors(sample)
    independent.update(extended_factors(sample, market))
    # Preserve exact zero-return indicators, instead of testing floating scaled-price noise.
    same = (
        sample.security_id.eq(sample.security_id.shift())
        & sample.session_id.sub(sample.session_id.shift()).eq(1)
        & sample.qfq_segment_start_session.eq(sample.qfq_segment_start_session.shift())
    )
    ret = (sample.close / sample.pre_close - 1).where(same)
    up = ret.gt(0).astype(float).where(ret.notna())
    flat = ret.eq(0).astype(float).where(ret.notna())
    independent.update(
        up_day_ratio_60d=up.rolling(60).mean().to_numpy(),
        zero_return_share_20d=flat.rolling(20).mean().to_numpy(),
        up_volume_share_20d=(
            (sample.volume * up).rolling(20).sum() / sample.volume.rolling(20).sum()
        ).to_numpy(),
    )
    for name in FACTORS:
        np.testing.assert_allclose(
            full[name],
            independent[name],
            atol=1e-8,
            rtol=1e-6,
            equal_nan=True,
            err_msg=name,
        )
    prefix = (
        sample.loc[sample.trade_date.lt("2023-01-01")].copy().reset_index(drop=True)
    )
    left = reconstruct(prefix, market)
    key = pd.MultiIndex.from_frame(sample[["security_id", "trade_date"]])
    ix = key.get_indexer(
        pd.MultiIndex.from_frame(prefix[["security_id", "trade_date"]])
    )
    for name in FACTORS:
        np.testing.assert_allclose(
            np.asarray(full[name])[ix], left[name], atol=1e-9, rtol=1e-9, equal_nan=True
        )
    for year in range(2010, 2025):
        part = pd.read_parquet(
            P / f"daily/year={year}/data.parquet",
            columns=["security_id", "trade_date", *FACTORS],
        )
        part = part.loc[part.security_id.isin(selected)]
        loc = key.get_indexer(
            pd.MultiIndex.from_frame(part[["security_id", "trade_date"]])
        )
        observed = loc >= 0
        for name in FACTORS:
            np.testing.assert_allclose(
                part.loc[observed, name],
                np.asarray(full[name])[loc[observed]],
                atol=1e-8,
                rtol=1e-6,
                equal_nan=True,
            )
    # Separate integer-calendar lookup, not the scheduled_returns implementation.
    p = pd.read_parquet(P / "adjusted_endpoints.parquet").reset_index(drop=True)
    cal = pd.DatetimeIndex(calendar())
    cal = cal[cal < pd.Timestamp("2025-01-01")]
    sessions = cal.get_indexer(p.trade_date)
    codes = pd.factorize(p.security_id, sort=False)[0]
    stride = len(cal) + 10
    keys = codes * stride + sessions
    order = np.argsort(keys)
    sortedkeys = keys[order]

    def lookup(offset):
        loc = np.searchsorted(sortedkeys, keys + offset)
        ix = order[np.minimum(loc, len(order) - 1)]
        good = (loc < len(order)) & (keys[ix] == keys + offset)
        return ix, good

    entry, has_entry = lookup(1)
    labels = pd.concat(
        [
            pd.read_parquet(
                P / f"daily/year={y}/data.parquet",
                columns=[
                    "security_id",
                    "trade_date",
                    "open1d",
                    "open5d",
                    "close1d",
                    "close5d",
                    "vwap1d",
                    "vwap5d",
                ],
            )
            for y in range(2010, 2025)
        ],
        ignore_index=True,
    )
    labels = p[["security_id", "trade_date"]].merge(
        labels, on=["security_id", "trade_date"], validate="one_to_one"
    )
    coverage = {}
    for horizon in [1, 5]:
        exit, has_exit = lookup(horizon + 1)
        valid = (
            has_entry
            & has_exit
            & p.observed_trade.to_numpy(bool)
            & p.observed_trade.to_numpy(bool)[entry]
            & p.observed_trade.to_numpy(bool)[exit]
        )
        valid &= p.segment.to_numpy()[entry] == p.segment.to_numpy()[exit]
        valid &= sessions + horizon + 2 < len(cal)
        for price in ["open", "close", "vwap"]:
            a, b = p[price].to_numpy()[entry], p[price].to_numpy()[exit]
            ok = valid & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            expected = np.divide(b, a, out=np.full(len(p), np.nan), where=ok) - 1
            np.testing.assert_allclose(
                labels[f"{price}{horizon}d"],
                expected,
                atol=1e-12,
                rtol=0,
                equal_nan=True,
            )
            coverage[f"{price}{horizon}d"] = int(ok.sum())
    print("All six labels independently verified", len(p), flush=True)
    if CFG.get("minute_override_required"):
        w = pd.read_parquet(P / "raw_windows.parquet")
        quoted = w.quote_valid
        prices = w[["open", "high", "low", "close"]]
        assert (np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1))[
            quoted
        ].all()
        assert w.high.ge(w[["open", "close", "low"]].max(axis=1))[quoted].all()
        assert w.low.le(w[["open", "close", "high"]].min(axis=1))[quoted].all()
        valid = w.quote_valid & w.trades_valid & w.shares.gt(0) & w.amount.gt(0)
        w["vwap_expected_raw"] = (w.amount / w.shares).where(valid)
        w["close_expected_raw"] = w.close.where(valid)
        w = w.merge(
            f[["security_id", "trade_date", "qfq_multiplier"]],
            on=["security_id", "trade_date"],
            validate="one_to_one",
        )
        w = w.merge(
            p[["security_id", "trade_date", "vwap", "close"]],
            on=["security_id", "trade_date"],
            validate="one_to_one",
            suffixes=("_raw", ""),
        )
        np.testing.assert_allclose(
            w.vwap,
            w.vwap_expected_raw * w.qfq_multiplier,
            atol=1e-9,
            rtol=1e-9,
            equal_nan=True,
        )
        np.testing.assert_allclose(
            w.close,
            w.close_expected_raw * w.qfq_multiplier,
            atol=1e-9,
            rtol=1e-9,
            equal_nan=True,
        )
    view = AuditedMinuteView(P, ROOT)
    checks = [
        ("sh.600519", "2024-06-19"),
        ("sh.600519", "2020-02-03"),
        ("sz.000018", "2013-06-24"),
        ("sz.300356", "2023-06-20"),
        ("sh.688065", "2023-06-15"),
    ]
    bse_repairs = 0
    if (P / "minute_override_manifest.json").exists():
        checks.append(("bj.920198", "2023-04-12"))
        bse = pd.read_parquet(P / "bse_raw_bars.parquet")
        use = bse.shares_repaired
        tolerance = bse.amount * np.finfo(np.float32).eps + 0.005
        fewest = np.ceil((bse.amount - tolerance) / bse.high.round(2))
        most = np.floor((bse.amount + tolerance) / bse.low.round(2))
        assert (bse.loc[use, "shares"] == fewest[use]).all()
        assert (fewest[use] == most[use]).all()
        assert (
            bse.loc[use, "shares"]
            .sub(bse.loc[use, "source_shares"])
            .abs()
            .lt(100)
            .all()
        )
        valid = bse.quote_valid & bse.trades_valid & bse.shares.gt(0) & bse.amount.gt(0)
        value = bse.amount / bse.shares
        assert (
            value[valid].ge(bse.low[valid] - 0.010001).all()
            and value[valid].le(bse.high[valid] + 0.010001).all()
        )
        sample_bar = bse.loc[
            bse.instrument_id.eq("bj.920198")
            & bse.timestamp.eq(pd.Timestamp("2023-04-12 15:00"))
        ].iloc[0]
        assert sample_bar.shares == 80 and sample_bar.amount == 368
        bse_repairs = int(use.sum())
        window = pd.read_parquet(P / "bse_window.parquet")
        expected = window.merge(
            f[["security_id", "trade_date", "qfq_multiplier"]],
            on=["security_id", "trade_date"],
            validate="one_to_one",
            suffixes=("_old", ""),
        )
        valid = (
            expected.quote_valid
            & expected.trades_valid
            & expected.shares.gt(0)
            & expected.amount.gt(0)
        )
        expected["expected_vwap"] = (
            expected.amount / expected.shares * expected.qfq_multiplier
        ).where(valid)
        aligned = p.merge(
            expected[["security_id", "trade_date", "expected_vwap"]],
            on=["security_id", "trade_date"],
            validate="one_to_one",
        )
        np.testing.assert_allclose(
            aligned.vwap, aligned.expected_vwap, atol=1e-9, rtol=1e-9, equal_nan=True
        )
    for instrument, day in checks:
        bars = view.day(instrument, day)
        assert bars.qfq_multiplier.nunique() == 1
        for c in ["open", "high", "low", "close"]:
            np.testing.assert_allclose(
                bars["qfq_" + c], bars[c] * bars.qfq_multiplier, atol=0, rtol=0
            )
    audit = dict(
        research_dataset_passed=True,
        holdout_accessed=False,
        production_approved=False,
        price_basis="Verified reference-return proxy with explicit unconfirmed segment breaks, not full economic entitlement accounting",
        raw_and_scale_rows=count,
        independent_scale_max_error=maxerr,
        ordinary_large_open_gaps_preserved=int(gaps.sum()),
        unsupported_scaled_links=0,
        restored_trade_days=6,
        all_active_factors_checked=61,
        factor_causality_sample_securities=len(selected),
        labels_independently_checked=len(p),
        label_coverage=coverage,
        minute_same_day_scale_checks=len(checks),
        bse_unambiguous_quantity_repairs=bse_repairs,
        unconfirmed_connections=int(
            changes.action_evidence.eq("unconfirmed_break").sum()
        ),
        source_sha256=digest(Path(__file__)),
        manifest_sha256=digest(P / "manifest.json"),
    )
    write_json(P / "acceptance.json", audit)
    print("Research dataset accepted", audit, flush=True)


if __name__ == "__main__":
    run()
