"""Rebuild raw state, evidence-gated scales, every active factor and labels.

Immutable parents are never changed. Unconfirmed reference changes start a
segment, not an invented action. Opening prices never determine a scale.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.factor_formula_audit import reconstruct, FACTORS
from quant_research.execution_timeline import scheduled_returns
from audit_research_factors import benchmark
from fit_rich_factor_study import write_json

CONFIG = ROOT / os.environ.get("AUDITED_RESEARCH_CONFIG", "config/data_repair_v48.yaml")
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
OLD = ROOT / "data/processed/a_share_repaired_research_v24"
BASE = ROOT / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
END = pd.Timestamp("2025-01-01")
RAW = [
    "security_id",
    "instrument_id",
    "exchange",
    "trade_date",
    "available_date",
    "session_id",
    "observed_trade",
    "canonical_security_day",
    "trade_status",
    "is_st",
    "open",
    "high",
    "low",
    "close",
    "pre_close",
    "volume",
    "amount",
    "turnover_ratio",
    "pe_ttm",
    "pb_mrq",
    "ps_ttm",
    "pcf_ncf_ttm",
    "float_shares_est",
    "pct_chg",
    "adjustflag",
]


def calendar():
    cal = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet", columns=["cal_date", "is_open"]
    )
    return pd.DatetimeIndex(
        pd.to_datetime(cal.loc[cal.is_open.astype(str).eq("1"), "cal_date"])
    ).sort_values()


def status_repairs():
    q = pd.read_csv(
        ROOT / "data/processed/a_share_report_review_v46/trade_status_conflicts.csv"
    )
    frames = []
    proof = []
    for row in q.itertuples():
        ex, code = row.instrument_id.split(".")
        path = (
            ROOT
            / f"data/a_share_full/minute_open_archive_v1/data/stock_1m/{ex.upper()}/{code}.parquet"
        )
        day = pd.Timestamp(row.trade_date)
        f = pd.read_parquet(
            path,
            filters=[
                ("timestamp", ">=", day),
                ("timestamp", "<", day + pd.Timedelta(days=1)),
            ],
        ).sort_values("timestamp")
        assert (f.timestamp.dt.normalize() == day).all() and f.timestamp.iloc[
            -1
        ].strftime("%H:%M") == "15:00"
        active = f.volume.gt(0) & f.turnover.gt(0)
        assert active.any() and abs(f.close.iloc[-1] - row.close) <= 0.010001
        assert abs(f.volume.sum() - row.volume) <= max(1, row.volume * 0.001)
        assert abs(f.turnover.sum() - row.amount) <= max(1, row.amount * 0.001)
        proof.append(
            dict(
                security_id=row.security_id,
                trade_date=str(day.date()),
                official_close=float(f.close.iloc[-1]),
                last_positive_minute_close=float(f.loc[active, "close"].iloc[-1]),
                positive_minutes=int(active.sum()),
                raw_source_sha256=digest(path),
                status_effective=1,
            )
        )
        # End-time buckets, with auction marks included in the appropriate bucket.
        minute = f.timestamp.dt.hour * 60 + f.timestamp.dt.minute
        bucket = ((minute + 4) // 5 * 5).mask(minute.isin([570, 780]), minute + 5)
        f["timestamp"] = day + pd.to_timedelta(bucket, unit="min")
        g = (
            f.groupby("timestamp", sort=True)
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                shares=("volume", "sum"),
                amount=("turnover", "sum"),
            )
            .reset_index()
        )
        g["trade_date"] = day
        g["security_id"] = row.security_id
        g["instrument_id"] = row.instrument_id
        g["quote_valid"] = True
        g["trades_valid"] = True
        frames.append(g)
    pd.DataFrame(proof).to_csv(P / "status_repair_evidence.csv", index=False)
    bars = pd.concat(frames, ignore_index=True)
    bars.to_parquet(P / "restored_raw_bars.parquet", index=False)
    return pd.DataFrame(proof), bars


def raw_stage():
    P.mkdir(parents=True, exist_ok=True)
    evidence = P / "evidence/dividend_events.parquet"
    if not (P / "evidence/dividend_manifest.json").exists():
        raise RuntimeError("Dividend collection is still running")
    repairs, _ = status_repairs()
    frames = []
    sources = {}
    for year in range(2006, 2025):
        path = (
            OLD if year >= 2010 else ROOT / "data/processed/daily_qfq_rebuilt_v1"
        ) / f"daily/year={year}/data.parquet"
        f = pd.read_parquet(path, columns=RAW)
        frames.append(f.loc[f.canonical_security_day].copy())
        sources[str(path.relative_to(ROOT))] = digest(path)
    f = pd.concat(frames, ignore_index=True)
    f.trade_date = pd.to_datetime(f.trade_date).astype("datetime64[ns]")
    f.available_date = pd.to_datetime(f.available_date).astype("datetime64[ns]")
    assert (
        f.trade_date.max() < END
        and not f.duplicated(["security_id", "trade_date"]).any()
    )
    f["reported_trade_status"] = f.trade_status
    repair_keys = pd.MultiIndex.from_frame(
        repairs.assign(trade_date=pd.to_datetime(repairs.trade_date))[
            ["security_id", "trade_date"]
        ]
    )
    use = pd.MultiIndex.from_frame(f[["security_id", "trade_date"]]).isin(repair_keys)
    assert use.sum() == 6
    f.loc[use, "trade_status"] = 1
    f.loc[use, "observed_trade"] = True
    f["status_repaired"] = use
    f = f.sort_values(["security_id", "session_id"]).reset_index(drop=True)
    active = f.loc[f.observed_trade].copy()
    active["previous_close"] = active.groupby("security_id", sort=False).close.shift()
    active["previous_date"] = active.groupby(
        "security_id", sort=False
    ).trade_date.shift()
    active["reference_ratio"] = active.pre_close / active.previous_close
    events = pd.read_parquet(
        ROOT / "data/a_share_full/adjustment_events.parquet",
        filters=[("effective_date", "<", "2025-01-01")],
    )
    events.effective_date = pd.to_datetime(events.effective_date).astype(
        "datetime64[ns]"
    )
    joined = pd.merge_asof(
        active.sort_values("trade_date"),
        events[
            ["instrument_id", "effective_date", "backward_adjustment_factor"]
        ].sort_values("effective_date"),
        by="instrument_id",
        left_on="trade_date",
        right_on="effective_date",
        direction="backward",
    ).sort_values(["security_id", "session_id"])
    previous = joined.groupby(
        "security_id", sort=False
    ).backward_adjustment_factor.shift()
    joined["vendor_ratio"] = previous / joined.backward_adjustment_factor
    dividends = pd.read_parquet(evidence)
    dividends = dividends.loc[dividends.dividOperateDate.str.len().eq(10)].copy()
    dividends["trade_date"] = pd.to_datetime(dividends.dividOperateDate).astype(
        "datetime64[ns]"
    )
    dividends = dividends.rename(columns={"code": "instrument_id"})
    dividends = dividends.drop_duplicates(["instrument_id", "trade_date"])
    for col in ["dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"]:
        dividends[col] = pd.to_numeric(dividends[col], errors="coerce").fillna(0)
    joined = joined.merge(
        dividends[
            [
                "instrument_id",
                "trade_date",
                "dividPlanDate",
                "dividCashPsBeforeTax",
                "dividStocksPs",
                "dividReserveToStockPs",
            ]
        ],
        on=["instrument_id", "trade_date"],
        how="left",
        validate="many_to_one",
    ).sort_values(["security_id", "session_id"])
    ref = joined.pre_close.to_numpy()
    prev = joined.previous_close.to_numpy()
    ratio = ref / prev
    tol = 0.010001 + 2e-6 * np.abs(prev)
    ordinary = np.isclose(ratio, 1, rtol=0, atol=1e-10)
    vendor = joined.vendor_ratio.to_numpy()
    same_code = joined.instrument_id.eq(
        joined.groupby("security_id", sort=False).instrument_id.shift()
    ).to_numpy()
    vendor_match = (
        same_code
        & np.isfinite(vendor)
        & (np.abs(vendor - 1) > 1e-10)
        & (np.abs(ref - prev * vendor) <= tol)
    )
    cash = joined.dividCashPsBeforeTax.to_numpy()
    shares = (
        1 + joined.dividStocksPs.to_numpy() + joined.dividReserveToStockPs.to_numpy()
    )
    expected = (prev - cash) / shares
    plan = pd.to_datetime(joined.dividPlanDate, errors="coerce")
    dividend_match = (
        (np.abs(ref - expected) <= tol)
        & plan.lt(joined.trade_date).to_numpy()
        & ((cash > 0) | (shares > 1))
    )
    if CFG.get("supplemental_actions"):
        from quant_research.corporate_action_evidence import corroborate_connections

        supplemental = pd.read_parquet(P / CFG["supplemental_actions"])
        extra, proof = corroborate_connections(
            joined, dividends, supplemental, tol, return_proof=True
        )
        proof.to_csv(P / "supplemental_action_proof.csv", index=False)
        dividend_match |= extra
    # Explicit primary-document exceptions, only after formula/reference verification.
    manual_path = ROOT / "config/action_exceptions_v48.yaml"
    manual = {} if not manual_path.exists() else yaml.safe_load(manual_path.read_text())
    manual_docs = json.loads((P / "evidence/manual/manifest.json").read_text())
    certified = {x["instrument_id"]: x for x in manual_docs if x.get("verified_pdf")}
    manual_match = np.zeros(len(joined), dtype=bool)
    for item in manual.get("events", []):
        if item["instrument_id"] not in certified:
            continue
        doc = certified[item["instrument_id"]]
        assert digest(ROOT / doc["local_file"]) == doc["sha256"]
        mask = joined.instrument_id.eq(item["instrument_id"]) & joined.trade_date.eq(
            pd.Timestamp(item["date"])
        )
        expected_ref = (
            (prev - item["cash"]) / (1 + item["bonus"])
            if "cash" in item
            else np.full(len(prev), item["reference"])
        )
        manual_match |= mask.to_numpy() & (np.abs(ref - expected_ref) <= tol)
    reason = np.where(
        ordinary,
        "ordinary",
        np.where(
            dividend_match,
            "dividend_terms",
            np.where(
                manual_match,
                "primary_document",
                "unconfirmed_break",
            ),
        ),
    )
    joined["action_evidence"] = reason
    joined["vendor_ratio_matches"] = vendor_match
    joined["adjustment_accepted"] = ordinary | dividend_match | manual_match
    # A gap in source sessions or an invalid active reference breaks the chain.
    same = f.security_id.eq(f.security_id.shift())
    continuous = same & f.session_id.sub(f.session_id.shift()).eq(1)
    invalid = ~f.observed_trade & f.trade_status.ne(0)
    f["source_epoch"] = (~continuous | invalid).cumsum()
    joined = joined.merge(
        f[["security_id", "trade_date", "source_epoch"]],
        on=["security_id", "trade_date"],
        validate="one_to_one",
    )
    joined = joined.sort_values(["security_id", "session_id"]).reset_index(drop=True)
    ret = joined.close / joined.pre_close - 1
    valid_reference = (
        np.isfinite(ret)
        & (joined.pre_close > 0)
        & ((ret * 100 - joined.pct_chg).abs() <= 0.05)
    )
    linked = (
        joined.source_epoch.eq(joined.source_epoch.shift())
        & joined.adjustment_accepted
        & valid_reference
    )
    reset = ~linked
    positions = np.arange(len(joined))
    start = np.maximum.accumulate(np.where(reset, positions, 0))
    step = np.where(linked, joined.pre_close / joined.previous_close, 1.0)
    logs = pd.Series(-np.log(step)).groupby(start, sort=False).cumsum().to_numpy()
    joined["qfq_segment_start_session"] = joined.session_id.to_numpy()[start]
    joined["qfq_log_scale"] = logs
    joined["qfq_history_multiplier"] = np.where(linked, step, np.nan)
    joined["qfq_return_1d"] = ret.where(linked)
    joined["qfq_status"] = np.where(
        linked,
        "linked",
        np.where(
            joined.action_evidence.eq("unconfirmed_break"),
            "unconfirmed_action_break",
            "segment_start",
        ),
    )
    joined["return_reference_consistent"] = valid_reference
    joined["return_1d"] = ret
    anchor = joined.groupby(
        ["security_id", "qfq_segment_start_session"], sort=False
    ).qfq_log_scale.transform("last")
    joined["qfq_multiplier"] = np.exp(logs - anchor)
    keep = [
        "security_id",
        "trade_date",
        "qfq_segment_start_session",
        "qfq_log_scale",
        "qfq_history_multiplier",
        "qfq_return_1d",
        "qfq_status",
        "return_reference_consistent",
        "return_1d",
        "action_evidence",
        "qfq_multiplier",
    ]
    f = f.merge(
        joined[keep],
        on=["security_id", "trade_date"],
        how="left",
        validate="one_to_one",
    )
    f["qfq_status"] = f.qfq_status.fillna("no_trade")
    changes = joined.loc[
        ~ordinary & joined.previous_close.notna(),
        [
            "security_id",
            "instrument_id",
            "trade_date",
            "previous_close",
            "pre_close",
            "reference_ratio",
            "vendor_ratio",
            "action_evidence",
            "adjustment_accepted",
            "qfq_status",
        ],
    ]
    changes.to_csv(P / "action_audit.csv", index=False)
    assert (
        np.isfinite(joined.qfq_multiplier).all() and joined.qfq_multiplier.gt(0).all()
    )
    assert not ((joined.qfq_status == "linked") & ~joined.adjustment_accepted).any()
    f.to_parquet(P / "history.parquet", index=False)
    write_json(
        P / "raw_manifest.json",
        dict(
            rows=len(f),
            restored_trade_days=6,
            action_status=changes.action_evidence.value_counts().to_dict(),
            linked=int(linked.sum()),
            unsupported_scaled_links=0,
            opening_price_used=False,
            holdout_accessed=False,
            sources=sources,
            evidence_sha256=digest(evidence),
            config_sha256=digest(CONFIG),
            source_sha256=digest(Path(__file__)),
            history_sha256=digest(P / "history.parquet"),
        ),
    )
    print(
        "Raw/scales ready",
        len(f),
        changes.action_evidence.value_counts().to_dict(),
        flush=True,
    )


def factor_stage():
    f = (
        pd.read_parquet(P / "history.parquet")
        .sort_values(["security_id", "session_id"])
        .reset_index(drop=True)
    )
    active = f.loc[f.observed_trade].copy().reset_index()
    days = calendar()
    market = benchmark(days.to_numpy(dtype="datetime64[D]"))
    print("Reconstruct all61 factors", len(active), flush=True)
    values = reconstruct(active, market)
    assert set(values) == set(FACTORS)
    for name in FACTORS:
        out = np.full(len(f), np.nan)
        out[active["index"]] = values[name]
        f[name] = out
    changed = []
    for year in range(2010, 2025):
        part = (
            f.loc[f.trade_date.dt.year.eq(year)]
            .sort_values(["trade_date", "security_id"])
            .copy()
        )
        old = pd.read_parquet(
            OLD / f"daily/year={year}/data.parquet",
            columns=["security_id", "trade_date", *FACTORS],
        )
        old.trade_date = pd.to_datetime(old.trade_date).astype("datetime64[ns]")
        aligned = part[["security_id", "trade_date"]].merge(
            old, on=["security_id", "trade_date"], validate="one_to_one"
        )
        for name in FACTORS:
            a, b = part[name].to_numpy(), aligned[name].to_numpy()
            changed.append(
                dict(
                    year=year,
                    factor=name,
                    changed=int(
                        (~np.isclose(a, b, atol=1e-8, rtol=1e-6, equal_nan=True)).sum()
                    ),
                    missing=int(np.isnan(a).sum()),
                    positive_inf=int(np.isposinf(a).sum()),
                    negative_inf=int(np.isneginf(a).sum()),
                )
            )
        dest = P / f"daily/year={year}/data.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(dest, index=False)
        print("Factors written", year, len(part), flush=True)
    pd.DataFrame(changed).to_csv(P / "factor_changes.csv", index=False)
    write_json(
        P / "factor_manifest.json",
        dict(
            factor_columns=list(FACTORS),
            source_sha256=digest(ROOT / "src/quant_research/factor_formula_audit.py"),
            history_sha256=digest(P / "history.parquet"),
            holdout_accessed=False,
        ),
    )


def endpoint_stage():
    if CFG.get("minute_override_required"):
        meta = json.loads((P / "raw_windows_manifest.json").read_text())
        assert digest(P / "raw_windows.parquet") == meta["sha256"]
        windows = pd.read_parquet(P / "raw_windows.parquet")
        valid = (
            windows.quote_valid
            & windows.trades_valid
            & windows.shares.gt(0)
            & windows.amount.gt(0)
        )
        windows["vwap"] = (windows.amount / windows.shares).where(valid)
        windows["near_close"] = windows.close.where(valid)
        endpoints = windows[
            ["security_id", "instrument_id", "trade_date", "vwap", "near_close"]
        ]
        endpoints.to_parquet(P / "raw_endpoints_final.parquet", index=False)
        finalize_endpoints(endpoints)
        return
    cache = P / "raw_endpoints.parquet"
    if not cache.exists():
        pointroot = ROOT / "data/processed/a_share_execution_window_labels_v8"
        meta = json.loads((pointroot / "manifest.json").read_text())
        assert not meta["holdout_accessed"]

        def check(item):
            path = pointroot / item["path"]
            assert digest(path) == item["sha256"]
            return str(path)

        with ThreadPoolExecutor(max_workers=16) as pool:
            paths = list(pool.map(check, meta["chunks"]))
        points = (
            ds.dataset(paths, format="parquet")
            .to_table(filter=ds.field("trade_date") < END)
            .to_pandas()
        )
        near = pd.read_parquet(
            BASE / "security_days.parquet",
            columns=["instrument_id", "trade_date", "preclose1455"],
            filters=[
                ("trade_date", ">=", pd.Timestamp("2010-01-01")),
                ("trade_date", "<", END),
            ],
        )
        oldscale = pd.concat(
            [
                pd.read_parquet(
                    ROOT
                    / f"data/processed/minute_qfq_code_changes_v1/daily/year={y}/data.parquet",
                    columns=["security_id", "trade_date", "qfq_multiplier"],
                )
                for y in range(2010, 2025)
            ],
            ignore_index=True,
        )
        patch = pd.read_parquet(
            OLD / "five_minute/replacements.parquet", filters=[("trade_date", "<", END)]
        )
        patch = patch.loc[patch.timestamp.dt.strftime("%H:%M").eq("14:55")].copy()
        valid = (
            patch.quote_valid
            & patch.trades_valid
            & patch.shares.gt(0)
            & patch.amount.gt(0)
        )
        patch["execution_qfq_vwap"] = (
            patch.amount / patch.shares * patch.qfq_multiplier
        ).where(valid)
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
        oldscale = pd.concat(
            [
                oldscale.loc[~oldscale.security_id.eq("sz.000018")],
                patch[["security_id", "trade_date", "qfq_multiplier"]],
            ],
            ignore_index=True,
        )
        for t in [points, near, oldscale]:
            t.trade_date = pd.to_datetime(t.trade_date).astype("datetime64[ns]")
        e = points.merge(
            near, on=["instrument_id", "trade_date"], how="left", validate="one_to_one"
        ).merge(
            oldscale,
            on=["security_id", "trade_date"],
            how="left",
            validate="one_to_one",
        )
        e["vwap"] = e.execution_qfq_vwap / e.qfq_multiplier
        e["near_close"] = (e.preclose1455 / e.qfq_multiplier).where(
            e.execution_qfq_vwap.notna()
        )
        e = e[["security_id", "instrument_id", "trade_date", "vwap", "near_close"]]
        restored = pd.read_parquet(P / "restored_raw_bars.parquet")
        restored = restored.loc[
            restored.timestamp.dt.strftime("%H:%M").eq("14:55")
        ].copy()
        restored["vwap"] = (restored.amount / restored.shares).where(
            restored.shares.gt(0) & restored.amount.gt(0)
        )
        restored["near_close"] = restored.close.where(restored.vwap.notna())
        e = pd.concat([e, restored[e.columns]], ignore_index=True)
        assert not e.duplicated(["security_id", "trade_date"]).any()
        e.to_parquet(cache, index=False)
    endpoints = pd.read_parquet(cache)
    finalize_endpoints(endpoints)


def finalize_endpoints(endpoints):
    history = pd.read_parquet(P / "history.parquet")
    history = history.loc[history.trade_date.ge("2010-01-01")].sort_values(
        ["trade_date", "security_id"]
    )
    price = history.merge(
        endpoints.drop(columns="instrument_id"),
        on=["security_id", "trade_date"],
        how="left",
        validate="one_to_one",
    )
    for name in ["vwap", "near_close"]:
        price[name] *= price.qfq_multiplier
    price["official_close"] = price.close * price.qfq_multiplier
    price["open"] *= price.qfq_multiplier
    price["close"] = price.near_close
    price["segment"] = price.qfq_segment_start_session
    labels = scheduled_returns(price, calendar())
    coverage = []
    parts = {}
    for year in range(2010, 2025):
        part = labels.loc[labels.trade_date.dt.year.eq(year)].copy()
        dailyfile = P / f"daily/year={year}/data.parquet"
        source = pd.read_parquet(dailyfile)
        source = source.drop(
            columns=[
                c
                for c in part.columns
                if c not in ["security_id", "trade_date"] and c in source.columns
            ]
        )
        daily = source.merge(
            part, on=["security_id", "trade_date"], validate="one_to_one"
        )
        daily.to_parquet(dailyfile, index=False)
        parts[str(year)] = dict(
            path=str(dailyfile.relative_to(P)),
            rows=len(daily),
            sha256=digest(dailyfile),
        )
        coverage.append(
            dict(
                year=year,
                rows=len(part),
                **{
                    name: int(part[name].notna().sum())
                    for name in [
                        "open1d",
                        "open5d",
                        "close1d",
                        "close5d",
                        "vwap1d",
                        "vwap5d",
                    ]
                },
            )
        )
    pd.DataFrame(coverage).to_csv(P / "label_coverage.csv", index=False)
    price[
        [
            "security_id",
            "instrument_id",
            "trade_date",
            "open",
            "close",
            "vwap",
            "official_close",
            "segment",
            "observed_trade",
        ]
    ].to_parquet(P / "adjusted_endpoints.parquet", index=False)
    write_json(
        P / "manifest.json",
        dict(
            protocol=CFG["protocol"],
            rows=sum(p["rows"] for p in parts.values()),
            start_date="2010-01-04",
            end_date="2024-12-31",
            holdout_accessed=False,
            factor_columns=list(FACTORS),
            partitions=parts,
            accounting_basis=CFG["corporate_action_basis"],
            unconfirmed_policy=CFG["unconfirmed_reference_change"],
            source_sha256=digest(Path(__file__)),
            raw_manifest_sha256=digest(P / "raw_manifest.json"),
            factor_manifest_sha256=digest(P / "factor_manifest.json"),
            acceptance="AWAITING_INDEPENDENT_AUDIT",
            production_approved=False,
        ),
    )
    print("Daily/label candidate complete", flush=True)


if __name__ == "__main__":
    if (P / "release.json").exists():
        raise SystemExit(
            "Frozen research data cannot be overwritten; choose a new release"
        )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["raw", "factors", "labels", "all"], default="all"
    )
    args = parser.parse_args()
    if args.stage in ["raw", "all"]:
        raw_stage()
    if args.stage in ["factors", "all"]:
        factor_stage()
    if args.stage in ["labels", "all"]:
        endpoint_stage()
