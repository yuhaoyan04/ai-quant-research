"""Rebuild the repaired issuer's daily scales, 61 factors and six lagged labels.

Output is an explicit overlay candidate, not a silent alteration of Data54.
Daily and five-minute prices share the same scale; quantities remain raw.
"""

import json
import numpy as np
import pandas as pd

from quant_research.corporate_action_evidence import corroborate_connections
from quant_research.execution_timeline import scheduled_returns
from quant_research.factor_formula_audit import FACTORS, reconstruct
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from audit_research_factors import benchmark
from fit_rich_factor_study import write_json


P = ROOT / "data/processed/a_share_actions_v59"
PARENT = ROOT / "data/processed/a_share_audited_research_v54"
SID = "sh.600387"


def main():
    out = P / "daily_patch"
    out.mkdir(exist_ok=True)
    rawpath = P / "daily_repair/sh.600387_2006_2024.parquet"
    raw = pd.read_parquet(rawpath)
    old = pd.read_parquet(PARENT / "history.parquet", filters=[("instrument_id", "=", SID)])
    calpath = ROOT / "data/a_share_full/calendar.parquet"
    c = pd.read_parquet(calpath, columns=["cal_date", "is_open"])
    days = pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open.astype(str).eq("1"), "cal_date"])).sort_values()
    raw.trade_date = pd.to_datetime(raw.trade_date).astype("datetime64[ns]")
    assert raw.trade_date.max() < pd.Timestamp("2025-01-01")
    raw["session_id"] = days.get_indexer(raw.trade_date)
    assert raw.session_id.ge(0).all()
    raw["available_date"] = days.to_numpy()[raw.session_id + 1]
    for name in raw.columns:
        if name not in ("trade_date", "instrument_id", "available_date", "adjustflag"):
            raw[name] = pd.to_numeric(raw[name], errors="coerce")
    raw["turnover_ratio"] = raw["turn"] / 100
    raw["float_shares_est"] = raw.volume / raw.turnover_ratio.where(raw.turnover_ratio.gt(0))
    raw["security_id"], raw["exchange"] = SID, "sh"
    raw["canonical_security_day"] = True
    raw["observed_trade"] = raw.trade_status.eq(1) & raw.volume.gt(0) & raw.amount.gt(0) & raw.close.gt(0)
    raw["reported_trade_status"] = raw.trade_status
    raw["status_repaired"] = False
    cols = [n for n in old.columns if not n.startswith("qfq_") and n not in
            ("source_epoch", "return_1d", "return_reference_consistent", "action_evidence")]
    # Existing raw values have reviewed provenance. Do not replace their
    # fundamentals or other fields merely because a newer response is available.
    f = pd.concat([old[cols], raw.loc[raw.trade_date.gt(old.trade_date.max()), cols]], ignore_index=True)
    assert not f.duplicated(["security_id", "trade_date"]).any()
    assert np.array_equal(days.get_indexer(f.trade_date), f.session_id)
    f["source_epoch"] = ((f.session_id.diff().ne(1)) | (~f.observed_trade & f.trade_status.ne(0))).cumsum()
    a = f.loc[f.observed_trade].copy().reset_index(drop=True)
    a["previous_close"], a["previous_date"] = a.close.shift(), a.trade_date.shift()
    a["reference_ratio"] = a.pre_close / a.previous_close
    ordinary = a.reference_ratio.sub(1).abs().le(1e-10).to_numpy()
    primary = pd.read_parquet(PARENT / "evidence/dividend_events.parquet").rename(columns={"code": "instrument_id"})
    primary = primary.loc[primary.instrument_id.eq(SID) & primary.dividOperateDate.str.len().eq(10)].copy()
    primary["trade_date"] = pd.to_datetime(primary.dividOperateDate)
    for name in ("dividCashPsBeforeTax", "dividStocksPs", "dividReserveToStockPs"):
        primary[name] = pd.to_numeric(primary[name], errors="coerce").fillna(0)
    supplement = pd.read_parquet(PARENT / "evidence/supplemental_actions.parquet")
    supplement = supplement.loc[supplement.instrument_id.eq(SID)]
    confirmed, proof = corroborate_connections(a, primary, supplement,
        .010001 + 2e-6 * a.previous_close.abs().to_numpy(), return_proof=True)
    ret = a.close / a.pre_close - 1
    consistent = np.isfinite(ret) & a.pre_close.gt(0) & (ret*100-a.pct_chg).abs().le(.05)
    linked = a.source_epoch.eq(a.source_epoch.shift()) & consistent & (ordinary | confirmed)
    start = np.maximum.accumulate(np.where(~linked, np.arange(len(a)), 0))
    step = np.where(linked, a.reference_ratio, 1.)
    a["qfq_segment_start_session"] = a.session_id.to_numpy()[start]
    a["qfq_log_scale"] = pd.Series(-np.log(step)).groupby(start).cumsum().to_numpy()
    anchor = a.groupby("qfq_segment_start_session").qfq_log_scale.transform("last")
    a["qfq_multiplier"] = np.exp(a.qfq_log_scale-anchor)
    a["qfq_history_multiplier"] = np.where(linked, step, np.nan)
    a["qfq_return_1d"] = ret.where(linked)
    a["return_1d"], a["return_reference_consistent"] = ret, consistent
    a["action_evidence"] = np.where(ordinary, "ordinary", np.where(confirmed, "dividend_terms", "unconfirmed_break"))
    a["qfq_status"] = np.where(linked, "linked", np.where(a.action_evidence.eq("unconfirmed_break"), "unconfirmed_action_break", "segment_start"))
    state = [n for n in a.columns if n.startswith("qfq_") or n in ("return_1d", "return_reference_consistent", "action_evidence")]
    f = f.merge(a[["trade_date", *state]], on="trade_date", how="left", validate="one_to_one")
    f["qfq_status"] = f.qfq_status.fillna("no_trade")
    overlap = old[["trade_date", "qfq_log_scale", "qfq_status"]].merge(
        f[["trade_date", "qfq_log_scale", "qfq_status"]], on="trade_date", suffixes=("_old", "_new"))
    np.testing.assert_allclose(overlap.qfq_log_scale_old, overlap.qfq_log_scale_new, atol=2e-12, rtol=2e-12, equal_nan=True)
    assert overlap.qfq_status_old.equals(overlap.qfq_status_new)
    proof.to_parquet(out / "dated_action_proofs.parquet", index=False)
    f.to_parquet(out / "history.parquet", index=False)
    values = reconstruct(a, benchmark(days.to_numpy(dtype="datetime64[D]")))
    for name in FACTORS:
        a[name] = values[name]
    factors = f.merge(a[["trade_date", *FACTORS]], on="trade_date", how="left", validate="one_to_one")
    # Independently verify all old factor values, not merely old closing prices.
    comparisons = []
    for year in range(2010, 2015):
        previous = pd.read_parquet(PARENT / f"daily/year={year}/data.parquet",
            columns=["security_id", "trade_date", *FACTORS], filters=[("security_id", "=", SID)])
        both = previous.merge(factors[["trade_date", *FACTORS]], on="trade_date", suffixes=("_old", "_new"))
        for name in FACTORS:
            np.testing.assert_allclose(both[name+"_old"], both[name+"_new"], atol=1e-8, rtol=1e-6, equal_nan=True)
        comparisons.append(dict(year=year, rows=len(both), factor_columns=len(FACTORS)))
    minute_path = ROOT / "data/a_share_full/minute_open_archive_v1/data/stock_1m/SH/600387.parquet"
    m = pd.read_parquet(minute_path, filters=[("timestamp", ">=", pd.Timestamp("2010-01-01")),
        ("timestamp", "<", pd.Timestamp("2025-01-01"))]).sort_values("timestamp")
    m["trade_date"] = m.timestamp.dt.normalize()
    clock = m.timestamp.dt.hour*60+m.timestamp.dt.minute
    bucket = ((clock+4)//5*5).mask(clock.isin([570,780]), clock+5)
    m["bar_end"] = m.trade_date + pd.to_timedelta(bucket, unit="min")
    bars = m.groupby(["trade_date", "bar_end"]).agg(open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"), shares=("volume", "sum"), amount=("turnover", "sum")).reset_index()
    bars = bars.merge(f[["trade_date", "qfq_multiplier"]], on="trade_date", validate="many_to_one")
    for name in ("open", "high", "low", "close"):
        bars["qfq_"+name] = bars[name]*bars.qfq_multiplier
    bars["security_id"], bars["instrument_id"] = SID, SID
    bars["timestamp"] = bars.bar_end
    bars["quote_valid"] = np.isfinite(bars[["open", "high", "low", "close"]]).all(axis=1) & bars.low.gt(0) & bars.high.ge(bars.low)
    vwap = bars.amount/bars.shares.where(bars.shares.gt(0))
    bars["trades_valid"] = bars.quote_valid & bars.shares.gt(0) & bars.amount.gt(0) & vwap.ge(bars.low-.010001) & vwap.le(bars.high+.010001)
    bars.to_parquet(out / "five_minute.parquet", index=False)
    tail = bars.loc[bars.timestamp.dt.strftime("%H:%M").eq("14:55")].copy()
    tail["near_close"] = tail.qfq_close.where(tail.trades_valid)
    tail["vwap"] = (tail.amount/tail.shares*tail.qfq_multiplier).where(tail.trades_valid)
    price = f.loc[f.trade_date.ge("2010-01-01")].merge(tail[["trade_date", "near_close", "vwap"]], on="trade_date", how="left", validate="one_to_one")
    price["official_close"] = price.close*price.qfq_multiplier
    price["open"] *= price.qfq_multiplier
    price["close"], price["segment"] = price.near_close, price.qfq_segment_start_session
    labels = scheduled_returns(price, days)
    daily = factors.loc[factors.trade_date.ge("2010-01-01")].merge(labels, on=["security_id", "trade_date"], validate="one_to_one")
    daily.to_parquet(out / "daily.parquet", index=False)
    write_json(out / "acceptance.json", dict(
        status="SINGLE_ISSUER_OVERLAY_REBUILT_NOT_FULL_RESEARCH_PROMOTION", security_id=SID,
        old_history_rows=len(old), history_rows=len(f), added_rows=len(f)-len(old),
        factors=len(FACTORS), overlapping_factor_comparisons=comparisons,
        nonidentity_dated_connections=len(proof),
        unexplained_reference_changes=int((~ordinary & ~confirmed & a.previous_close.notna()).sum()),
        five_minute_rows=len(bars), minute_days=bars.trade_date.nunique(),
        valid_near_close_days=int(tail.trades_valid.sum()),
        label_nonmissing={n: int(daily[n].notna().sum()) for n in ("open1d", "open5d", "close1d", "close5d", "vwap1d", "vwap5d")},
        frozen_parent_unchanged=True, holdout_outcomes_accessed=False,
        global_cross_section_reprocessing_and_model_rebuild_required=True,
        source_sha256=digest(__file__), minute_source_sha256=digest(minute_path), raw_repair_sha256=digest(rawpath),
        files={str(p.relative_to(ROOT)): digest(p) for p in out.glob("*.parquet")},
    ))
    print("Issuer patch rebuilt", len(f), "daily rows", len(bars), "five-minute bars", flush=True)


if __name__ == "__main__":
    main()
