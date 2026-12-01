"""Reconstruct research factor windows and their raw daily adjustment links."""

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from audit_research_data import BEGIN, END, FACTORS, LAST, OUTPUT, PIT, QFQ, RAW, ROOT, calendar, equal, load_json, save_json, table
from quant_research.experiment_registry import sha256_file
from quant_research.factor_formula_audit import FACTORS as NAMES, RAW as RAW_FIELDS, reconstruct


INPUT_FIELDS = ("instrument_id", "security_id", "trade_date", "available_date", "session_id", "observed_trade",
                "canonical_security_day", "trade_status", "pct_chg", "return_reference_consistent", "adjustflag",
                "qfq_log_scale", "qfq_segment_start_session", "qfq_history_multiplier", "qfq_return_1d", "qfq_status",
                *[f for f in RAW_FIELDS if f != "qfq_log_scale"])
KEYS = ("instrument_id", "security_id", "trade_date", "available_date", "session_id", "observed_trade",
        "canonical_security_day", "qfq_segment_start_session")


def reconstruct_chain(frame):
    sessions = frame.session_id.to_numpy()
    same = frame.security_id.eq(frame.security_id.shift()).to_numpy()
    observed = frame.observed_trade.to_numpy()
    continuous = same & (np.diff(sessions, prepend=-2) == 1)
    invalid = ~observed & frame.trade_status.ne(0).to_numpy()
    epoch = np.cumsum(~continuous | invalid)
    active = frame.loc[observed].copy()
    position = np.flatnonzero(observed)
    active["epoch"] = epoch[position]
    e = active.epoch.to_numpy()
    prev = active.close.shift().to_numpy()
    reference, close, pct = (active[name].to_numpy() for name in ("pre_close", "close", "pct_chg"))
    usable = np.isfinite(reference) & (reference > 0) & np.isfinite(pct)
    returns = close / np.where(usable, reference, np.nan) - 1
    corroborated = usable & (np.abs(100 * returns - pct) <= .05)
    linked = corroborated & (np.diff(e, prepend=-1) == 0)
    if not np.array_equal(active.qfq_status.eq("linked").to_numpy(), linked):
        raise ValueError("Stored daily links contradict raw references or session gaps")
    start = np.maximum.accumulate(np.where(~linked, np.arange(len(active)), 0))
    equal(active.qfq_segment_start_session.to_numpy(), sessions[position][start], "daily segment")
    multiplier = np.divide(reference, prev, out=np.full(len(active), np.nan), where=linked)
    equal(active.qfq_history_multiplier.to_numpy(), multiplier, "daily ratio", atol=1e-14, rtol=1e-13)
    equal(active.qfq_return_1d.to_numpy(), np.where(linked, returns, np.nan), "daily linked returns", atol=1e-13)
    logs = pd.Series(-np.log(np.where(linked, multiplier, 1.)))
    log_scale = logs.groupby(start, sort=False).cumsum().to_numpy()
    equal(active.qfq_log_scale.to_numpy(), log_scale, "daily cumulative scale", atol=2e-12)
    chained = close[linked] / prev[linked] * np.exp(np.diff(log_scale, prepend=0)[linked]) - 1
    equal(chained, returns[linked], "preservation of adjusted daily return", atol=2e-12, rtol=1e-12)
    stats = {"trade_rows": len(active), "links": int(linked.sum()), "price_scaling_links": int(np.sum(linked & (multiplier != 1))),
             "gap_resumptions": int((linked & (np.diff(sessions[position], prepend=-2) > 1)).sum()),
             "max_log_scale_error": float(np.max(np.abs(log_scale - active.qfq_log_scale))),
             "reference_missing": int((~usable).sum()), "reference_conflict": int((usable & ~corroborated).sum())}
    return active, stats


def benchmark(days):
    path = ROOT / "data/a_share_full/benchmark_indices.parquet"
    frame = pd.read_parquet(path, columns=["trade_date", "close", "pre_close", "pct_chg"],
                            filters=[("instrument_id", "=", "sh.000300"), ("trade_date", "<", str(END))])
    implied = frame.close / frame.pre_close.where(frame.pre_close.gt(0)) - 1
    usable = implied.gt(-1) & ((implied * 100 - frame.pct_chg).abs() <= .05)
    return pd.Series(implied.where(usable).to_numpy(), index=pd.to_datetime(frame.trade_date)).reindex(days).to_numpy()


def main():
    daily_manifest, pit_manifest, factor_manifest, panel_manifest = (load_json(p / "manifest.json") for p in (QFQ, PIT, FACTORS, RAW))
    if (daily_manifest["input_manifest_sha256"] != sha256_file(PIT / "manifest.json")
            or factor_manifest["qfq_manifest_sha256"] != sha256_file(QFQ / "manifest.json")
            or panel_manifest["upstream"]["factors"] != sha256_file(FACTORS / "manifest.json")):
        raise ValueError("Daily or factor provenance changed")
    if set(NAMES) != set(panel_manifest["factor_columns"]) or len(NAMES) != 61:
        raise ValueError("Missing factor formula coverage")
    days = calendar()
    raw_columns = [f for f in INPUT_FIELDS if not f.startswith("qfq_")]
    prices, offsets = {}, [0]
    for year in range(2006, LAST + 1):
        raw = table(QFQ, daily_manifest, year, INPUT_FIELDS)
        point_in_time = table(PIT, pit_manifest, year, raw_columns)
        if not raw.select(raw_columns).equals(point_in_time):
            raise ValueError(f"Adjustment stage altered raw market data in {year}")
        valid = raw["session_id"].to_numpy()
        eligible = valid + 1 < len(days)
        if (not np.array_equal(days[valid], raw["trade_date"].to_numpy())
                or not np.array_equal(days[valid[eligible] + 1], raw["available_date"].to_numpy()[eligible])):
            raise ValueError(f"Unexpected market calendar in {year}")
        if not pc.all(pc.equal(raw["adjustflag"], "3")).as_py():
            raise ValueError(f"Non-raw source prices in {year}")
        offsets.append(offsets[-1] + len(raw))
        prices[year] = raw
    combination = pd.concat([raw.to_pandas() for raw in prices.values()], ignore_index=True)
    canonical = combination.loc[combination.canonical_security_day].sort_values(["security_id", "session_id"])
    if canonical.duplicated(["security_id", "session_id"]).any():
        raise ValueError("Duplicate stable market keys")
    del combination
    active, chain = reconstruct_chain(canonical)
    del canonical
    print(f"Daily chain verified: {chain}", flush=True)
    expected = reconstruct(active, benchmark(days))
    restore = np.argsort(active.index.to_numpy())
    original = active.index.to_numpy()[restore]
    del active
    stats = {name: {"valid": 0, "missing": 0, "max_abs_error": 0., "bad": 0, "examples": []} for name in NAMES}
    rows = 0
    for year in range(2006, LAST + 1):
        fact = table(FACTORS, factor_manifest, year)
        if not fact.select(KEYS).equals(prices[year].select(KEYS)):
            raise ValueError(f"Factor day or identity mismatch: {year}")
        if year >= BEGIN:
            panel = table(RAW, panel_manifest, year, [*KEYS, *NAMES])
            if not fact.select([*KEYS, *NAMES]).filter(fact["canonical_security_day"]).equals(panel):
                raise ValueError(f"Research panel altered raw factors: {year}")
        left, right = offsets[year - 2006:year - 2006 + 2]
        i, j = np.searchsorted(original, [left, right])
        for name, stat in stats.items():
            want = np.full(right - left, np.nan)
            want[original[i:j] - left] = expected[name][restore[i:j]]
            got = fact[name].to_numpy()
            same = np.isclose(want, got, rtol=1e-6, atol=1e-8, equal_nan=True)
            both = np.isfinite(want) & np.isfinite(got)
            stat["max_abs_error"] = max(stat["max_abs_error"], float(np.max(np.abs(want[both] - got[both]), initial=0)))
            stat["valid"] += int(both.sum())
            stat["missing"] += int(np.isnan(want).sum())
            stat["bad"] += int((~same).sum())
            for k in np.flatnonzero(~same)[:max(0, 4 - len(stat["examples"]))]:
                stat["examples"].append({"security_id": fact["security_id"][int(k)].as_py(),
                                         "date": str(fact["trade_date"][int(k)].as_py()),
                                         "stored": None if np.isnan(got[k]) else float(got[k]),
                                         "expected": None if np.isnan(want[k]) else float(want[k])})
        rows += len(fact)
        print(f"Factor formulas verified: {year} {len(fact):,} rows", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    save_json(OUTPUT / "factors_and_adjustment.json", {"holdout_accessed": False, "rows": rows,
                                                     "adjustment": chain, "factors": stats})


if __name__ == "__main__":
    main()
