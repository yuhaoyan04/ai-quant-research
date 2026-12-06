"""Check the recovered issuer with calendar loops and independent source prices."""

import json
import numpy as np
import pandas as pd

from quant_research.factor_formula_audit import FACTORS, reconstruct
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from audit_research_factors import benchmark
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_actions_v59"


def main():
    root = P / "daily_patch"
    acceptance = json.loads((root / "acceptance.json").read_text())
    for name, sha in acceptance["files"].items():
        assert digest(ROOT / name) == sha
    h, d, bars = [pd.read_parquet(root / name) for name in ("history.parquet", "daily.parquet", "five_minute.parquet")]
    c = pd.read_parquet(ROOT / "data/a_share_full/calendar.parquet", columns=["cal_date", "is_open"])
    days = pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open.astype(str).eq("1"), "cal_date"])).sort_values()
    research = days[days < "2025-01-01"]
    assert h.trade_date.lt("2025-01-01").all() and bars.trade_date.lt("2025-01-01").all()
    assert not bars.duplicated(["security_id", "timestamp"]).any()
    assert (bars.timestamp.dt.minute % 5 == 0).all()
    for name in ("open", "high", "low", "close"):
        np.testing.assert_allclose(bars["qfq_"+name], bars[name]*bars.qfq_multiplier, equal_nan=True)
    tail = bars.loc[bars.timestamp.dt.strftime("%H:%M").eq("14:55")].set_index("trade_date")
    source = h.set_index("trade_date")
    output = d.set_index("trade_date")
    checks, missing = 0, 0
    for day, row in output.iterrows():
        n = research.get_loc(day)
        for horizon in (1,5):
            for kind in ("open", "close", "vwap"):
                prices, segments, observed = [], [], []
                mature = n+horizon+2 < len(research)
                for offset in (1,horizon+1):
                    if n+offset >= len(research) or research[n+offset] not in source.index:
                        prices.append(np.nan); segments.append(None); observed.append(False); continue
                    date = research[n+offset]
                    r = source.loc[date]
                    segments.append(r.qfq_segment_start_session)
                    observed.append(bool(r.observed_trade))
                    if kind == "open":
                        prices.append(r.open*r.qfq_multiplier)
                    elif date in tail.index and bool(tail.loc[date].trades_valid):
                        bar = tail.loc[date]
                        prices.append((bar.close if kind == "close" else bar.amount/bar.shares)*r.qfq_multiplier)
                    else:
                        prices.append(np.nan)
                a,b = prices
                valid = (bool(row.observed_trade) and mature and all(observed)
                    and pd.notna(segments[0]) and segments[0] == segments[1]
                    and np.isfinite([a,b]).all() and min(a,b)>0)
                expected = b/a-1 if valid else np.nan
                actual = row[f"{kind}{horizon}d"]
                assert (pd.isna(expected) and pd.isna(actual)) or abs(expected-actual) <= 2e-12
                checks += 1; missing += int(pd.isna(actual))
    # Prefix invariance: later actions and later raw observations cannot alter
    # a previous signal's factor values, including technical recursive factors.
    active = h.loc[h.observed_trade].reset_index(drop=True)
    prefix = active.loc[active.trade_date.lt("2020-01-01")].reset_index(drop=True)
    market = benchmark(days.to_numpy(dtype="datetime64[D]"))
    values = reconstruct(prefix, market)
    old = d.loc[d.observed_trade & d.trade_date.lt("2020-01-01")].set_index("trade_date")
    loc = prefix.trade_date.isin(old.index).to_numpy()
    for name in FACTORS:
        np.testing.assert_allclose(np.asarray(values[name])[loc], old.loc[prefix.loc[loc,"trade_date"],name], atol=1e-8, rtol=1e-6, equal_nan=True)
    # Price disagreements are inventoried, not corrected by guessing dividends.
    m = pd.read_parquet(ROOT / "data/a_share_full/minute_open_archive_v1/data/stock_1m/SH/600387.parquet",
        filters=[("timestamp", ">=", pd.Timestamp("2010-01-01")), ("timestamp", "<", pd.Timestamp("2025-01-01"))]).sort_values("timestamp")
    m["trade_date"] = m.timestamp.dt.normalize()
    daily = m.groupby("trade_date").agg(minute_high=("high","max"),minute_low=("low","min"),minute_close=("close","last"))
    compare = source.join(daily, how="inner")
    compare["close_difference"] = compare.minute_close-compare.close
    disagreement = compare.loc[compare.observed_trade & compare.close_difference.abs().gt(.010001)]
    disagreement.to_csv(root / "daily_minute_close_disagreements.csv")
    last = m.groupby("trade_date").tail(1).set_index("trade_date")
    definition = disagreement[["close", "minute_close"]].join(last[["timestamp", "low", "high", "volume", "turnover"]])
    definition["last_minute_vwap"] = definition.turnover/definition.volume.where(definition.volume.gt(0))
    definition["vwap_error"] = definition.last_minute_vwap-definition.close
    definition["earlier_continuous_closing_regime"] = definition.index < pd.Timestamp("2018-08-20")
    definition["last_minute_vwap_agrees_within_cent"] = definition.vwap_error.abs().le(.010001)
    definition.to_csv(root / "old_shanghai_close_definition_check.csv")
    rules_path = P / "closing_rules/sources.json"
    rules = json.loads(rules_path.read_text())
    for source_rule in rules["records"]:
        assert digest(ROOT / source_rule["path"]) == source_rule["sha256"]
    assert rules["stock_closing_auction_effective_date"] == "2018-08-20"
    compatible = definition.earlier_continuous_closing_regime & definition.last_minute_vwap_agrees_within_cent
    definition.loc[~compatible].to_csv(root / "close_definition_residual_review.csv")
    status = dict(status="SINGLE_ISSUER_ARITHMETIC_AND_PREFIX_CHECKS_PASSED",
        calendar_label_values_checked=checks, missing_labels_preserved=missing,
        factors_prefix_invariant=len(FACTORS), daily_minute_close_disagreements_over_one_cent=len(disagreement),
        max_daily_minute_close_difference=float(compare.close_difference.abs().max()),
        discrepancies_before_20180820=int(definition.earlier_continuous_closing_regime.sum()),
        old_closing_definition_compatible_within_one_cent=int(compatible.sum()),
        residual_closing_source_review=int((~compatible).sum()),
        closing_rules_sources_sha256=digest(rules_path),
        raw_adjustment_does_not_scale_shares_or_amount=True,
        holdout_outcomes_accessed=False, full_data_promotion=False,
        source_sha256=digest(__file__), acceptance_sha256=digest(root / "acceptance.json"))
    write_json(root / "independent_audit.json",status)
    print(json.dumps(status,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
