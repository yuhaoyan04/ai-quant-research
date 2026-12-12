"""Build the corrected 2010–2024 price-index panel from archived public responses."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from benchmark_review_v79 import price_returns
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256

CSI_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000852&startDate=20101201&endDate=20120131"
EM_URL = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.000852&klt=101&fqt=0"
          "&beg=20101201&end=20120131&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61")
CODES = ["sh.000300", "sh.000905", "sh.000852"]
FIELDS = ["open", "high", "low", "close"]
LAUNCH = "2014-10-17"


def checked_source(official_path, eastmoney_path, sessions):
    official = pd.DataFrame(json.loads(official_path.read_text())["data"])
    require(official.indexCode.eq("000852").all(), "Unexpected official index")
    official["trade_date"] = pd.to_datetime(official.tradeDate, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    official = official.set_index("trade_date").sort_index()[FIELDS]
    em = json.loads(eastmoney_path.read_text())["data"]
    require(em["code"] == "000852" and str(em["market"]) == "1", "Unexpected corroborating index")
    eastmoney = pd.DataFrame([row.split(",")[:5] for row in em["klines"]],
                             columns=["trade_date", "open", "close", "high", "low"])
    eastmoney = eastmoney.set_index("trade_date").sort_index()[FIELDS].astype(float)
    expected = list(sessions[sessions.between("2010-12-01", "2012-01-31")])
    require(list(official.index) == expected and list(eastmoney.index) == expected,
            "Source disagrees with session calendar")
    require(np.isfinite(official).all().all() and official.gt(0).all().all(), "Invalid official OHLC")
    require((official.high >= official.max(axis=1)).all() and (official.low <= official.min(axis=1)).all(),
            "Invalid official high/low")
    require(official.eq(eastmoney).all().all(), "Public sources disagree at reported price precision")
    return official


def repair(official_path, eastmoney_path, output):
    lake = ROOT / "data/a_share_full"
    original = lake / "benchmark_indices.parquet"
    calendar = pd.read_parquet(lake / "calendar.parquet",
                               filters=[("cal_date", ">=", "2010-01-01"), ("cal_date", "<", "2025-01-01")])
    calendar = calendar.sort_values("cal_date")
    require(list(calendar.cal_date) == list(pd.date_range("2010-01-01", "2025-01-01", inclusive="left").strftime("%Y-%m-%d"))
            and calendar.is_open.isin(["0", "1"]).all(), "Invalid research calendar")
    sessions = calendar.loc[calendar.is_open.eq("1"), "cal_date"]
    base = pd.read_parquet(original, columns=["trade_date", "instrument_id", *FIELDS, "pre_close"],
                           filters=[("trade_date", ">=", "2010-01-01"), ("trade_date", "<", "2025-01-01"),
                                    ("instrument_id", "in", CODES)])
    valid, old_returns = price_returns(base, sessions, CODES)
    missing = valid.index[~valid["sh.000852"]]
    require(len(missing) == 243 and missing.str.startswith("2011-").all(), "Unexpected repair scope")
    require(not base.loc[base.instrument_id.eq("sh.000852"), "trade_date"].isin(missing).any(),
            "Existing observations must be reconciled before replacement")

    official = checked_source(official_path, eastmoney_path, sessions)
    overlap = base.loc[base.instrument_id.eq("sh.000852")].set_index("trade_date").join(
        official.add_suffix("_official"), how="inner")
    max_error = max(float((overlap[name] - overlap[f"{name}_official"]).abs().max()) for name in FIELDS)
    require(len(overlap) == 39 and max_error <= .005001, "Frozen and official prices disagree")
    prior_close = official.close.shift()
    boundary = overlap.join(prior_close.rename("source_prior_close")).dropna(subset=["source_prior_close"])
    boundary_error = float((boundary.pre_close - boundary.source_prior_close).abs().max())
    require(boundary_error <= .005001, "Prior-close mismatch around gap or overlapping source dates")
    added = official.loc[missing].assign(pre_close=prior_close.loc[missing]).reset_index()
    added["instrument_id"] = "sh.000852"
    base["source"] = "frozen_benchmark"
    added["source"] = "csindex_official"
    corrected = pd.concat([base, added], ignore_index=True).sort_values(["instrument_id", "trade_date"])
    corrected["pre_publication_backcast"] = corrected.instrument_id.eq("sh.000852") & corrected.trade_date.lt(LAUNCH)
    present, returns = price_returns(corrected, sessions, CODES)
    require(present.all().all() and returns.iloc[1:].notna().all().all(), "Incomplete corrected benchmark")
    require(returns.loc["2020":].equals(old_returns.loc["2020":]), "Research test-window benchmark changed")
    corrected["price_return"] = corrected.set_index(["trade_date", "instrument_id"]).index.map(
        returns.stack(future_stack=True))

    output.mkdir(parents=True, exist_ok=False)
    corrected.to_parquet(output / "benchmark_indices.parquet", index=False)
    shutil.copyfile(official_path, output / "csindex_response.json")
    shutil.copyfile(eastmoney_path, output / "eastmoney_response.json")
    receipt = dict(status="PASS", first_session=sessions.iloc[0], last_session=sessions.iloc[-1],
                   sessions=len(sessions), indices=CODES, missing_before=len(missing), missing_after=0,
                   first_added=missing.min(), last_added=missing.max(), corroborated_days=len(official),
                   existing_overlap_days=len(overlap), max_existing_ohlc_difference=max_error,
                   max_overlap_previous_close_difference=boundary_error,
                   paired_defined_returns=int(returns[["sh.000300", "sh.000852"]].notna().all(axis=1).sum()),
                   attribution_returns_2020_2024_unchanged=True, csi1000_publication_date=LAUNCH,
                   official_source=CSI_URL, corroborating_source=EM_URL,
                   original_sha256=sha256(original), calendar_sha256=sha256(lake / "calendar.parquet"),
                   code_sha256=sha256(__file__), files={path.name: sha256(path) for path in output.iterdir()})
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--eastmoney", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(repair(args.official, args.eastmoney, args.output), indent=2))
