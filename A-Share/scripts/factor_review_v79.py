"""Check that appending future stock and index rows never changes an earlier factor."""
import json

import numpy as np
import pandas as pd
import yaml

from quant_research.factor_formula_audit import RAW, reconstruct
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require


def audit():
    lake = ROOT / "data/a_share_full"
    calendar = pd.read_parquet(lake / "calendar.parquet", filters=[("cal_date", "<", "2025-01-01"), ("is_open", "=", "1")])
    dates = pd.to_datetime(calendar.cal_date.sort_values())
    index = pd.read_parquet(lake / "benchmark_indices.parquet", columns=["trade_date", "close", "pre_close"],
                            filters=[("instrument_id", "=", "sh.000300"), ("trade_date", "<", "2025-01-01")])
    index = index.set_index(pd.to_datetime(index.trade_date))
    market = (index.close / index.pre_close - 1).reindex(dates).to_numpy()
    names = yaml.safe_load((ROOT / "config/final_factor_columns_v32.yaml").read_text())["factor_columns"]
    path = ROOT / "data/processed/a_share_audited_research_v60/history.parquet"
    records = []
    for code in ["sh.600519", "sz.000018", "sh.600387"]:
        fields = ["security_id", "session_id", "trade_date", "qfq_segment_start_session", *RAW]
        frame = pd.read_parquet(path, columns=fields, filters=[("instrument_id", "=", code), ("observed_trade", "=", True)])
        require(not frame.empty and frame.trade_date.max() < pd.Timestamp("2025-01-01"), "Invalid research history")
        frame = frame.sort_values(["security_id", "session_id"]).reset_index(drop=True)
        full = reconstruct(frame, market)
        require(set(full) == set(names), "Unexpected factor schema")
        for year in (2012, 2015, 2018):
            prefix = frame.loc[frame.trade_date.lt(pd.Timestamp(year + 1, 1, 1))]
            require(252 < len(prefix) < len(frame), "Fixture lacks warmup or future rows")
            earlier = reconstruct(prefix, market[:int(prefix.session_id.max()) + 1])
            for name in names:
                np.testing.assert_allclose(earlier[name], full[name][:len(prefix)], rtol=1e-11, atol=1e-12,
                                           equal_nan=True, err_msg=f"{code} {year} {name}")
            records.append(dict(code=code, through=year, compared_cells=len(prefix) * len(names)))
    return dict(factors=len(names), checks=records, compared_cells=sum(r["compared_cells"] for r in records))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
