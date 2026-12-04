"""Immutable raw-bar parent plus v48 daily adjustment map, with no stale QFQ fields."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from quant_research.research_review import digest


class AuditedMinuteView:
    def __init__(self, root, workspace):
        self.root = Path(root)
        self.workspace = Path(workspace)
        self.base = (
            self.workspace
            / "data/processed/a_share_research_20060104_20261125_v1/five_minute"
        )
        self.parent = json.loads((self.base / "manifest.json").read_text())

    def day(self, instrument, day):
        day = pd.Timestamp(day)
        if not pd.Timestamp("2006-01-01") <= day < pd.Timestamp("2025-01-01"):
            raise ValueError("Research-only minute view")
        raw_columns = [
            "security_id",
            "instrument_id",
            "trade_date",
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "shares",
            "amount",
            "quote_valid",
            "trades_valid",
        ]
        restored = pd.read_parquet(
            self.root / "restored_raw_bars.parquet",
            columns=raw_columns,
            filters=[("instrument_id", "=", instrument), ("trade_date", "=", day)],
        )
        bse = self.root / "bse_raw_bars.parquet"
        if instrument.startswith("bj.") and bse.exists():
            bars = pd.read_parquet(
                bse,
                columns=raw_columns,
                filters=[("instrument_id", "=", instrument), ("trade_date", "=", day)],
            )
        elif len(restored):
            bars = restored
        else:
            index = pd.read_parquet(
                self.base / "security_days.parquet",
                columns=["instrument_id", "trade_date", "bar_partition"],
                filters=[("instrument_id", "=", instrument), ("trade_date", "=", day)],
            )
            if len(index) != 1:
                raise KeyError("Minute day is missing or ambiguous")
            path = (
                self.base
                / self.parent["bar_partitions"][str(int(index.bar_partition.iloc[0]))][
                    "path"
                ]
            )
            assert (
                digest(path)
                == self.parent["bar_partitions"][str(int(index.bar_partition.iloc[0]))][
                    "sha256"
                ]
            ), "Raw minute parent changed"
            bars = pd.read_parquet(
                path,
                columns=raw_columns,
                filters=[("instrument_id", "=", instrument), ("trade_date", "=", day)],
            )
        scale = pd.read_parquet(
            self.root / "history.parquet",
            columns=[
                "instrument_id",
                "trade_date",
                "qfq_multiplier",
                "qfq_segment_start_session",
            ],
            filters=[("instrument_id", "=", instrument), ("trade_date", "=", day)],
        )
        if len(scale) != 1 or not np.isfinite(scale.qfq_multiplier.iloc[0]):
            raise ValueError("No verified connected price segment")
        q = float(scale.qfq_multiplier.iloc[0])
        segment = scale.qfq_segment_start_session.iloc[0]
        bars = bars.sort_values("timestamp").copy()
        vwap = bars.amount / bars.shares.where(bars.shares.gt(0))
        active = bars.amount.gt(0) & bars.shares.gt(0)
        bars["trades_valid"] &= ~active | (
            np.isfinite(vwap)
            & vwap.ge(bars.low - 0.010001)
            & vwap.le(bars.high + 0.010001)
        )
        bars["qfq_multiplier"] = q
        bars["qfq_segment_start_session"] = segment
        for name in ["open", "high", "low", "close"]:
            bars["qfq_" + name] = bars[name] * q
        contiguous = bars.timestamp.diff().eq(pd.Timedelta(minutes=5))
        bars["return_5m"] = (bars.qfq_close / bars.qfq_close.shift() - 1).where(
            contiguous & bars.quote_valid & bars.quote_valid.shift().eq(True)
        )
        bars["execution_qfq_vwap"] = (bars.amount / bars.shares * q).where(
            bars.quote_valid & bars.trades_valid & bars.amount.gt(0) & bars.shares.gt(0)
        )
        return bars
