"""Render price-adjustment comparisons from the saved daily data and factor snapshot."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SERIES = (
    ("close", "原始收盘价", "#526176", "-"),
    ("vendor_qfq", "直接前复权（供应商因子）", "#9a560c", (0, (2, 3))),
    ("research_qfq", "研究序列（滚动前复权）", "#087b79", "-"),
)


@dataclass(frozen=True)
class Example:
    code: str
    title: str
    start: str
    end: str
    events: tuple[str, ...]
    file: str


EXAMPLES = (
    Example("sh.600519", "贵州茅台｜现金分红除息窗口", "2024-06-07", "2024-07-02",
            ("2024-06-19",), "moutai_cash_dividend.png"),
    Example("sh.601318", "中国平安｜转增股本与现金分红窗口", "2015-07-13", "2015-08-07",
            ("2015-07-27",), "ping_an_share_conversion.png"),
    Example("sh.600519", "贵州茅台｜全年两次除息的累计影响", "2024-01-02", "2024-12-31",
            ("2024-06-19", "2024-12-20"), "moutai_yearly_adjustment.png"),
)


def load_prices(example: Example) -> pd.DataFrame:
    start, end = date.fromisoformat(example.start), date.fromisoformat(example.end)
    base = f"daily/year={start.year}/data.parquet"
    raw = pq.read_table(DATA / "a_share_full" / base, columns=["trade_date", "close", "adjustflag"],
                        filters=[("instrument_id", "=", example.code), ("trade_date", ">=", example.start),
                                 ("trade_date", "<=", example.end)]).to_pandas()
    rolling = pq.read_table(DATA / "processed/daily_qfq_rebuilt_v1" / base,
                            columns=["trade_date", "close", "pre_close", "qfq_log_scale", "qfq_segment_start_session"],
                            filters=[("instrument_id", "=", example.code), ("trade_date", ">=", start),
                                     ("trade_date", "<=", end), ("observed_trade", "=", True),
                                     ("canonical_security_day", "=", True)]).to_pandas().sort_values("trade_date")
    raw["trade_date"] = pd.to_datetime(raw["trade_date"]).dt.date
    prices = rolling.merge(raw, on="trade_date", suffixes=("", "_raw"), validate="one_to_one", how="left")
    if (prices.empty or prices["qfq_segment_start_session"].nunique() != 1
            or not prices["close"].eq(prices["close_raw"]).all()
            or not prices["adjustflag"].astype(str).eq("3").all()):
        raise ValueError(f"Expected continuous observations matched to unadjusted prices: {example.code}")

    snapshot = pq.read_table(DATA / "a_share_full/adjustment_events.parquet",
                             columns=["effective_date", "forward_adjustment_factor"],
                             filters=[("instrument_id", "=", example.code)]).to_pandas().sort_values("effective_date")
    dates = prices["trade_date"].to_numpy(dtype="datetime64[D]")
    effective = snapshot["effective_date"].to_numpy(dtype="datetime64[D]")
    indices = np.searchsorted(effective, dates, side="right") - 1
    if np.any(indices < 0) or np.any(np.diff(effective) <= np.timedelta64(0, "D")):
        raise ValueError(f"Missing baseline or duplicate effective dates: {example.code}")
    factor = snapshot["forward_adjustment_factor"].to_numpy()[indices]
    if not np.all(np.isfinite(factor) & (factor > 0)):
        raise ValueError(f"Invalid vendor factor: {example.code}")
    prices["vendor_qfq"] = prices["close"] * (factor / factor[-1])
    scale = prices["qfq_log_scale"]
    prices["research_qfq"] = prices["close"] * np.exp(scale - scale.iloc[-1])
    return prices.set_index("trade_date")


def draw(example: Example, prices: pd.DataFrame, output: Path) -> None:
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.8, 6.6), height_ratios=(2.8, 1.5))
    fig.subplots_adjust(left=0.101, right=0.955, top=0.794, bottom=0.10, hspace=0.56)
    fig.text(0.101, 0.958, example.title, ha="left", va="top", fontsize=20, color="#142939")
    ticker = example.code[-6:]
    fig.text(0.101, 0.893, f"{ticker}   {example.start} 至 {example.end}   ｜   统一锚点 {prices.index[-1]:%Y-%m-%d}",
             ha="left", va="top", fontsize=10, color="#526176")

    for axis in (top, bottom):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#cbd6de")
        axis.tick_params(length=0, pad=6, labelsize=10, colors="#47576a")
        axis.grid(axis="y", color="#e2e9ef", linewidth=0.7)
        axis.set_axisbelow(True)

    x = np.arange(len(prices))
    event_dates = [date.fromisoformat(value) for value in example.events]
    for day in event_dates:
        event = prices.index.get_loc(day)
        top.axvline(event, color="#9aa8b6", linewidth=1, alpha=0.8, zorder=1)
        top.text(event, 1.015, f"{day:%m-%d} 除权除息", transform=top.get_xaxis_transform(),
                 fontsize=9, ha="center", va="bottom", color="#526176")

    handles = []
    for col, label, color, style in SERIES:
        line, = top.plot(x, prices[col], color=color, label=label, linestyle=style,
                         linewidth=2.4 if col == "research_qfq" else 1.55,
                         zorder=4 if col == "vendor_qfq" else 3)
        handles.append(line)
    fig.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(0.093, 0.866),
               frameon=False, fontsize=10, handlelength=2.8, columnspacing=1.7)
    positions = np.linspace(0, len(prices) - 1, 7).round().astype(int)
    top.set_xticks(positions, [prices.index[index].strftime("%m-%d") for index in positions])
    top.set_ylabel("收盘价（元）", color="#47576a", labelpad=10)

    fields = [col for col, *_ in SERIES]
    moves = (100 * prices[fields].pct_change()).loc[event_dates]
    max_diff_bp = 1e4 * (prices["vendor_qfq"] / prices["research_qfq"] - 1).abs().max()
    bottom.set_title("除权除息日收益", loc="left", fontsize=12, color="#142939", pad=9)
    bottom.set_title(f"两条复权线最大相对价差 {max_diff_bp:.4f} bp", loc="right",
                     fontsize=10, color="#526176", pad=9)
    centers = np.arange(len(event_dates))
    width = 0.22
    for i, (col, _, color, _) in enumerate(SERIES):
        bars = bottom.bar(centers + (i - 1) * width, moves[col], width=width * 0.88, color=color, alpha=0.94)
        bottom.bar_label(bars, labels=[f"{v:+.4f}%" for v in moves[col]], padding=4,
                         fontsize=9, color="#263a4a")
    bottom.axhline(0, color="#a6b3bf", linewidth=0.8)
    bottom.margins(y=0.25)
    bottom.set_xticks(centers, [day.strftime("%m-%d") for day in event_dates])
    bottom.set_xlim(-0.55, len(centers) - 0.45)
    bottom.set_ylabel("收益（%）", color="#47576a", labelpad=10)
    fig.savefig(output / example.file, dpi=165, facecolor="white")
    plt.close(fig)
    print(f"{example.file}: {len(prices)} prices, max adjusted-price difference {max_diff_bp:.6f} bp")
    print(moves.round(6).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Chinese font file, such as NotoSansCJKsc-Regular.otf")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    if args.font:
        font_manager.fontManager.addfont(args.font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "DejaVu Sans"]
    args.output.mkdir(parents=True, exist_ok=True)
    for example in EXAMPLES:
        draw(example, load_prices(example), args.output)


if __name__ == "__main__":
    main()
