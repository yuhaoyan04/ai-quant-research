"""Causal covariance and a long-only allocation with an actual-holdings penalty."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from quant_research.experiment_registry import sha256_file


@dataclass(frozen=True)
class ReturnHistory:
    dates: np.ndarray
    securities: pd.Index
    returns: np.ndarray
    market: np.ndarray

    def covariance(self, signal: date, names: list[str]) -> np.ndarray:
        end = np.searchsorted(self.dates, np.datetime64(signal), side="right")
        if end < 60:
            raise ValueError("Portfolio risk requires 60 completed historical sessions")
        index = self.securities.get_indexer(names)
        actual = self.returns[end - 60:end, index].copy()
        actual[:, index < 0] = np.nan
        actual = np.where(np.isfinite(actual), actual, self.market[end - 60:end, None])
        actual -= actual.mean(axis=0)
        covariance = actual.T @ actual / 59
        # Shrink the sample covariance while retaining overlap and market co-movement.
        return 5 * (0.5 * covariance + np.diag(np.maximum(np.diag(covariance) * 0.5, 0.00005)))


def inverse_volatility_weights(history: ReturnHistory, signal: date, names: list[str], power: float, invested_fraction: float = 1) -> np.ndarray:
    """Capped inverse volatility using 60 completed daily returns and a 1% floor."""
    if not names:
        return np.empty(0)
    end = np.searchsorted(history.dates, np.datetime64(signal), side="right")
    if end < 60:
        raise ValueError("Inverse volatility requires 60 historical sessions")
    index = history.securities.get_indexer(names)
    returns = history.returns[end-60:end, index].copy()
    returns[:, index < 0] = np.nan
    returns = np.where(np.isfinite(returns), returns, history.market[end-60:end, None])
    sigma = np.maximum(returns.std(axis=0, ddof=1), 0.01)
    raw = sigma ** (-power)
    n = len(names)
    low, high = 0., 2. / raw.min()
    for _ in range(60):
        scale = (low+high)/2
        weights = np.clip(raw*scale, .5/n, 2./n)
        if weights.sum() > 1:
            high = scale
        else:
            low = scale
    if not np.isfinite(weights).all() or abs(weights.sum()-1) > 1e-10:
        raise ValueError("Invalid inverse volatility weights")
    if not 0 <= invested_fraction <= 1:
        raise ValueError("Invalid invested slot fraction")
    return weights * invested_fraction


@dataclass(frozen=True)
class CandidateScores:
    securities: pd.Index
    scores: np.ndarray

    def select(self, names: list[str], transform: str, unit_bps: float) -> np.ndarray:
        index = self.securities.get_indexer(names)
        if (index < 0).any():
            raise ValueError("Chosen security is missing its staged score")
        column = ("raw", "zscore", "rank").index(transform)
        scale = 1 if transform == "raw" else unit_bps / 10_000
        if transform == "rank":
            scale *= np.sqrt(3)
        return self.scores[index, column] * scale


def score_tilt(alpha: np.ndarray) -> np.ndarray:
    """Convert five-day scores into a bounded tilt around equal weights."""
    tilt = np.tanh((alpha - np.median(alpha)) / 0.01)
    return (1 + 0.25 * (tilt - tilt.mean())) / len(tilt)


@dataclass(frozen=True)
class WindowLiquidity:
    dates: np.ndarray
    securities: pd.Index
    median_amount: np.ndarray

    def amounts(self, signal: date, names: list[str]) -> np.ndarray:
        """Trailing median currency available as of the signal close."""
        row = np.searchsorted(self.dates, np.datetime64(signal), side="right") - 1
        columns = self.securities.get_indexer(names)
        capacity = np.zeros(len(names))
        if row >= 0:
            present = columns >= 0
            capacity[present] = self.median_amount[row, columns[present]]
        return capacity

    def weights(self, signal: date, names: list[str], budget: float, participation: float) -> np.ndarray:
        """Expected attainable turnover as a fraction of the sleeve budget."""
        return self.amounts(signal, names) * participation / budget


def window_liquidity(market: pd.DataFrame) -> WindowLiquidity:
    usable = market.trades_valid.eq(True) & np.isfinite(market.amount) & market.amount.ge(0)
    data = market[["trade_date", "security_id"]].assign(amount=market.amount.where(usable, 0))
    panel = data.pivot(index="trade_date", columns="security_id", values="amount").sort_index().fillna(0)
    median = panel.rolling(20, min_periods=10).median().fillna(0)
    return WindowLiquidity(median.index.to_numpy(dtype="datetime64[D]"), median.columns, median.to_numpy())


def read_return_history(root: Path, digest: dict, end: date) -> ReturnHistory:
    frames = []
    for year in range(2019, end.year + 1):
        part = f"daily/year={year}/data.parquet"
        path = root / part
        if sha256_file(path) != digest["partitions"][part]["sha256"]:
            raise ValueError(f"Changed return input: {part}")
        frames.append(pq.ParquetFile(path).read(columns=["trade_date", "security_id", "qfq_return_1d"])
                      .to_pandas(date_as_object=False))
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[rows.trade_date.le(pd.Timestamp(end))]
    panel = rows.pivot(index="trade_date", columns="security_id", values="qfq_return_1d").sort_index()
    values = panel.to_numpy().clip(-0.30, 0.30)
    market = np.nanmedian(values, axis=1)
    if not np.isfinite(market).all():
        raise ValueError("Missing market return for the historical covariance")
    return ReturnHistory(panel.index.to_numpy(dtype="datetime64[D]"), panel.columns, values, market)


def optimize_weights(alpha: np.ndarray, covariance: np.ndarray, passive_gradient: np.ndarray, previous: np.ndarray,
                     turnover_penalty: float, capacity: np.ndarray | None = None,
                     capacity_penalty: float = 0, max_equal_multiple: float = 2,
                     min_equal_multiple: float = .25) -> np.ndarray:
    """Minimize a quadratic plus absolute changes on a fully invested capped simplex."""
    n = len(alpha)
    lo, hi = min_equal_multiple / n, max_equal_multiple / n
    # The row-sum norm bounds the gradient Lipschitz constant.
    step = 1 / max(np.abs(covariance).sum(axis=1).max(), 0.001)
    linear = passive_gradient - alpha
    charge = step * turnover_penalty
    overflow_charge = step * capacity_penalty

    def objective(weights):
        change = np.abs(weights - previous)
        value = weights @ (0.5 * covariance @ weights + linear) + turnover_penalty * change.sum()
        if capacity is not None:
            value += capacity_penalty * np.maximum(change - capacity, 0).sum()
        return value

    def prox(v):
        total_charge = charge + overflow_charge
        lower, upper = (v - hi).min() - total_charge, (v - lo).max() + total_charge
        for _ in range(28):
            shift = (lower + upper) / 2
            delta = v - shift - previous
            distance = np.maximum(np.abs(delta) - charge, 0)
            if capacity is not None:
                distance = np.minimum(distance, capacity) + np.maximum(distance - capacity - overflow_charge, 0)
            weights = np.clip(previous + np.sign(delta) * distance, lo, hi)
            if weights.sum() > 1:
                lower = shift
            else:
                upper = shift
        return weights

    w = x = np.full(n, 1 / n)
    best = w
    best_objective = objective(w)
    for i in range(1, 101):
        updated = prox(x - step * (covariance @ x + linear))
        candidate = objective(updated)
        if candidate < best_objective:
            best, best_objective = updated, candidate
        if np.max(np.abs(w - updated)) < 1e-7:
            break
        x = updated + (i - 1) / (i + 2) * (updated - w)
        w = updated
    if not np.isfinite(best).all() or abs(best.sum() - 1) > 1e-6:
        raise ValueError("Invalid portfolio optimization output")
    return best
