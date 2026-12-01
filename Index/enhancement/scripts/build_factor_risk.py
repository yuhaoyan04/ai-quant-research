"""Build daily point-in-time A-share factor risk for index research."""

from __future__ import annotations

import argparse
import json
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


from index_paths import ENHANCEMENT as PROJECT, WORKSPACE
STOCKS = WORKSPACE / "A-Share" / "data/processed"
STYLE_SOURCES = {"size": "log_float_mcap", "value": "book_to_price_mrq", "momentum": "momentum_20d"}
STYLE_VARIANTS = {"base": STYLE_SOURCES, "size_only": {"size": "log_float_mcap"},
                  "with_beta": {**STYLE_SOURCES, "beta": "market_beta_60d"}}
STYLES = list(STYLE_SOURCES)
INDUSTRIES = [*"ABCDEFGHIJKLMNOPQRS", "LEGACY_SOCIAL_SERVICES", "UNKNOWN"]
FACTORS = ["market", *(f"industry_{name}" for name in INDUSTRIES), *STYLES]
TRADING_YEAR = 252


def stock_days(factors, quotes, style_sources=STYLE_SOURCES):
    keys = ["trade_date", "security_id"]
    common_filter = [("exchange", "in", ["sh", "sz"]), ("canonical_security_day", "=", True)]
    for path in sorted(factors.glob("daily/year=*/data.parquet")):
        x = pd.read_parquet(path, columns=[*keys, "available_date", "instrument_id", "industry_broad_code",
                                          "float_mcap_est", "is_st", *style_sources.values()], filters=common_filter)
        y = pd.read_parquet(quotes / path.relative_to(factors), columns=[*keys, "industry_snapshot_date",
                            "observed_trade", "qfq_return_1d", "qfq_status"], filters=common_filter)
        daily = x.merge(y, on=keys, validate="one_to_one", how="outer", indicator=True)
        if not daily["_merge"].eq("both").all():
            raise ValueError(f"Style and quote keys differ in {path.parent.name}")
        known = daily.loc[daily["industry_snapshot_date"].notna()]
        future = known["industry_snapshot_date"].gt(known["trade_date"])
        if future.any() or not daily["available_date"].gt(daily["trade_date"]).all():
            raise ValueError(f"Invalid reference or availability dates in {path.parent.name}")
        valid_return = daily["observed_trade"] & daily["qfq_status"].eq("linked")
        daily["qfq_return_1d"] = daily["qfq_return_1d"].where(valid_return & daily["qfq_return_1d"].gt(-1))
        yield from daily.drop(columns="_merge").groupby("trade_date", sort=True)


def exposures(prior, risk_date, style_sources=STYLE_SOURCES):
    frame = prior.loc[prior["available_date"].eq(risk_date)].copy().set_index("security_id", verify_integrity=True)
    industry = frame["industry_broad_code"].fillna("UNKNOWN")
    groups = pd.Categorical(industry, categories=INDUSTRIES).codes.astype(int)
    if (groups < 0).any():
        raise ValueError(f"Unrecognized historical industry on {risk_date}")
    x = frame[list(style_sources.values())].to_numpy(dtype=float)
    valid = np.isfinite(x)
    if "value" in style_sources:
        value_idx = list(style_sources).index("value")
        valid[:, value_idx] &= x[:, value_idx] > 0
    values = np.zeros_like(x)
    for j, col in enumerate(x.T):
        usable = valid[:, j]
        if usable.sum() < 3:
            continue
        clipped = np.clip(col[usable], *np.quantile(col[usable], [0.01, 0.99]))
        spread = clipped.std()
        if spread > 0:
            values[usable, j] = (clipped - clipped.mean()) / spread
    return frame, groups, values, valid


def fit_cross_section(returns, groups, values, valid_style, caps, non_st):
    observed = np.isfinite(returns)
    eligible = observed & np.isfinite(caps) & (caps > 0) & non_st
    if eligible.sum() < 100 or (valid_style[eligible].sum(axis=0) < 50).any():
        return None
    weight = np.sqrt(caps[eligible])
    weight /= weight.sum()
    k = len(INDUSTRIES)
    y, x, sector = returns[eligible], values[eligible], groups[eligible]
    mass = np.bincount(sector, weights=weight, minlength=k)
    denominator = np.where(mass > 0, mass, 1.0)
    average_y = np.bincount(sector, weights=y * weight, minlength=k) / denominator
    average_x = np.column_stack([np.bincount(sector, weights=col * weight, minlength=k) / denominator
                                 for col in x.T])
    scale = np.sqrt(weight)
    style, _, rank, _ = np.linalg.lstsq((x - average_x[sector]) * scale[:, None],
                                        (y - average_y[sector]) * scale, rcond=None)
    if rank != values.shape[1]:
        return None
    intercepts = average_y - average_x @ style
    market = mass @ intercepts
    industry = np.where(mass > 0, intercepts - market, 0.0)
    implied = market + industry[groups] + values @ style
    residual = returns - implied
    baseline = weight @ np.square(y - weight @ y)
    r_squared = 1 - (weight @ np.square(residual[eligible])) / baseline if baseline > 0 else np.nan
    return np.r_[market, industry, style], residual, eligible, mass > 0, r_squared


class FactorCovariance:
    def __init__(self, half_life, count=len(FACTORS)):
        self.decay = 2 ** (-1 / half_life)
        self.count = 0
        self.mass = self.mass_squared = 0.0
        self.first = np.zeros(count)
        self.second = np.zeros((count, count))

    def update(self, values):
        self.mass *= self.decay
        self.mass_squared *= self.decay ** 2
        self.first *= self.decay
        self.second *= self.decay
        if values is not None:
            self.count += 1
            self.mass += 1
            self.mass_squared += 1
            self.first += values
            self.second += np.outer(values, values)

    def covariance(self):
        return ((self.second - np.outer(self.first, self.first) / self.mass)
                / (self.mass - self.mass_squared / self.mass))


class SpecificRisk:
    def __init__(self, half_life, ids):
        self.decay = 2 ** (-1 / half_life)
        self.ids = ids
        self.mass, self.mass_squared, self.first, self.second = np.zeros((4, len(ids)))
        self.count = np.zeros(len(ids), dtype=int)

    def update(self, ids, residuals):
        self.mass *= self.decay
        self.mass_squared *= self.decay ** 2
        self.first *= self.decay
        self.second *= self.decay
        i = self.ids.get_indexer(ids)
        if (i < 0).any():
            raise ValueError("Unknown security in risk state")
        self.mass[i] += 1
        self.mass_squared[i] += 1
        self.first[i] += residuals
        self.second[i] += residuals ** 2
        self.count[i] += 1

    def estimate(self, ids, groups, min_obs):
        i = self.ids.get_indexer(ids)
        if (i < 0).any():
            raise ValueError("Unknown security in risk snapshot")
        mass, squares = self.mass[i], self.mass_squared[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            effective = mass ** 2 / squares
            variance = (self.second[i] - self.first[i] ** 2 / mass) / (mass - squares / mass)
        usable = (self.count[i] >= min_obs) & (effective >= min_obs / 2) & (mass >= 1) & (variance > 0)
        result = np.where(usable, variance, np.nan)
        sources = np.full(len(i), "unavailable", dtype="U16")
        sources[usable] = "stock_residuals"
        if usable.any():
            market_prior = np.median(variance[usable])
            result[~usable] = market_prior
            sources[~usable] = "market_median"
            for group in np.unique(groups[~usable]):
                peers = usable & (groups == group)
                if peers.sum() >= 5:
                    fill = ~usable & (groups == group)
                    result[fill] = np.median(variance[peers])
                    sources[fill] = "industry_median"
        return result, sources, self.count[i]


def write_daily(root, date, rows, writers):
    year, kind = date[:4], root.name
    key = (kind, year)
    table = pa.Table.from_pandas(rows, preserve_index=False)
    if key not in writers:
        root.mkdir(exist_ok=True)
        for previous in [item for item in writers if item[0] == kind]:
            writers.pop(previous).close()
        writers[key] = pq.ParquetWriter(root / f"{year}.parquet", table.schema, compression="zstd")
    writers[key].write_table(table)


def build(args):
    styles = STYLE_VARIANTS[args.styles]
    factor_names = FACTORS[:-len(STYLES)] + list(styles)
    ids = pd.Index(sorted(set(chain.from_iterable(pd.read_parquet(path, columns=["security_id"])["security_id"].dropna().unique()
                    for path in args.factors.glob("daily/year=*/data.parquet")))))
    forecasts = {h: FactorCovariance(h, len(factor_names)) for h in dict.fromkeys([60, args.factor_half_life, 252])}
    specific = SpecificRisk(args.specific_half_life, ids)
    factor_rows, risks, risk_dates, diagnostics = [], [], [], []
    writers = {}
    args.output.mkdir(parents=True)

    def process(date, previous, current):
        frame, groups, values, valid = exposures(previous, date, styles)
        if len(frame) == 0:
            raise ValueError(f"No prior-day exposure input for {date}")
        risk_date = str(date)
        if min(s.count for s in forecasts.values()) >= args.min_factor_days:
            d, source, n_obs = specific.estimate(frame.index, groups, args.min_specific_days)
            risk = pd.DataFrame(values, columns=list(styles)).assign(
                risk_date=risk_date, exposure_date=str(previous["trade_date"].iat[0]),
                instrument_id=frame["instrument_id"].to_numpy(), security_id=frame.index.to_numpy(),
                industry=np.asarray(INDUSTRIES)[groups],
                specific_variance_daily=d, specific_volatility_annual=np.sqrt(TRADING_YEAR * d),
                specific_source=source, residual_observations=n_obs,
            )
            for j, style in enumerate(styles):
                risk[f"{style}_observed"] = valid[:, j]
            write_daily(args.output / "stock_risk", risk_date, risk, writers)
            risks.append(np.stack([s.covariance() for s in forecasts.values()]))
            risk_dates.append(risk_date)
        if current is None:
            return
        y = current.set_index("security_id")["qfq_return_1d"].reindex(frame.index).to_numpy(dtype=float)
        model = fit_cross_section(y, groups, values, valid, frame["float_mcap_est"].to_numpy(dtype=float),
                                  frame["is_st"].eq(0).to_numpy())
        if model is None:
            for estimator in forecasts.values():
                estimator.update(None)
            specific.update(frame.index[:0], np.empty(0))
            diagnostics.append({"trade_date": risk_date, "fit_rows": 0})
            return
        factors, residuals, fit_rows, industries, r_squared = model
        factor_rows.append({"trade_date": risk_date, **dict(zip(factor_names, factors, strict=True))})
        diagnostics.append({"trade_date": risk_date, "fit_rows": int(fit_rows.sum()), "r_squared": r_squared,
                            "industry_count": int(industries.sum()), "residual_rows": int(np.isfinite(residuals).sum()),
                            **{f"{name}_observed_share": valid[fit_rows, j].mean() for j, name in enumerate(styles)}})
        available = np.isfinite(residuals)
        ids = frame.index[available]
        write_daily(args.output / "realized_residuals", risk_date, pd.DataFrame({
            "trade_date": risk_date, "security_id": ids, "instrument_id": frame.loc[ids, "instrument_id"].to_numpy(),
            "residual_return": residuals[available], "used_in_fit": fit_rows[available],
        }), writers)
        # The return on risk_date updates forecasts for the following session.
        for estimator in forecasts.values():
            estimator.update(factors)
        specific.update(ids, residuals[available])

    previous, last_date = None, None
    try:
        for date, current in stock_days(args.factors, args.quotes, styles):
            if last_date and date.year != last_date.year:
                print(f"Completed {last_date.year} through {last_date}", flush=True)
            if previous is not None:
                process(date, previous, current)
            previous, last_date = current, date
        if previous is None:
            raise ValueError("No Shanghai/Shenzhen stock inputs")
        next_dates = previous["available_date"].unique()
        if len(next_dates) != 1:
            raise ValueError("Latest exposures have inconsistent availability dates")
        process(next_dates[0], previous, None)
    finally:
        for writer in writers.values():
            writer.close()
    pd.DataFrame(factor_rows).to_csv(args.output / "factor_returns.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(args.output / "fit_diagnostics.csv", index=False)
    np.savez_compressed(args.output / "factor_covariances.npz", risk_dates=risk_dates, factors=factor_names,
                        half_lives=list(forecasts), covariance_daily=np.stack(risks))
    receipt = {"universe": "all canonical Shanghai/Shenzhen A shares",
               "inputs": {"factors": str(args.factors), "quotes": str(args.quotes)},
               "regression": "sqrt-float-cap weighted least squares with weighted-zero industry returns",
               "styles": styles, "style_variant": args.styles, "first_factor_return": factor_rows[0]["trade_date"],
               "last_factor_return": factor_rows[-1]["trade_date"], "first_risk_date": risk_dates[0],
               "last_risk_date": risk_dates[-1], "forecast_sessions": len(risk_dates),
               "factor_half_life": args.factor_half_life, "specific_half_life": args.specific_half_life,
               "min_factor_days": args.min_factor_days, "min_specific_days": args.min_specific_days,
               "covariance_units": "daily decimal-return variance", "annualization_sessions": TRADING_YEAR}
    (args.output / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=Path, default=STOCKS / "daily_factors_amount_verified_v1")
    parser.add_argument("--quotes", type=Path, default=STOCKS / "daily_qfq_amount_verified_v1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--styles", choices=STYLE_VARIANTS, default="base")
    parser.add_argument("--factor-half-life", type=int, default=120)
    parser.add_argument("--specific-half-life", type=int, default=120)
    parser.add_argument("--min-factor-days", type=int, default=120)
    parser.add_argument("--min-specific-days", type=int, default=40)
    args = parser.parse_args()
    if min(args.factor_half_life, args.specific_half_life) < 1 or min(args.min_factor_days, args.min_specific_days) < 2:
        parser.error("Half-lives must be positive and warm-up periods must be at least two sessions")
    build(args)


if __name__ == "__main__":
    main()
