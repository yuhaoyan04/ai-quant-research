"""Calibrate factor risk on dated, fixed CSI 1000 baskets without trading."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import INDUSTRIES, PROJECT, STOCKS, SpecificRisk, TRADING_YEAR
from export_factor_covariance import BASELINE, HISTORICAL_INPUTS, loadings, read_stock_risk


DEFAULT_F = "ewma120"
DEFAULT_D = "ewma120"
MODELS = {"base": "csi1000-factor-v1", "size_only": "csi1000-factor-size_only-v2",
          "with_beta": "csi1000-factor-with_beta-v2"}
F_NAMES = [DEFAULT_F, "ewma20", "ewma60", "ewma252", "ewma120_tail252", "ewma120_tail504",
           "uniform252", "uniform756", "corr_shrink15", "fast_vol20_corr120", "fast_vol40_corr252"]
D_NAMES = [DEFAULT_D, "ewma40", "ewma60", "ewma252", "ewma60_peer25", "ewma120_peer25"]
HORIZON = 20
VALIDATION_START = "2021-01-01"
TEST_START = "2024-01-01"


def quote_matrix(root):
    frames = []
    for path in sorted(root.glob("daily/year=*/data.parquet")):
        if path.parent.name < "year=2013":
            continue
        frame = pd.read_parquet(path, columns=["trade_date", "security_id", "qfq_status", "qfq_return_1d", "trade_status"],
                                filters=[("exchange", "in", ["sh", "sz"]), ("canonical_security_day", "=", True)])
        frame["trade_date"] = frame["trade_date"].astype(str)
        frame["qfq_return_1d"] = frame["qfq_return_1d"].where(frame["qfq_status"].eq("linked"))
        no_trade = frame["qfq_status"].eq("no_trade") & frame["trade_status"].eq(0)
        frame.loc[no_trade, "qfq_return_1d"] = 0.0
        frames.append(frame.pivot(index="trade_date", columns="security_id", values="qfq_return_1d"))
    return pd.concat(frames).sort_index()


def weighted_covariance(history, half_life=None, window=None):
    block = history[-window:] if window else history
    ages = np.arange(len(block) - 1, -1, -1)
    valid = np.isfinite(block).all(axis=1)
    weights = np.ones(len(block)) if half_life is None else 2.0 ** (-ages / half_life)
    return np.cov(block[valid], rowvar=False, aweights=weights[valid])


def regime_covariance(short, long):
    vol = np.sqrt(np.maximum(short.diagonal(), 0))
    long_vol = np.sqrt(np.maximum(long.diagonal(), 0))
    ratio = np.divide(vol, long_vol, out=np.zeros_like(vol), where=long_vol > 0)
    return long * np.outer(ratio, ratio)


def factor_forecasts(returns, dates):
    return_by_date = returns.to_numpy(dtype=float)
    forecasts = {}
    for date in dates:
        history = return_by_date[:returns.index.searchsorted(date)]
        slow = weighted_covariance(history, 120)
        slow252 = weighted_covariance(history, 252)
        quick = weighted_covariance(history, 20)
        forecasts[date] = dict(zip(F_NAMES, [slow, quick, weighted_covariance(history, 60), slow252,
            weighted_covariance(history, 120, 252), weighted_covariance(history, 120, 504),
            weighted_covariance(history, window=252), weighted_covariance(history, window=756),
            0.85 * slow + 0.15 * np.diag(slow.diagonal()), regime_covariance(quick, slow),
            regime_covariance(weighted_covariance(history, 40), slow252)], strict=True))
    return forecasts


def peer_variance(rows, variance):
    size_band = (rows["size"].rank(method="average", pct=True) * 5).apply(np.ceil)
    values = pd.Series(variance, index=rows.index)
    sector = values.groupby(rows["industry"]).transform("median")
    peer = values.groupby([rows["industry"], size_band]).transform("median")
    return peer.fillna(sector).fillna(values.median()).to_numpy()


def risk_inputs(path, dates, alias, *, research_end=None):
    with np.load(path / "factor_covariances.npz") as archive:
        names = list(archive["factors"])
        calendar = list(archive["risk_dates"])
    if not set(dates).issubset(calendar):
        raise ValueError(f"Missing risk dates in {path}")
    rows = {date: read_stock_risk(path, date, alias) for date in dates}
    ids = pd.Index(sorted(set().union(*(set(frame["security_id"]) for frame in rows.values()))))
    estimators = {h: SpecificRisk(h, ids) for h in (40, 60, 252)}
    diagnostics = pd.read_csv(path / "fit_diagnostics.csv", usecols=["trade_date", "fit_rows"])
    full_days = pd.Index(diagnostics["trade_date"])
    if research_end is not None:
        if max(dates) > research_end or not full_days.is_monotonic_increasing:
            raise ValueError("The dated risk input exceeds the research window or lacks an ordered calendar")
        full_days = full_days[full_days <= research_end]
        fitted = diagnostics.loc[diagnostics.trade_date.le(research_end) & diagnostics.fit_rows.gt(0), "trade_date"]
        raw_factors = pd.read_csv(path / "factor_returns.csv", nrows=len(fitted))
        if raw_factors.trade_date.tolist() != fitted.tolist():
            raise ValueError("Factor returns and dated fit diagnostics disagree")
    else:
        raw_factors = pd.read_csv(path / "factor_returns.csv")
    full_days = full_days.append(pd.Index([max(dates)])).drop_duplicates().sort_values()
    f = raw_factors.set_index("trade_date")[names].reindex(full_days)
    f_by_date = factor_forecasts(f, dates)
    d_by_date = {}
    for year, sessions in pd.Series(full_days, index=full_days).groupby(full_days.str[:4]):
        file = path / "realized_residuals" / f"{year}.parquet"
        filters = [("trade_date", "<=", research_end)] if research_end is not None else None
        trades = pd.read_parquet(file, columns=["trade_date", "security_id", "residual_return"], filters=filters)
        daily = iter(trades.loc[trades["security_id"].isin(ids)].groupby("trade_date", sort=True))
        pending = next(daily, None)
        for date in sessions:
            if date in rows:
                stocks = rows[date]
                d120 = stocks["specific_variance_daily"].to_numpy()
                group = pd.Categorical(stocks["industry"], categories=INDUSTRIES).codes
                estimates = {h: state.estimate(stocks["security_id"], group, 40)[0] for h, state in estimators.items()}
                d60 = estimates[60]
                d_by_date[date] = dict(zip(D_NAMES, [d120, estimates[40], d60, estimates[252],
                    0.75 * d60 + 0.25 * peer_variance(stocks, d60),
                    0.75 * d120 + 0.25 * peer_variance(stocks, d120)], strict=True))
            if pending is not None and pending[0] == date:
                index, residuals = pending[1]["security_id"], pending[1]["residual_return"].to_numpy()
                pending = next(daily, None)
            else:
                index, residuals = ids[:0], np.empty(0)
            for state in estimators.values():
                state.update(index, residuals)
    return names, rows, f_by_date, d_by_date


def active_books(benchmark, exposures, beta, date):
    scores = {name: exposures[name].to_numpy() for name in ("size", "value", "momentum")}
    scores["beta"] = beta.to_numpy()
    for industry in ("C", "I", "J"):
        scores[f"industry_{industry}"] = exposures["industry"].eq(industry).to_numpy(dtype=float)
    rng = np.random.default_rng(int(date.replace("-", "")))
    for j in range(4):
        scores[f"diversified_{j+1}"] = rng.normal(size=len(benchmark))
    active = []
    for score in scores.values():
        weights = benchmark * (score - benchmark @ score)
        scale = np.abs(weights).sum()
        if scale > 1e-12:
            active.append(weights * (0.20 / scale))
    return np.column_stack(active)


def build_cases(weights, quote, base_rows, beta_rows):
    cases, exclusions = {}, []
    for date, roster in weights.groupby("next_session", sort=True):
        begin = quote.index.get_loc(date)
        horizon = quote.iloc[begin:begin + HORIZON]
        if len(horizon) < HORIZON:
            exclusions.append((date, "incomplete_future_window"))
            continue
        split = ("test" if date >= TEST_START else "validation" if date >= VALIDATION_START else "development")
        if ((date < VALIDATION_START <= horizon.index[-1]) or (date < TEST_START <= horizon.index[-1])):
            exclusions.append((date, "crosses_sample_boundary"))
            continue
        lookup = base_rows[date].loc[roster["instrument_id"]]
        ids = lookup["security_id"]
        future = horizon.reindex(columns=ids).to_numpy()
        history = quote.iloc[begin - 120:begin].reindex(columns=ids).to_numpy()
        weights_fixed = roster["benchmark_weight"].to_numpy()
        beta = beta_rows[date].loc[roster["instrument_id"], "beta"]
        active = active_books(weights_fixed, lookup, beta, date)
        valid = np.isfinite(future).all(axis=0)
        realized_stock = np.full(len(valid), np.nan)
        realized_stock[valid] = future[:, valid].var(axis=0, ddof=1)
        realized_active = ((future @ active).var(axis=0, ddof=1)
                           if valid.all() else np.full(active.shape[1], np.nan))
        if not valid.all():
            exclusions.append((date, "active_window_missing_unverified_returns"))
        cases[date] = (roster["instrument_id"], active, history, realized_stock, realized_active, split)
    return cases, pd.DataFrame(exclusions, columns=["risk_date", "reason"])


def error_sample(forecast, realized):
    valid = (realized > 0) & np.isfinite(realized)
    r, p = realized[valid], forecast[valid]
    if not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Nonpositive forecast in a scored observation")
    ratio = r / p
    return (len(p), np.mean(ratio - np.log(ratio) - 1) if len(p) else np.nan,
            p.sum(), r.sum(), np.abs(np.sqrt(p * TRADING_YEAR) - np.sqrt(r * TRADING_YEAR)).sum())


def direct_shrinkage(history, active):
    count = np.isfinite(history).sum(axis=0)
    means = np.divide(np.nansum(history, axis=0), count, out=np.zeros(len(count)), where=count > 0)
    centered = np.nan_to_num(history - means) / np.sqrt(np.maximum(count - 1, 1))
    diagonal = np.square(centered).sum(axis=0)
    if (diagonal <= 0).any():
        direct = diagonal[diagonal > 0]
        diagonal[diagonal <= 0] = np.median(direct)
    variance = 0.5 * np.square(centered @ active).sum(axis=0) + 0.5 * diagonal @ (active ** 2)
    return diagonal, variance


def score(path, model, risk_data, cases):
    names, rows, fs, ds = risk_data
    records = []
    for date in cases:
        ids, active, history, rv_stock, rv_active, split = cases[date]
        selected = rows[date].index.get_indexer(ids)
        if (selected < 0).any():
            raise ValueError(f"Unmatched stock at {date} for {path.name}")
        b = loadings(rows[date].iloc[selected], names)
        x = b.T @ active

        def save(f, d, stock, book):
            for kind, errors in (("stock", error_sample(stock, rv_stock)), ("active", error_sample(book, rv_active))):
                records.append((date, split, model, f, d, kind, *errors))

        for f_key, F in fs[date].items():
            stock_common = np.einsum("ij,ij->i", b @ F, b)
            active_common = np.einsum("ij,ij->j", x, F @ x)
            for d_key, full in ds[date].items():
                d = full[selected]
                save(f_key, d_key, stock_common + d, active_common + d @ (active ** 2))
        if model == "base":
            save("stock_sample120_diag50", "direct", *direct_shrinkage(history, active))
    return records


def summarize(daily):
    keys = ["split", "model", "F", "D", "target"]
    summary = (daily.loc[daily["observations"].gt(0)].groupby(keys, sort=False)
               .agg(months=("risk_date", "size"), observations=("observations", "sum"), qlike=("qlike", "mean"),
                    variance_predicted_sum=("forecast_sum", "sum"), variance_realized_sum=("realized_sum", "sum"),
                    mae_sum=("mae_sum", "sum")).reset_index())
    summary["volatility_mae_annual"] = summary["mae_sum"] / summary["observations"]
    summary["variance_forecast_to_realized"] = summary["variance_predicted_sum"] / summary["variance_realized_sum"]
    return summary.drop(columns=["variance_predicted_sum", "variance_realized_sum", "mae_sum"])


def select(summary):
    v = summary.loc[summary["split"].eq("validation")].pivot(index=["model", "F", "D"], columns="target", values="qlike")
    baseline = ("base", DEFAULT_F, DEFAULT_D)
    loss = v.div(v.loc[baseline]).mean(axis=1)
    f = min(F_NAMES, key=lambda k: loss.loc[("base", k, DEFAULT_D)])
    d = min(D_NAMES, key=lambda k: loss.loc[("base", f, k)])
    model = min(MODELS, key=lambda k: loss.loc[(k, f, d)])
    return [baseline, ("base", f, DEFAULT_D), ("base", f, d), (model, f, d)], loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=PROJECT / "data/risk")
    parser.add_argument("--quotes", type=Path, default=STOCKS / "daily_qfq_amount_verified_v1")
    parser.add_argument("--weights", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    weights = pd.read_parquet(args.weights)
    dates = sorted(weights["next_session"].unique())
    alias = json.loads(HISTORICAL_INPUTS.read_text())["historical_price_code_mapping"]
    quote = quote_matrix(args.quotes)
    base = risk_inputs(args.models / MODELS["base"], dates, alias)
    beta = risk_inputs(args.models / MODELS["with_beta"], dates, alias)
    cases, exclusions = build_cases(weights, quote, base[1], beta[1])
    print(f"Prepared {len(cases)} forward risk windows", flush=True)
    selections = {"base": base, "with_beta": beta}
    records = []
    for model, directory in MODELS.items():
        path = args.models / directory
        raw = selections.get(model) or risk_inputs(path, dates, alias)
        records.extend(score(path, model, raw, cases))
        print(f"Scored {model}", flush=True)
    columns = ["risk_date", "split", "model", "F", "D", "target", "observations", "qlike", "forecast_sum", "realized_sum", "mae_sum"]
    daily = pd.DataFrame(records, columns=columns)
    daily.to_parquet(args.output / "paired_losses.parquet", index=False)
    exclusions.to_csv(args.output / "excluded_windows.csv", index=False)
    summary = summarize(daily)
    summary.to_csv(args.output / "candidate_metrics.csv", index=False)
    stages, losses = select(summary)
    final = [dict(zip(["model", "F", "D"], case, strict=True)) | {"validation_score": losses.loc[case]} for case in stages]
    (args.output / "selection.json").write_text(json.dumps({"horizon": HORIZON, "validation_start": VALIDATION_START,
        "test_start": TEST_START, "stages": final}, indent=2) + "\n", encoding="utf-8")
    stages_frame = pd.DataFrame(final).assign(stage=["baseline", "choose_F", "choose_D", "choose_factors"])
    stage_results = stages_frame.merge(summary, on=["model", "F", "D"])
    stage_results.to_csv(args.output / "stage_metrics.csv", index=False)
    print(stage_results.loc[stage_results["split"].isin(["validation", "test"])].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
