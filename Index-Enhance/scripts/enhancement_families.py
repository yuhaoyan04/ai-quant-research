"""Build comparable active weights for signal, sleeve-allocation and defensive strategies."""

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor

from research_csi1000_optimizer import ranked
from sweep_index_enhancement import MAX_SHARE, SIGNALS, clip_active


FEATURES = {
    **SIGNALS,
    "cash_yield": ("net_cashflow_yield_ttm", 1),
    "cash_margin": ("net_cashflow_margin_proxy", 1),
    "sales_yield": ("sales_yield_ttm", 1),
    "overnight_reversal": ("reversal_overnight_1d", 1),
    "intraday_reversal": ("reversal_intraday_1d", 1),
    "turnover_shock": ("turnover_surprise_20d", -1),
    "price_quality": ("momentum_quality_60d", 1),
    "downside": ("downside_volatility_60d", -1),
}
SIGNAL_RULES = (
    "size_smaller", "cash_quality", "overnight_reversal", "liquidity_shock",
    "residual_momentum", "residual_reversal", "sector_rotation", "elastic_net",
    "random_forest", "neural_net", "model_average", "tail_weights", "equal_active",
    "liquidity_budget", "stock_risk_weighted", "active_pca_neutral",
)
SLEEVE_RULES = (
    "sleeve_equal", "factor_momentum", "bayesian_views", "sleeve_min_variance",
    "sleeve_risk_parity", "sleeve_max_diversification", "sleeve_mean_cvar",
    "sleeve_robust", "volatility_scaled",
)
CATALOG = {
    "B0": (None, "linear"), "F1": ("mix", "original"),
    **{name: (name, "prepared_match_f1") for name in SIGNAL_RULES + SLEEVE_RULES},
}
SLEEVES = (
    ("earnings", "book", "sales_yield"),
    ("quality", "margin", "cash_margin"),
    ("momentum", "momentum120", "price_quality"),
    ("reversal5", "overnight_reversal", "intraday_reversal"),
    ("low_residual_risk", "low_max_return", "downside"),
    ("liquidity", "turnover_shock"),
)
N_SLEEVES = len(SLEEVES)


def model_set(labels):
    x, y, used = [], [], []
    for _, end, scores, future in labels:
        good = np.isfinite(future)
        if good.sum() >= 500:
            x.append(scores[good])
            y.append(ranked(pd.Series(future[good])))
            used.append(end)
    if len(used) < 50:
        raise ValueError("At least 50 completed training cross sections are required")
    x, y = np.concatenate(x), np.concatenate(y)
    estimators = {
        "elastic_net": ElasticNet(alpha=.003, l1_ratio=.5),
        "random_forest": RandomForestRegressor(n_estimators=80, max_depth=6, min_samples_leaf=100, max_features=.6,
                                               random_state=852, n_jobs=4),
        "neural_net": MLPRegressor(hidden_layer_sizes=(16,), alpha=1, max_iter=100, early_stopping=False,
                                   random_state=852),
    }
    return {name: model.fit(x, y) for name, model in estimators.items()}, len(used), used[-1]


def active_weights(score, benchmark, group=None, intensity=None):
    n = len(benchmark)
    group = np.zeros(n) if group is None else group
    intensity = benchmark if intensity is None else intensity
    centered = score.copy()
    for g in np.unique(group):
        mask = group == g
        if intensity[mask].sum() > 0:
            centered[mask] -= np.average(score[mask], weights=intensity[mask])
    proposed = intensity * centered
    share = np.abs(proposed).sum() / 2
    if share > 0:
        proposed *= MAX_SHARE / share
    return clip_active(proposed, benchmark, group)


def sleeve_positions(x, benchmark, groups):
    features = dict(zip(FEATURES, x.T, strict=True))
    return np.column_stack([
        active_weights(np.mean([features[k] for k in keys], axis=0), benchmark, groups) for keys in SLEEVES
    ])


def prior_scenarios(prices, sessions, date, asset_ids, days=126):
    stop = sessions.get_loc(date)
    history = sessions[max(0, stop - days):stop]
    rows = []
    for day in history:
        quote = prices[day].set_index("security_id").reindex(asset_ids)
        linked = quote["qfq_return_1d"].where(quote["qfq_status"].eq("linked"))
        marks = linked.mask(quote["qfq_status"].eq("no_trade") & quote["trade_status"].eq(0), 0)
        rows.append(marks.to_numpy())
    return np.asarray(rows)


def shortfall_weights(scenarios, alpha, equal):
    n, k = scenarios.shape
    # Optimize empirical mean minus 90% conditional value-at-risk of daily active loss.
    objective = np.r_[-alpha, .25, np.full(n, .25 / (.10 * n))]
    bounds = [(0, .45)] * k + [(None, None)] + [(0, None)] * n
    result = linprog(objective, A_ub=np.column_stack((-scenarios, -np.ones(n), -np.eye(n))), b_ub=np.zeros(n),
                     A_eq=np.r_[np.ones(k), np.zeros(n + 1)][None, :], b_eq=[1], bounds=bounds, method="highs")
    return result.x[:k] if result.success else equal


def sleeve_allocations(scenarios, trailing_returns):
    k = scenarios.shape[1]
    equal = np.full(k, 1 / k)
    covariance = np.cov(scenarios, rowvar=False)
    variances = np.diag(covariance).clip(.0001)
    covariance = .8 * covariance + .2 * np.diag(variances)
    std = np.sqrt(variances)
    mean = trailing_returns.mean(axis=0) if len(trailing_returns) else np.zeros(k)
    stderr = trailing_returns.std(axis=0, ddof=1) / np.sqrt(len(trailing_returns)) if len(trailing_returns) > 2 else std
    stderr = np.maximum(stderr, std / np.sqrt(126))
    momentum = 1 + .5 * ranked(pd.Series(mean))
    momentum /= momentum.sum()
    omega = np.diag(stderr ** 2)
    prior = covariance / 12
    posterior = prior @ np.linalg.solve(prior + omega, mean)
    view = 1 + .5 * ranked(pd.Series(posterior))
    view /= view.sum()

    def constrained(objective):
        result = minimize(objective, equal, bounds=[(0, .45)] * k, method="SLSQP",
                          constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                          options={"ftol": 1e-9, "maxiter": 100})
        return result.x if result.success else equal

    def variance(w):
        return w @ covariance @ w

    risk_scale = covariance / variances.mean()

    def risk_budget(w):
        return .5 * w @ risk_scale @ w - np.log(w).mean()

    result = minimize(risk_budget, equal, method="L-BFGS-B", bounds=[(.0001, None)] * k)
    parity = result.x / result.x.sum() if result.success else equal
    return {
        "sleeve_equal": equal,
        "factor_momentum": momentum,
        "bayesian_views": view,
        "sleeve_min_variance": constrained(variance),
        "sleeve_risk_parity": parity,
        "sleeve_max_diversification": constrained(lambda w: np.sqrt(variance(w)) / (w @ std)),
        "sleeve_mean_cvar": shortfall_weights(scenarios, mean, equal),
        "sleeve_robust": constrained(lambda w: .25 * np.sqrt(variance(w)) + np.linalg.norm(stderr * w) - w @ mean),
    }


def exposures_capped(active, industry, beta):
    """Scale to the same industry and beta limits used for the original F1 target."""
    industry_gap = np.abs(industry.T @ active).max()
    beta_gap = abs(beta @ active)
    amount = max(1., industry_gap / .02, beta_gap / .05)
    return np.asarray(active) / amount


def build_targets(records, labels, prices, sessions, models, start):
    targets = {}
    label_by_date = {date: (end, future) for date, end, _, future in labels}
    completed_sleeves = []
    for date, _, rows, x, industry, beta, adv, _, _ in records:
        b = rows["benchmark_weight"].to_numpy()
        groups = industry.argmax(axis=1)
        legs = sleeve_positions(x, b, groups)
        if date in label_by_date:
            label_end, future = label_by_date[date]
            if np.isfinite(future).mean() >= .8:
                completed_sleeves.append((label_end, np.nan_to_num(future) @ legs * 10000 / 20))
        if date < start:
            continue
        returns = prior_scenarios(prices, sessions, date, rows.index)
        if len(returns) < 126:
            raise ValueError(f"Expected 126 lagged sessions at {date}")
        histories = [v for end, v in completed_sleeves if end < date][-12:]
        available = np.isfinite(returns)
        stock_returns = np.nan_to_num(returns)
        market = stock_returns @ b
        residual = np.where(available, stock_returns - market[:, None] * beta, 0)
        enough = available[:-21].sum(axis=0) >= 80
        residual_trend = ranked(pd.Series(residual[:-21].sum(axis=0)).where(enough))
        immediate = available[-5:].sum(axis=0) >= 4
        residual_reversal = ranked(pd.Series(-residual[-5:].sum(axis=0)).where(immediate))
        s = dict(zip(FEATURES, x.T, strict=True))
        mix = base_scores(x, industry, beta, None)["mix"]
        scores = {
            "size_smaller": -s["size"], "cash_quality": (s["cash_yield"] + s["cash_margin"] + s["quality"]) / 3,
            "overnight_reversal": s["overnight_reversal"],
            "liquidity_shock": (s["liquidity"] + s["turnover_shock"]) / 2,
            "residual_momentum": residual_trend, "residual_reversal": residual_reversal,
            **{name: ranked(pd.Series(model.predict(x))) for name, model in models.items()},
        }
        scores["model_average"] = np.mean([scores[n] for n in models], axis=0)
        targets[date] = {name: active_weights(score, b, groups) for name, score in scores.items()}
        w = targets[date]
        group_mass = np.bincount(groups, weights=b, minlength=industry.shape[1])
        group_momentum = np.divide(np.bincount(groups, weights=b * s["momentum"], minlength=industry.shape[1]),
                                   group_mass, out=np.zeros_like(group_mass), where=group_mass > 0)
        w["sector_rotation"] = active_weights(group_momentum[groups], b)
        r = ranked(pd.Series(mix))
        w["tail_weights"] = active_weights(np.sign(r) * np.maximum(np.abs(r) - .6, 0), b, groups)
        w["equal_active"] = active_weights(mix, b, groups, intensity=np.ones(len(b)))
        positive_adv = adv[adv > 0]
        if not len(positive_adv):
            raise ValueError(f"No liquidity data at {date}")
        liquidity = np.sqrt(adv / np.median(positive_adv)).clip(.25, 2)
        w["liquidity_budget"] = active_weights(mix, b, groups, intensity=b * liquidity)
        specific_sd = np.sqrt(rows["specific_variance_daily"].to_numpy().clip(1e-8))
        w["stock_risk_weighted"] = active_weights(mix, b, groups, intensity=b / specific_sd)
        centered = stock_returns - stock_returns.mean(axis=0)
        # Obtain the dominant stock return direction from a small 126-day Gram matrix.
        _, eigenvectors = np.linalg.eigh(centered @ centered.T)
        loadings = centered.T @ eigenvectors[:, -3:]
        design = np.column_stack((industry, loadings))
        unexplained = mix - design @ np.linalg.lstsq(design, mix, rcond=None)[0]
        w["active_pca_neutral"] = active_weights(unexplained, b, groups)
        scenarios = stock_returns @ legs * 10000
        w.update({name: legs @ c for name, c in sleeve_allocations(scenarios, np.asarray(histories)).items()})
        trailing = market[-21:].std()
        vol_scale = np.clip(market.std() / max(trailing, .0001), .25, 1)
        w["volatility_scaled"] = active_weights(mix, b, groups) * vol_scale
        for name, active in w.items():
            w[name] = exposures_capped(active, industry, beta)
    return targets


def base_scores(x, industry, beta, fit):
    features = dict(zip(FEATURES, x.T, strict=True))
    return {"mix": (features["earnings"] + features["quality"] + features["momentum"]) / 3}
