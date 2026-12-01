"""Point-in-time selection and portfolio construction for A-share style pools."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from index_build.replication import review_universe
from index_build.sources import digest

POOLS = ('size', 'momentum', 'size_momentum')
METHODS = ('cap', 'equal', 'price', 'optimized')
OPTIMIZERS = ('optimized', 'max_return')
FACTOR_COLUMNS = ['security_id', 'trade_date', 'available_date', 'momentum_60d', 'momentum_120d',
                  'momentum_252d_skip21d', 'industry_broad_code']


def enabled_methods(cfg):
    return (*METHODS, 'max_return') if 'max_return_volatility_ratio' in cfg else METHODS


def enabled_pools(cfg):
    return ('size', 'momentum') if cfg.get('pool_scope') == 'independent' else POOLS


def quarterly_schedule(sessions, start, end):
    quarters = pd.Series(sessions, index=sessions).groupby(sessions.to_period('Q')).last()
    pairs = []
    for signal in quarters:
        position = sessions.get_loc(signal) + 1
        if position < len(sessions) and start <= sessions[position] <= end:
            pairs.append((signal, sessions[position]))
    if not pairs or pairs[0][1] != start:
        raise ValueError('start must be the first trading session of a quarter')
    return pairs


def load_factors(root, dates, stock_hash):
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    if manifest['version'] != 'daily_factors_v5' or manifest['qfq_manifest_sha256'] != stock_hash:
        raise ValueError('Factor panel must match the selected upstream adjusted price dataset')
    tables = []
    for year in sorted({d.year for d in dates}):
        relative = f'daily/year={year}/data.parquet'
        if relative not in manifest['partitions']:
            raise ValueError(f'Missing factor partition {relative}')
        tables.append(pd.read_parquet(root / relative, columns=FACTOR_COLUMNS, filters=[
            ('trade_date', 'in', [d.date() for d in dates if d.year == year]),
            ('canonical_security_day', '=', True), ('observed_trade', '=', True),
        ]))
    factors = pd.concat(tables, ignore_index=True)
    for name in ('trade_date', 'available_date'):
        factors[name] = pd.to_datetime(factors[name])
    if factors.duplicated(['trade_date', 'security_id']).any():
        raise ValueError('Duplicate factor keys on signal dates')
    return factors, digest(manifest_path)


def attach_returns(market):
    previous = market.groupby('security_id', sort=False)['mark'].shift()
    observed = market['observed_trade'].eq(True)
    reference = market['pre_close'].where(observed & market['return_reference_consistent'].eq(True))
    verified = market['qfq_return_1d'].fillna(market['quote'] / reference - 1)
    suspended = ~observed & market['trade_status'].eq(0)
    market['risk_valid'] = verified.notna() | suspended
    fallback = (market['quote'] / previous - 1).where(observed)
    market['stock_return'] = verified.fillna(fallback).fillna(0.0)
    market['unverified'] = ~market['risk_valid']
    market['tradeable'] = observed & market['quote'].gt(0)
    return market


def select_pools(market, factors, sessions, schedule, cfg):
    independent = cfg.get('pool_scope') == 'independent'
    first_trade = market.loc[market['observed_trade']].groupby('security_id')['trade_date'].min()
    factor_groups = {date: frame.set_index('security_id') for date, frame in factors.groupby('trade_date')}
    holdings, audit = [], []
    days = market.set_index('trade_date', drop=False)
    for signal, effective in schedule:
        ranking = review_universe(market, first_trade, signal, effective, 12, require_size=not independent)
        today = days.loc[signal].set_index('security_id')
        listed = ranking['first_trade'].lt(signal - pd.DateOffset(years=1)) & ranking['exchange'].isin(['sh', 'sz'])
        ranking = ranking.loc[listed & ranking['is_st'].eq(0)]
        signal_rows = today.reindex(ranking.index)
        ranking = ranking.loc[signal_rows['tradeable'].eq(True) & signal_rows['available_date'].le(effective)]
        has_size = ranking['size_observations'].ge(5) & ranking['avg_size'].gt(0)
        ranking['market_size_rank'] = ranking['avg_size'].where(has_size).rank(method='first', ascending=False).astype('Int64')
        band = ranking.loc[ranking['market_size_rank'].between(cfg['universe_rank_min'], cfg['universe_rank_max'])]
        signal_factors = factor_groups[signal]
        signal_factors = signal_factors.loc[signal_factors['available_date'].le(effective)]
        risk_days = sessions[sessions <= signal][-cfg['risk_sessions']:]
        if len(risk_days) != cfg['risk_sessions']:
            raise ValueError(f'Incomplete risk lookback for {signal.date()}')
        recent = days.loc[risk_days[0]:signal]
        verified = recent.loc[recent['available_date'].le(effective)].groupby('security_id')['risk_valid'].sum()
        scopes = [('size', band), ('momentum', ranking)] if independent else [('shared', band)]
        for scope_name, scope in scopes:
            # Preserve the legacy tie-break for replay, and use security IDs for independent liquidity ties.
            ordered = scope.sort_index() if independent else scope
            liquid = ordered.sort_values('avg_amount', ascending=False, kind='stable').head(int(len(scope) * cfg['liquidity_fraction']))
            cols = FACTOR_COLUMNS[3:]
            uses_momentum = scope_name != 'size'
            candidates = liquid.join(signal_factors[cols], how='inner' if uses_momentum else 'left')
            if uses_momentum:
                candidates = candidates.loc[np.isfinite(candidates[cols[:-1]]).all(axis=1) & candidates['momentum_60d'].gt(-1)]
            coverage = verified.reindex(candidates.index).ge(len(risk_days) * cfg['min_risk_coverage'])
            candidates = candidates.loc[coverage].copy()
            candidates['signal_close'] = today.loc[candidates.index, 'quote']
            candidates['signal_cap'] = today.loc[candidates.index, 'circulating_shares'] * candidates['signal_close']
            if independent:
                candidates = candidates.loc[candidates['signal_cap'].gt(0)].copy()
            candidates['prior_60d'] = (1 + candidates['momentum_120d']) / (1 + candidates['momentum_60d']) - 1
            candidates['momentum_acceleration'] = candidates['momentum_60d'] - candidates['prior_60d']
            if scope_name != 'momentum':
                candidates['size_score'] = candidates['avg_size'].rank(pct=True)
            if uses_momentum:
                candidates['momentum_score'] = (
                    cfg['momentum_weight'] * candidates['momentum_252d_skip21d'].rank(pct=True)
                    + (1 - cfg['momentum_weight']) * candidates['momentum_acceleration'].rank(pct=True)
                )
            if not independent:
                candidates['size_momentum_score'] = (
                    cfg['blend_size_weight'] * candidates['size_score']
                    + (1 - cfg['blend_size_weight']) * candidates['momentum_score']
                )
                candidates = candidates.loc[candidates['signal_cap'].gt(0)]
            if len(candidates) < cfg['members']:
                raise ValueError(f'{scope_name}: only {len(candidates)} candidates on {signal.date()}')
            audit.append((signal, effective, scope_name, len(ranking), len(scope), len(liquid), len(candidates)))
            for pool in (scope_name,) if independent else POOLS:
                picked = candidates.sort_index().nlargest(cfg['members'], f'{pool}_score', keep='first').copy()
                picked['pool'] = pool
                picked['signal_date'] = signal
                picked['effective_date'] = effective
                holdings.append(picked.reset_index())
            print(f'{signal.date()} -> {effective.date()} {scope_name}: {len(candidates)} eligible', flush=True)
    columns = ['signal_date', 'effective_date', 'pool_scope', 'ranked', 'in_scope', 'liquid', 'eligible']
    counts = pd.DataFrame(audit, columns=columns)
    if not independent:
        counts = counts.drop(columns='pool_scope').rename(columns={'in_scope': 'within_size_band'})
    return pd.concat(holdings, ignore_index=True), counts


def project_weights(values, cap):
    low, high = values.min() - cap, values.max()
    for _ in range(44):
        offset = (low + high) / 2
        if np.clip(values - offset, 0, cap).sum() > 1:
            low = offset
        else:
            high = offset
    return np.clip(values - (low + high) / 2, 0, cap)


def annual_covariance(returns, shrinkage):
    count = returns.shape[1]
    covariance = np.cov(returns, rowvar=False, ddof=1) * 252
    diagonal = covariance.diagonal().copy()
    covariance *= 1 - shrinkage
    covariance.flat[::count + 1] += shrinkage * diagonal
    return covariance


def optimize(returns, prior, cfg, covariance=None):
    count = returns.shape[1]
    equal = np.full(count, 1.0 / count)
    covariance = (annual_covariance(returns, cfg['covariance_shrinkage']) if covariance is None else covariance.copy())
    cap = cfg['max_weight']
    anchor = cfg['equal_weight_penalty']
    turnover = cfg['turnover_penalty']
    covariance.flat[::count + 1] += anchor + turnover
    desired = anchor * equal + turnover * prior
    step = 1 / np.abs(covariance).sum(axis=1).max()
    weights, extrapolated = equal, equal
    for iteration in range(1, 1501):
        change = np.einsum('ij,j->i', covariance, extrapolated) - desired
        proposal = project_weights(extrapolated - step * change, cap)
        if np.max(np.abs(proposal - weights)) < 1e-8:
            gradient = np.einsum('ij,j->i', covariance, proposal) - desired
            residual = np.max(np.abs(project_weights(proposal - step * gradient, cap) - proposal))
            if residual < 1e-8:
                return proposal, iteration, residual
        extrapolated = proposal + ((iteration - 1) / (iteration + 2)) * (proposal - weights)
        weights = proposal
    raise RuntimeError('Portfolio optimizer failed to converge')


def minimize_volatility(covariance, prior, cfg):
    cap = cfg['max_weight']
    cap_penalty, turnover_penalty = cfg['cap_weight_penalty'], cfg['turnover_penalty']
    count = len(prior)
    equal = np.full(count, 1 / count)

    def objective(w):
        volatility = np.sqrt(max(0, w @ covariance @ w))
        return volatility + cap_penalty * np.sum((w - cap) ** 2) + turnover_penalty * np.sum((w - prior) ** 2)

    def gradient(w):
        product = covariance @ w
        volatility = np.sqrt(max(0, w @ product))
        risk_gradient = product / volatility if volatility > 0 else np.zeros_like(w)
        return risk_gradient + 2 * cap_penalty * (w - cap) + 2 * turnover_penalty * (w - prior)

    budget = {'type': 'eq', 'fun': lambda w: w.sum() - 1, 'jac': lambda w: np.ones(count)}
    result = minimize(objective, equal, jac=gradient, bounds=[(0, cap)] * count, constraints=budget,
                      method='SLSQP', options={'maxiter': 500, 'ftol': 1e-11})
    weights = result.x
    violation = max(abs(weights.sum() - 1), -weights.min(), weights.max() - cap)
    residual = np.max(np.abs(project_weights(weights - gradient(weights), cap) - weights))
    if not result.success or violation > 1e-8 or residual > 1e-5:
        raise RuntimeError(f'Volatility optimizer failed: {result.message}, projected residual {residual:.3g}')
    return weights, result.nit, residual


def annual_expected_return(returns, tail):
    lower, upper = np.quantile(returns, [tail, 1 - tail], axis=0)
    return np.clip(returns, lower, upper).mean(axis=0) * 252


def maximize_expected_return(expected, covariance, cap, volatility_limit):
    count = len(expected)
    equal = np.full(count, 1 / count)
    bounds = [(0, cap)] * count
    equality = {'type': 'eq', 'fun': lambda w: w.sum() - 1, 'jac': lambda w: np.ones(count)}
    limit = volatility_limit ** 2
    scale = max(limit, 1e-12)
    risk = covariance / scale

    def variance(w):
        return w @ risk @ w

    def gradient(w):
        return 2 * (risk @ w)

    options = {'maxiter': 500, 'ftol': 1e-9}
    start = equal
    if variance(start) > limit / scale + 1e-10:
        feasible = minimize(variance, start, jac=gradient, bounds=bounds, constraints=equality,
                            method='SLSQP', options=options)
        if not feasible.success or variance(feasible.x) > limit / scale + 1e-8:
            raise ValueError(f'No feasible allocation under volatility limit {volatility_limit:.6%}')
        start = feasible.x
    budget = {'type': 'ineq', 'fun': lambda w: limit / scale - variance(w), 'jac': lambda w: -gradient(w)}
    score = expected - expected.mean()
    score /= max(np.ptp(score), 1e-12)
    iterations = 0
    for tolerance in (1e-9, 1e-8, 1e-7):
        result = minimize(lambda w: -(score @ w), start, jac=lambda w: -score, bounds=bounds,
                          constraints=[equality, budget], method='SLSQP', options={**options, 'ftol': tolerance})
        iterations += result.nit
        weights = result.x
        volatility = np.sqrt(max(0, weights @ covariance @ weights))
        violation = max(abs(weights.sum() - 1), -weights.min(), weights.max() - cap, volatility - volatility_limit)
        if result.success and violation <= 1e-7:
            return weights, iterations, violation
        if np.isfinite(weights).all() and violation <= 1e-7:
            start = weights
    raise RuntimeError(f'Return optimizer failed: {result.message}, constraint violation {violation:.3g}')


def execute_targets(old, desired, tradeable):
    frozen = np.where(tradeable, 0, old)
    executable = np.where(tradeable, desired, 0)
    remaining = max(0.0, 1 - frozen.sum())
    if executable.sum() > remaining:
        executable *= remaining / executable.sum()
    return frozen + executable


def backtest(market, pools, sessions, anchor, end, cfg):
    names = pd.Index(sorted(pools['security_id'].unique()))
    selected = market.loc[market['security_id'].isin(names) & market['trade_date'].le(end)]
    wide = selected.set_index(['trade_date', 'security_id'])[['stock_return', 'tradeable', 'unverified']].unstack()
    returns = wide['stock_return'].reindex(index=sessions, columns=names).fillna(0).to_numpy()
    tradeable = wide['tradeable'].reindex(index=sessions, columns=names).eq(True).to_numpy()
    unverified = (~wide['unverified'].reindex(index=sessions, columns=names).eq(False)).to_numpy()
    plans = {(date, pool): part for (date, pool), part in pools.groupby(['effective_date', 'pool'], sort=False)}
    positions = {(pool, method): np.zeros(len(names)) for pool in enabled_pools(cfg) for method in enabled_methods(cfg)}
    rows, trades = [], []
    for pos in range(sessions.get_loc(anchor) + 1, sessions.get_loc(end) + 1):
        day = sessions[pos]
        risk_inputs = {}
        for key, old in positions.items():
            pool, method = key
            plan = plans.get((day, pool))
            desired, iterations, residual = None, 0, np.nan
            portfolio_volatility, volatility_limit, portfolio_expected_return = np.nan, np.nan, np.nan
            asset_volatility, asset_expected_return = None, None
            if plan is not None:
                indices = names.get_indexer(plan['security_id'])
                if method in OPTIMIZERS:
                    if pool not in risk_inputs:
                        window = slice(pos - cfg['risk_sessions'], pos)
                        risk = np.where(unverified[window][:, indices], 0, returns[window][:, indices])
                        covariance = annual_covariance(risk, cfg['covariance_shrinkage'])
                        expected = annual_expected_return(risk, cfg.get('expected_return_winsor_tail', .025))
                        risk_inputs[pool] = risk, covariance, expected
                    risk, covariance, expected = risk_inputs[pool]
                    if method == 'optimized':
                        if 'cap_weight_penalty' in cfg:
                            try:
                                values, iterations, residual = minimize_volatility(covariance, old[indices], cfg)
                            except RuntimeError as exc:
                                raise RuntimeError(f'{pool} on {day.date()}: {exc}') from exc
                        else:
                            values, iterations, residual = optimize(risk, old[indices], cfg, covariance=covariance)
                    else:
                        equal_volatility = np.sqrt(max(0, covariance.mean()))
                        volatility_limit = cfg['max_return_volatility_ratio'] * equal_volatility
                        try:
                            values, iterations, residual = maximize_expected_return(expected, covariance, cfg['max_weight'],
                                                                                   volatility_limit)
                        except (ValueError, RuntimeError) as exc:
                            raise ValueError(f'{pool} on {day.date()}: {exc}') from exc
                    portfolio_volatility = np.sqrt(max(0, values @ covariance @ values))
                    portfolio_expected_return = values @ expected
                    asset_volatility = np.sqrt(np.maximum(0, covariance.diagonal()))
                    asset_expected_return = expected
                elif method == 'equal':
                    values = np.full(len(indices), 1 / len(indices))
                else:
                    raw = plan['signal_cap' if method == 'cap' else 'signal_close'].to_numpy()
                    values = raw / raw.sum()
                desired = np.zeros(len(names))
                desired[indices] = values
            gross = old @ returns[pos]
            drifted = old * (1 + returns[pos]) / (1 + gross)
            held = drifted if desired is None else execute_targets(drifted, desired, tradeable[pos])
            turnover = np.abs(held - drifted).sum()
            cash = max(0.0, 1 - held.sum())
            rows.append((day, *key, gross, turnover, cash, old @ unverified[pos]))
            if desired is not None:
                changed = (drifted > 0) | (desired > 0)
                changed[indices] = True
                stock_risk = np.full(len(names), np.nan)
                stock_return = np.full(len(names), np.nan)
                if asset_volatility is not None:
                    stock_risk[indices] = asset_volatility
                    stock_return[indices] = asset_expected_return
                trades.append(pd.DataFrame({
                    'trade_date': day, 'pool': pool, 'method': method, 'security_id': names[changed],
                    'target_weight': desired[changed], 'weight_before_trade': drifted[changed],
                    'weight_after_trade': held[changed], 'tradeable': tradeable[pos, changed],
                    'optimizer_iterations': iterations, 'optimizer_residual': residual,
                    'asset_estimated_annual_volatility': stock_risk[changed],
                    'asset_expected_annual_return': stock_return[changed],
                    'target_estimated_annual_volatility': portfolio_volatility,
                    'target_expected_annual_return': portfolio_expected_return,
                    'target_annual_volatility_limit': volatility_limit,
                }))
            positions[key] = held
    columns = ['trade_date', 'pool', 'method', 'gross_return', 'gross_turnover', 'cash_weight', 'unverified_weight']
    return pd.DataFrame(rows, columns=columns), pd.concat(trades, ignore_index=True)
