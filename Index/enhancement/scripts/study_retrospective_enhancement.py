"""Compare four prespecified weekly overlays on a retrospectively reconstructed CSI 1000.

Historical weights may have been disclosed later. Alpha scores use a conservative
two-session lag. This is conditional research, never a point-in-time live track record.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.execution_costs import CostModel, public_rates
from index_build.retrospective import cost_project_target, paired_metrics
from index_build.sources import digest
from index_build.weekly_enhancement import risk_bound
from build_factor_risk import PROJECT, STOCKS
from compare_factor_risk import factor_forecasts
from enhancement_families import active_weights, exposures_capped
from export_factor_covariance import loadings, read_stock_risk
from research_csi1000_optimizer import ranked
from study_frozen_scores import FIELDS, SOURCE, load_scores
from study_index_execution import market_data, replay
from sweep_index_enhancement import PANEL


FIRST, LAST = '2020-01-01', '2024-12-31'
CONTROL = 'passive_weekly'
CANDIDATES = ('lagged_tails', 'model_blend', 'smooth_two_weeks', 'cost_projected_tails')
RISK = PROJECT / 'data/risk/csi1000-factor-with_beta-v2'


def delisting_valuation_policy(market):
    """Require an archived issuer PDF for the date; zero is a declared valuation assumption."""
    known_ids = pd.concat([x[['instrument_id', 'security_id']] for x in market.values()]).drop_duplicates()
    roots = [STOCKS.parent / 'a_share_full' / f'delisting_notices_research_{v}' for v in ('v1', 'v2')]
    tables = [pd.read_csv(p / 'listing_notices.csv', dtype=str) for p in roots]
    papers = pd.concat(tables).dropna(subset=['closed_on', 'pdf_sha256'])
    papers = papers.loc[papers.closed_on.between(FIRST, LAST)]
    write_offs, evidence = {}, []
    for row in papers.itertuples(index=False):
        found = known_ids.loc[known_ids.instrument_id.eq(row.security_id), 'security_id'].unique()
        if not len(found):
            continue
        if len(found) != 1 or row.published_on > row.closed_on:
            raise ValueError(f'Conflicting stable ID or publication time for {row.security_id}')
        filename = row.source_url.rsplit('/', 1)[-1].split('.')[0] + '.pdf'
        source = next((p / 'notices' / filename for p in roots if (p / 'notices' / filename).is_file()
                       and digest(p / 'notices' / filename) == row.pdf_sha256), None)
        if source is None:
            raise ValueError(f'Missing verified issuer PDF for {row.security_id}')
        security = found[0]
        if security in write_offs:
            if write_offs[security] != row.closed_on:
                raise ValueError(f'Conflicting delisting dates for {security}')
            continue
        write_offs[security] = row.closed_on
        evidence.append(dict(security_id=security, instrument_id=row.security_id,
            published_on=row.published_on, delisting_date=row.closed_on, source_url=row.source_url,
            source_sha256=row.pdf_sha256, valuation=0., cash_settlement=False,
            claim_status='unresolved_equity_claim_kept_in_research_register'))
    return write_offs, pd.DataFrame(evidence)


def dated_risk(order_dates, calendar, *, all_covariances=False):
    # Deliberately use the previous session's already formed risk forecast.
    lagged = {d: calendar[calendar.get_loc(d)-1] for d in order_dates}
    with np.load(RISK / 'factor_covariances.npz') as data:
        names = list(data['factors'])  # Do not load any 2025–2026 covariance arrays.
    alias = json.loads((PANEL / 'manifest.json').read_text())['historical_price_code_mapping']
    rows = {d: read_stock_risk(RISK, day, alias) for d, day in lagged.items()}
    dates = pd.read_csv(RISK / 'fit_diagnostics.csv', usecols=['trade_date', 'fit_rows'])
    last_risk = max(lagged.values())
    fitted = dates.loc[dates.trade_date.le(last_risk) & dates.fit_rows.gt(0), 'trade_date']
    factors = pd.read_csv(RISK / 'factor_returns.csv', nrows=len(fitted))
    if factors.trade_date.tolist() != fitted.tolist():
        raise ValueError('Factor history is not the expected bounded chronological prefix')
    history_days = dates.loc[dates.trade_date.le(last_risk), 'trade_date']
    history = factors.set_index('trade_date')[names].reindex(history_days)
    covariance = factor_forecasts(history, sorted(set(lagged.values())))
    selected = {day: covariance[lagged[day]] if all_covariances else covariance[lagged[day]]['ewma120']
                for day in order_dates}
    return names, rows, selected, lagged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new immutable experiment directory')
    args.output.mkdir(parents=True)
    model = CostModel(add_exchange_fees=True)
    protocol = dict(scope='conditional_retrospective_enhancement', candidates=list(CANDIDATES),
                    control=CONTROL, first=FIRST, last=LAST, capital_cny=1e9,
                    score_lag_sessions=2, risk_lag_sessions=1, F='ewma120', D='ewma120',
                    retention_budget_bp=3., score_coverage_minimum=.8,
                    selection_window=['2020-01-01', '2021-12-31'],
                    later_windows_status='previously_viewed_diagnostics_not_new_holdout',
                    holdout_accessed=False, formal_trading_admission=False,
                    costs=asdict(model), adv_fraction=.05,
                    execution='fractional_funded_open_prior_close_orders_daily_ADV_proxy',
                    dividends='proportional_price_returns_not_physical_entitlement_cashflows',
                    auction_capacity_verified=False, objective='fixed_small_candidate_comparison',
                    delisting_policy='documented_delisting_zero_valuation_no_cash_settlement',
                    official_returns_used_to_fit_weights=False)
    files = [args.baseline / 'weekly_benchmark.parquet', args.baseline / 'summary.json',
             args.baseline / 'protocol.json', SOURCE / 'manifest.json',
             RISK / 'manifest.json', RISK / 'factor_returns.csv',
             STOCKS / 'a_share_audited_research_v60/release.json', Path(__file__)]
    files += [STOCKS.parent / 'a_share_full' / f'delisting_notices_research_{v}/listing_notices.csv'
              for v in ('v1', 'v2')]
    files += [RISK / f'stock_risk/{year}.parquet' for year in range(2019, 2025)]
    files += [STOCKS / 'daily_factors_amount_verified_v1' / f'daily/year={year}/data.parquet'
              for year in range(2019, 2025)]
    import index_build.retrospective as optimizer_code
    import index_build.execution_costs as cost_code
    import study_index_execution as execution_code
    files += [Path(optimizer_code.__file__), Path(cost_code.__file__), Path(execution_code.__file__)]
    release = json.loads((STOCKS / 'a_share_audited_research_v60/release.json').read_text())
    quote_file = STOCKS / 'a_share_audited_research_v60/history.parquet'
    if digest(quote_file) != release['files']['data/processed/a_share_audited_research_v60/history.parquet']:
        raise ValueError('The audited market history differs from its release manifest')
    protocol['inputs_sha256'] = {str(p): digest(p) for p in files}
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    calendar = pd.Index(pd.read_csv(PANEL / 'calendar.csv', dtype=str).trade_date)
    basket = pd.read_parquet(args.baseline / 'weekly_benchmark.parquet')
    basket = basket.loc[basket.trade_date.between(FIRST, LAST)]
    days = sorted(basket.trade_date.unique())
    names, risks, covariance, risk_dates = dated_risk(days, calendar)
    print(f'Prepared dated risk for {len(days)} weekly/review dates', flush=True)
    scores, score_manifest = load_scores(FIRST, LAST, verify_digest=True)
    signal_dates = {d: calendar[calendar.get_loc(d)-2] for d in days}
    beta = []
    for year in sorted(set(d[:4] for d in signal_dates.values())):
        dates = [pd.Timestamp(d).date() for d in signal_dates.values() if d.startswith(year)]
        values = pd.read_parquet(STOCKS / 'daily_factors_amount_verified_v1' / f'daily/year={year}/data.parquet',
            columns=['trade_date', 'security_id', 'available_date', 'market_beta_60d'],
            filters=[('trade_date', 'in', dates), ('canonical_security_day', '=', True)])
        values['trade_date'] = values.trade_date.astype(str)
        values['available_date'] = values.available_date.astype(str)
        beta.append(values)
    betas = {d: x.set_index('security_id', verify_integrity=True) for d, x in pd.concat(beta).groupby('trade_date')}
    contexts, stubs, coverage = {}, [], []
    weekly_scores = {}
    for day, block in basket.groupby('trade_date', sort=True):
        risk = risks[day].reindex(block.instrument_id).copy()
        if (risk.security_id.isna().any() or not risk.exposure_date.lt(day).all()
                or not risk.specific_variance_daily.gt(0).all()):
            raise ValueError(f'Incomplete historical risk coverage on {day}')
        ids = pd.Index(risk.security_id)
        b = block.benchmark_weight.to_numpy()
        stamp = signal_dates[day]
        score = scores.get(stamp, pd.DataFrame(columns=[*FIELDS, 'available_date'])).reindex(ids)
        known = score.available_date.lt(day)
        score = score[list(FIELDS)].where(known, axis=0)
        minimum = float(score[list(FIELDS)].notna().mean().min())
        xgb, _, rf, ridge = (ranked(score[k]) for k in FIELDS)
        blend = (xgb+rf+ridge)/3
        week = pd.Timestamp(day).to_period('W-SUN')
        previous_weeks = [w for w in weekly_scores if w < week]
        prior = weekly_scores[max(previous_weeks)].reindex(ids).fillna(0).to_numpy() if previous_weeks else xgb
        smooth = (xgb+prior)/2
        weekly_scores.setdefault(week, pd.Series(xgb, index=ids))
        h = risk.industry.to_numpy()[:, None] == np.asarray([n.removeprefix('industry_') for n in names if n.startswith('industry_')])
        raw = betas[stamp].reindex(ids)
        raw_beta = raw.market_beta_60d.where(raw.available_date.lt(day))
        beta_values = raw_beta.fillna(raw_beta.median()).fillna(1.).to_numpy()
        eig, vec = np.linalg.eigh(covariance[day])
        if eig.min() < -1e-12:
            raise ValueError('Non-positive-semidefinite factor covariance')
        root = (np.sqrt(eig.clip(0))[:, None]*vec.T) @ loadings(risk, names).T
        d = risk.specific_variance_daily.to_numpy()
        targets = {}
        for name, ranks in [('lagged_tails', xgb), ('model_blend', blend), ('smooth_two_weeks', smooth)]:
            tail = np.sign(ranks)*np.maximum(np.abs(ranks)-.60, 0)
            a = active_weights(tail, b, h.argmax(axis=1)) if minimum >= .8 else np.zeros(len(b))
            targets[name] = risk_bound(exposures_capped(a, h, beta_values), b, h, beta_values, root, d)
        contexts[day] = dict(ids=ids, b=b, h=h, beta=beta_values, root=root, d=d, targets=targets,
                             coverage=minimum, signal_date=stamp, risk_date=risk_dates[day])
        coverage.append(dict(trade_date=day, signal_date=stamp, minimum_score_coverage=minimum,
                             risk_date=risk_dates[day], maximum_exposure_date=risk.exposure_date.max()))
        for name in (CONTROL, *CANDIDATES):
            stubs.append(pd.DataFrame(dict(trade_date=day, security_id=ids, strategy=name, target_weight=b)))
    placeholders = pd.concat(stubs, ignore_index=True)
    pd.DataFrame(coverage).to_csv(args.output / 'input_coverage.csv', index=False)
    print('Loading audited daily marks and lagged liquidity', flush=True)
    market = market_data(placeholders, opening_only=True,
                         audited_history=STOCKS / 'a_share_audited_research_v60/history.parquet', calendar=calendar)
    official_data = pd.read_csv(PANEL / 'index_daily.csv', dtype={'index_code': str})
    official = official_data.loc[official_data.index_code.eq('000852') & official_data.trade_date.between(days[0], LAST)]
    official = official.set_index('trade_date').total_return_daily_return
    write_offs, write_off_evidence = delisting_valuation_policy(market)
    write_off_evidence.to_csv(args.output / 'delisting_valuation_policy.csv', index=False)
    books, audits = [], []

    def build_target(day, strategy, holding, cash, instruments):
        context = contexts[day]
        ids, b = context['ids'], context['b']
        loc = instruments.get_indexer(ids)
        nav = holding.sum()+cash
        status = 'passive' if strategy == CONTROL else 'rule'
        if strategy == CONTROL:
            target = b
        elif strategy == 'cost_projected_tails':
            quotes = market[day].set_index('security_id').reindex(ids)
            adv, vol = quotes.prior_adv.to_numpy(), quotes.prior_volatility.to_numpy()
            aim = context['targets']['lagged_tails']
            delta = np.abs(b+aim-holding[loc]/nav)
            participation = np.divide(nav*delta, adv, out=np.zeros(len(b)), where=np.isfinite(adv) & (adv > 0))
            stamp, transfer = public_rates(day)
            cost = (model.effective_commission_bp(day)+model.half_spread_bp+transfer+stamp/2)/1e4
            cost = cost + model.impact_coefficient*np.nan_to_num(vol, nan=0)*np.sqrt(participation)
            target, status = cost_project_target(b, aim, holding[loc]/nav, context['h'], context['beta'],
                context['root'], context['d'], cost, retention_bp=3.)
        else:
            target = b+context['targets'][strategy]
        active = target-b
        predicted = np.sqrt(252*(np.square(context['root'] @ active).sum()+context['d'] @ active**2))
        audits.append(dict(trade_date=day, strategy=strategy, solver_status=status,
                           target_active_share=np.abs(active).sum()/2, predicted_te=predicted,
                           minimum_score_coverage=context['coverage']))
        books.append(pd.DataFrame(dict(trade_date=day, strategy=strategy, security_id=ids,
                                       benchmark_weight=b, target_weight=target)))
        full = np.zeros(len(instruments))
        full[loc] = target
        return full

    print('Replaying 1bn-CNY conditional weekly accounts', flush=True)
    try:
        daily = replay(placeholders, market, official, 'open', 0, cost_model=model, prior_close_sizing=True,
                       capital_cny=1e9, target_builder=build_target, delisting_zero_marks=write_offs)
    except (ValueError, RuntimeError) as error:
        if books:
            pd.concat(books).to_parquet(args.output / 'partial_targets.parquet', index=False)
        pd.DataFrame(audits).to_csv(args.output / 'partial_rebalance.csv', index=False)
        (args.output / 'blocked.json').write_text(json.dumps({'scope': protocol['scope'],
            'error': str(error), 'formal_trading_admission': False, 'holdout_accessed': False}, indent=2)+'\n')
        raise
    daily.to_csv(args.output / 'daily.csv', index=False)
    pd.DataFrame(audits).to_csv(args.output / 'rebalance.csv', index=False)
    target_weights = pd.concat(books)
    target_weights.to_parquet(args.output / 'target_weights.parquet', index=False)
    windows = {'development_2020_2021': ('2020-01-01', '2021-12-31'),
               'diagnostic_2022_2023': ('2022-01-01', '2023-12-31'),
               'diagnostic_2024': ('2024-01-01', LAST),
               'diagnostic_2022_2024': ('2022-01-01', LAST)}
    metrics = pd.concat([paired_metrics(daily, CONTROL, start=a, end=z, label=k) for k, (a,z) in windows.items()])
    metrics.to_csv(args.output / 'metrics.csv', index=False)
    official_arm = pd.DataFrame(dict(trade_date=official.index, strategy='official_total_return',
                                     net_return=official.to_numpy(), turnover_one_way=0., cost_fraction=0.))
    all_arms = pd.concat([daily, official_arm], ignore_index=True)
    official_metrics = pd.concat([paired_metrics(all_arms, 'official_total_return', start=a, end=z, label=k)
                                  for k,(a,z) in windows.items()])
    official_metrics.to_csv(args.output / 'official_comparison.csv', index=False)
    # Stress the same targets, including the development-selected candidate, without refitting.
    stressed = replay(target_weights, market, official, 'open', 0,
        cost_model=CostModel(half_spread_bp=6., impact_coefficient=1., add_exchange_fees=True),
        prior_close_sizing=True, capital_cny=1e9, delisting_zero_marks=write_offs)
    stressed.to_csv(args.output / 'cost_stress_daily.csv', index=False)
    stress_metrics = pd.concat([paired_metrics(stressed, CONTROL, start=a, end=z, label=k)
                                for k,(a,z) in windows.items()])
    stress_metrics.to_csv(args.output / 'cost_stress_metrics.csv', index=False)
    development = metrics.loc[metrics.window.eq('development_2020_2021') & metrics.strategy.isin(CANDIDATES)]
    chosen = development.sort_values(['active_sharpe', 'strategy'], ascending=[False, True]).strategy.iloc[0]
    previous_nav = daily.groupby('strategy').nav.shift().fillna(1e9)
    cost_columns = ['commission_cny', 'stamp_cny', 'transfer_cny', 'half_spread_cny', 'impact_cny']
    pnl_error = daily.nav-previous_nav-daily.overnight_pnl_cny-daily.intraday_pnl_cny+daily[cost_columns].sum(axis=1)
    summary = dict(scope=protocol['scope'], formal_trading_admission=False, holdout_accessed=False,
                   selected_on_development=chosen, selection_uses_later_diagnostics=False,
                   first=days[0], last=LAST, scheduled_weekly_and_event_dates=len(days),
                   source_training_last_known=score_manifest['training_last_known'],
                   costs=asdict(model), capital_cny=1e9,
                   metrics=metrics.astype(object).where(metrics.notna(), None).to_dict('records'),
                   max_missing_held_weight=float(daily.missing_weight.max()),
                   maximum_pnl_reconciliation_cny=float(pnl_error.abs().max()),
                   delisting_write_down_by_strategy=daily.groupby('strategy').delisting_write_down_cny.sum().to_dict(),
                   cost_stress={'half_spread_bp': 6., 'impact_coefficient': 1., 'targets_refitted': False},
                   outputs_sha256={p.name: digest(p) for p in args.output.glob('*') if p.is_file()})
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(metrics.loc[metrics.window.eq('diagnostic_2022_2024'),
                      ['strategy','geometric_net_excess','tracking_error','active_sharpe','annual_one_way_turnover']]
          .to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
