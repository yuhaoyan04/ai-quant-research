"""Fixed, development-only weekly price-feature study on finalized adjusted quotes.

Run with PYTHONPATH=Index/replication/src:Index/enhancement/scripts.
Reconstructed benchmark availability is unverified; results are conditional research.
"""
import argparse
from dataclasses import asdict
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from index_build.execution_costs import CostModel, execute_funded, public_rates
from index_build.retrospective import paired_metrics
from index_build.sources import digest
from research_csi1000_optimizer import ranked, solve_target, price_limit_fraction
from study_retrospective_enhancement import dated_risk, RISK
from export_factor_covariance import loadings
from build_factor_risk import PROJECT
from sweep_index_enhancement import PANEL

FIRST, LAST = '2020-01-01', '2024-12-31'
ARMS = ('passive_weekly', 'momentum_tilt', 'reversal_tilt', 'lowvol_tilt', 'blend_tilt', 'blend_optimized')


def features(close, segment, returns, amount):
    """All observations are at the signal close; caller selects strictly prior session.

    Segment equality and complete rolling windows prevent comparison across broken
    adjustment chains. NaNs do not create zero returns or fabricated liquidity.
    """
    same = segment.eq(segment.shift(120))
    momentum = (close.shift(20) / close.shift(120) - 1).where(same)
    reversal = -(close / close.shift(5) - 1).where(segment.eq(segment.shift(5)))
    vol = returns.rolling(60, min_periods=60).std().where(segment.eq(segment.shift(60)))
    adv = amount.rolling(20, min_periods=20).mean()
    return {'momentum': momentum, 'reversal': reversal, 'lowvol': -vol,
            'volatility': vol, 'adv': adv}


def following_session_gate(data):
    dates = sorted(data.trade_date.unique())
    following = dict(zip(dates[:-1], dates[1:]))
    return data.available_date.le(data.trade_date.map(following).fillna(''))


def market_inputs(panel, ids):
    manifest = json.loads((panel / 'manifest.json').read_text())
    years = {row['year']: row for row in manifest['years']}
    tables, hashes = [], {}
    for year in range(2019, 2025):
        path = panel / f'year={year}/data.parquet'
        actual = digest(path)
        if actual != years[year]['sha256']:
            raise ValueError(f'Adjusted input changed: {year}')
        hashes[str(path)] = actual
        q = pd.read_parquet(path, filters=[('security_id','in',list(ids))], columns=[
            'security_id','instrument_id','trade_date','available_date','adjusted_mark_close',
            'adjustment_segment','reference_proxy_return','amount','execution_eligible',
            'open','close','pre_close','is_st','modeled_volume_capacity'])
        q['trade_date'] = q.trade_date.astype(str)
        q['available_date'] = q.available_date.astype(str)
        if not q.trade_date.between('2019-01-01', LAST).all():
            raise ValueError('Development quote boundary violated')
        tables.append(q)
    data = pd.concat(tables, ignore_index=True)
    if data.duplicated(['trade_date', 'security_id']).any():
        raise ValueError('Duplicate security date')
    columns = ['adjusted_mark_close', 'adjustment_segment', 'reference_proxy_return', 'amount']
    grids = {key: data.pivot(index='trade_date', columns='security_id', values=key).reindex(columns=ids)
             for key in columns}
    # Source receipt is commonly the following session (the next open decision).
    # Exclude delayed fields conservatively from every rolling window. This gate
    # uses only the quote's declared availability date and the exchange calendar.
    known = following_session_gate(data)
    gate = data.assign(known=known).pivot(index='trade_date', columns='security_id', values='known').reindex(columns=ids).astype('boolean').fillna(False)
    grids = {key:grid.where(gate) for key,grid in grids.items()}
    return data, features(*(grids[c] for c in columns)), hashes


def score_vectors(raw):
    scores = {key: ranked(raw[key]) for key in ('momentum', 'reversal', 'lowvol')}
    scores['blend'] = np.mean(list(scores.values()), axis=0)
    return scores


def daily_market(rows, ids):
    q = rows.set_index('security_id', verify_integrity=True).reindex(ids)
    r = q.reference_proxy_return.to_numpy(float)
    missing = ~np.isfinite(r)
    eligible = q.execution_eligible.astype('boolean').fillna(False).to_numpy(bool) & q.is_st.notna().to_numpy()
    q['is_st'] = q.is_st.fillna(0)
    op, cl = q.open.to_numpy(float), q.close.to_numpy(float)
    ref = q.pre_close.to_numpy(float)
    split = eligible & np.isfinite(r) & (op > 0) & (cl > 0)
    intra = np.divide(cl, op, out=np.ones(len(q)), where=split)
    gross = 1 + np.nan_to_num(r, nan=0.)
    over = gross / intra
    lim = price_limit_fraction(q, rows.trade_date.iat[0])
    up = np.floor(ref*(1+lim)*100+.5+1e-9)/100
    down = np.floor(ref*(1-lim)*100+.5+1e-9)/100
    buy = split & (op < up-1e-8)
    sell = split & (op > down+1e-8)
    # Volume is exchange shares, explicitly audited as such in the source release.
    observed_capacity = np.nan_to_num(q.modeled_volume_capacity.to_numpy(float)*op*.05, nan=0.)
    return over, intra, buy, sell, observed_capacity, missing


def run(args):
    if args.output.exists():
        raise FileExistsError('Choose a fresh immutable study destination')
    args.output.mkdir(parents=True)
    baseline_manifest=PROJECT/'analysis'/args.baseline.name/'manifest.json'
    baseline_manifest_sha256=digest(baseline_manifest)
    source_sha256=digest(Path(__file__))
    cfg = json.loads((PROJECT / 'config/research-v1.json').read_text())
    cfg['signals']['forecast_horizon_sessions'] = 5
    cfg['construction']['score_expected_return_scale_per_horizon'] = .0025
    cfg['construction']['equity_constraints']['annualized_tracking_error_limit'] = .008
    model = CostModel(add_exchange_fees=True)
    protocol = dict(baseline_manifest_path=str(baseline_manifest), baseline_manifest_sha256=baseline_manifest_sha256, scope='conditional_retrospective_weekly_development', first=FIRST, last=LAST,
        arms=ARMS, fixed_before_evaluation=True, parameter_search=False, training=False,
        signal='prior close rank: momentum close[t-20]/close[t-120]-1; reversal -(close[t]/close[t-5]-1); lowvol -std(return,60); equal blend',
        availability_gate='available_date <= immediately following exchange session; exclude delayed fields from rolling windows',
        coverage_minimum=.8, signal_lag_sessions=1, capital_cny=1_000_000_000,
        constraints=cfg['construction']['equity_constraints'], active_share_cap=.05,
        budget_basis='Reuse prior frozen weekly policy 5% active share and 0.8% forecast TE; research budget, not selected optimal values',
        execution='prior-close frozen adjusted-share quantities; fractional funded open, limit blocks; min(5% prior ADV,5% realized day volume*open)',
        capacity='daily volume proxy, not verified opening auction capacity; unknown ST status blocks execution', costs=asdict(model),
        risk='previous-session archived historical factor risk and standardized beta-style exposure; not refitted on new price proxy',
        missing_held_return='carry unresolved last mark; report missing and residual equity NAV (zero-value loss bound); no account certification',
        realized_constraint_coverage='factor TE, industry and beta computed over current benchmark only; outside holdings excluded and reported explicitly; active share includes outside and cash',
        forecast_alpha_scale=.0025, forecast_horizon=5,
        benchmark_publication_before_order_verified=False, formal_trading_admission=False,
        reference='matched same-calendar same-fee same-capacity passive_weekly proxy portfolio',
        dividends='reference-price proxy only; no physical account entitlement certification',
        holdout_accessed=False, reserved_partitions_opened=0,
        multiplicity='all five fixed active variants reported; previously viewed development years; no new holdout')
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    basket = pd.read_parquet(args.baseline / 'weekly_benchmark.parquet')
    basket = basket.loc[basket.trade_date.between(FIRST, LAST)].copy()
    days = sorted(basket.trade_date.unique())
    ids = pd.Index(sorted(basket.security_id.unique()))
    calendar = pd.Index(pd.read_csv(PANEL/'calendar.csv', dtype=str).trade_date)
    names, risks, covs, risk_dates = dated_risk(days, calendar)
    print(f'Risk ready: {len(days)} decisions', flush=True)
    data, grids, hashes = market_inputs(args.panel, ids)
    byday = dict(iter(data.loc[data.trade_date.between(FIRST, LAST)].groupby('trade_date', sort=True)))
    contexts, coverage = {}, []
    for day, block in basket.groupby('trade_date', sort=True):
        block = block.sort_values('security_id')
        ix = pd.Index(block.security_id)
        rawrisk = risks[day].reindex(block.instrument_id)
        if (rawrisk.security_id.to_numpy() != ix.to_numpy()).any() or not rawrisk.exposure_date.lt(day).all():
            raise ValueError(f'Risk identity/timing mismatch: {day}')
        stamp = calendar[calendar.get_loc(day)-1]
        raw = {key: grid.loc[stamp].reindex(ix) for key, grid in grids.items()}
        minimum = min(raw[k].notna().mean() for k in ('momentum', 'reversal', 'lowvol'))
        h = rawrisk.industry.to_numpy()[:,None] == np.array([n.removeprefix('industry_') for n in names if n.startswith('industry_')])
        exposure = loadings(rawrisk, names)
        beta = rawrisk.beta.to_numpy(float)  # archived lagged standardized beta style, no future-union market
        eig, vec = np.linalg.eigh(covs[day])
        root = (np.sqrt(eig.clip(0))[:,None]*vec.T) @ exposure.T
        contexts[day] = dict(ids=ix, b=block.benchmark_weight.to_numpy(float), h=h,
            beta=beta, root=root, d=rawrisk.specific_variance_daily.to_numpy(float),
            scores=score_vectors(raw), coverage=minimum, signal_date=stamp)
        coverage.append(dict(trade_date=day, signal_date=stamp, risk_date=risk_dates[day],
            minimum_coverage=minimum, **{k+'_coverage':float(raw[k].notna().mean()) for k in ('momentum','reversal','lowvol')}))
    pd.DataFrame(coverage).to_csv(args.output/'coverage.csv', index=False)
    holds = {s: np.zeros(len(ids)) for s in ARMS}
    cash = dict.fromkeys(ARMS, 1e9)
    ledgers, decisions, books = [], [], []
    for count, day in enumerate(sorted(byday)):
        if day < days[0]:
            continue
        over, intra, buy, sell, observed_cap, missing = daily_market(byday[day], ids)
        stamp = calendar[calendar.get_loc(day)-1]
        adv = grids['adv'].loc[stamp].reindex(ids).fillna(0).to_numpy(float)
        vol = grids['volatility'].loc[stamp].reindex(ids).to_numpy(float)
        capacity = np.minimum(.05*adv, observed_cap)
        if day in contexts:
            present = ids.isin(contexts[day]['ids'])
        for arm in ARMS:
            prior_stock=float(holds[arm].sum());prior_cash=float(cash[arm])
            prev = prior_stock+prior_cash
            missing_weight = holds[arm][missing].sum()/prev
            holding = holds[arm]*over
            opening_stock=float(holding.sum())
            cost, turn = 0., 0.
            buy_cny=sell_cny=fee_cny=0.
            if day in contexts:
                c = contexts[day]; loc = ids.get_indexer(c['ids']); b = c['b']
                current = holds[arm]/prev
                status = 'passive'; w = b.copy()
                if arm != ARMS[0] and c['coverage'] >= .8:
                    key = arm.split('_')[0]
                    score = c['scores'][key]
                    strategy = 'O2' if arm.endswith('optimized') else 'F1'
                    stamp_bp, transfer = public_rates(day)
                    # Conservative symmetric forecast includes average stamp duty and
                    # square-root impact for 1% NAV trades; realized fees remain side-specific.
                    est = (model.effective_commission_bp(day)+model.half_spread_bp+transfer+stamp_bp/2)/1e4
                    impact = np.divide(.5*vol[loc]*np.sqrt(.01*prev), np.sqrt(adv[loc]),
                        out=np.full(len(loc), .01), where=adv[loc]>0)
                    impact = np.nan_to_num(impact, nan=.01)
                    outside = current.sum()-current[loc].sum()
                    w, status = solve_target(b, current[loc], outside, score, c['h'], c['beta'], c['root'], c['d'], cfg,
                        strategy, 1, active_share_limit=.05, risk_cap=.008, trade_cost=est+impact)
                    if w is None:
                        # Do not relax risk or turnover to obtain a result.
                        w = current[loc].copy(); status += '_retain_actual'
                elif arm != ARMS[0]:
                    status = 'coverage_passive'
                target = np.zeros(len(ids)); target[loc] = w
                retain = status.endswith('_retain_actual')
                if retain:
                    target = current
                # Freeze adjusted-share quantities at the prior close. Their open
                # value is determined only during execution, never fed to the solver.
                open_nav=holding.sum()+cash[arm]
                frozen_open_target=target*prev*over/open_nav
                diagnostics = {}
                if retain:
                    frozen_open_target=holding/open_nav
                holding, cash[arm], buys, sells, fees = execute_funded(holding, cash[arm], frozen_open_target, buy, sell,
                    capacity, adv, vol, day=day, model=model, diagnostics=diagnostics)
                fee_cny=float(fees.sum());buy_cny=float(buys.sum());sell_cny=float(sells.sum())
                cost = fee_cny/prev; turn = (buy_cny+sell_cny)/prev/2
                active = w-b
                b_open=b*over[loc]
                b_open=b_open/b_open.sum()
                realized = holding[loc]/(holding.sum()+cash[arm])-b_open
                realized_te=float(np.sqrt(252*(np.square(c['root']@realized).sum()+c['d']@realized**2)))
                outside_weight=float(holding[np.setdiff1d(np.arange(len(ids)),loc)].sum()/(holding.sum()+cash[arm]))
                realized_share=float((np.abs(realized).sum()+outside_weight+cash[arm]/(holding.sum()+cash[arm]))/2)
                decisions.append(dict(trade_date=day,strategy=arm,status=status,
                    predicted_te=float(np.sqrt(252*(np.square(c['root']@active).sum()+c['d']@active**2))),
                    active_share=float(np.abs(active).sum()/2), realized_te=realized_te,
                    realized_active_share=realized_share, realized_outside_weight=outside_weight,
                    realized_cash_weight=cash[arm]/(holding.sum()+cash[arm]), realized_risk_breach=realized_te>.008+1e-6,
                    realized_share_breach=realized_share>.05+1e-6,
                    realized_name_breach=bool((np.abs(realized)>.005+1e-6).any()),
                    realized_industry_breach=bool((np.abs(c['h'].T@realized)>.02+1e-6).any()),
                    realized_beta_breach=bool(abs(c['beta']@realized)>.05+1e-6), **diagnostics))
                books.append(pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=c['ids'],target_weight=w)))
            post_trade_stock=float(holding.sum());post_trade_cash=float(cash[arm])
            holds[arm] = holding*intra
            close_stock=float(holds[arm].sum())
            nav = holds[arm].sum()+cash[arm]
            ledgers.append(dict(trade_date=day,strategy=arm,nav=nav,net_return=nav/prev-1,
                prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,opening_stock_cny=opening_stock,
                buy_cny=buy_cny,sell_cny=sell_cny,fees_cny=fee_cny,
                post_trade_stock_cny=post_trade_stock,post_trade_cash_cny=post_trade_cash,close_stock_cny=close_stock,
                overnight_pnl_cny=opening_stock-prior_stock,intraday_pnl_cny=close_stock-post_trade_stock,
                turnover_one_way=turn,cost_fraction=cost,cash_weight=cash[arm]/nav,
                outside_weight=holds[arm][~present].sum()/nav,missing_held_return_weight=missing_weight))
        if count%100 == 0:
            print(day, flush=True)
    daily = pd.DataFrame(ledgers)
    daily.to_csv(args.output/'daily.csv', index=False)
    decision_table=pd.DataFrame(decisions)
    decision_table.to_csv(args.output/'decisions.csv', index=False)
    execution=[]
    for arm,rows in decision_table.groupby('strategy'):
        sums={key:float(rows[key].sum()) for key in ('desired_cny','filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny')}
        execution.append(dict(strategy=arm,**sums,filled_fraction=sums['filled_cny']/sums['desired_cny'] if sums['desired_cny'] else 1.,
            max_outside_weight=float(rows.realized_outside_weight.max()),max_cash_weight=float(rows.realized_cash_weight.max()),
            max_realized_partial_te=float(rows.realized_te.max()),max_realized_active_share=float(rows.realized_active_share.max()),
            risk_breach_decisions=int(rows.realized_risk_breach.sum()),share_breach_decisions=int(rows.realized_share_breach.sum()),
            name_breach_decisions=int(rows.realized_name_breach.sum()),industry_breach_decisions=int(rows.realized_industry_breach.sum()),
            beta_breach_decisions=int(rows.realized_beta_breach.sum())))
    pd.DataFrame(execution).to_csv(args.output/'execution_summary.csv',index=False)
    private = PROJECT/'data'/args.output.name
    private.mkdir(exist_ok=False)
    pd.concat(books, ignore_index=True).to_parquet(private/'targets.parquet', index=False)
    windows = [('development', FIRST, LAST)]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)]
    metrics = pd.concat([paired_metrics(daily, ARMS[0], start=a,end=b,label=name) for name,a,b in windows])
    extra=[]
    for label,start,end in windows:
        part=daily.loc[daily.trade_date.between(start,end)]
        wide=part.pivot(index='trade_date',columns='strategy',values='net_return')
        for arm in ARMS:
            ratio=np.r_[1.,np.cumprod((1+wide[arm])/(1+wide[ARMS[0]]))]
            rows=part.loc[part.strategy.eq(arm)]
            ongoing=rows.loc[rows.trade_date.ne(days[0])]
            extra.append(dict(window=label,strategy=arm,
                active_annual_arithmetic=float(252*(wide[arm]-wide[ARMS[0]]).mean()),
                active_max_drawdown=float(-np.min(ratio/np.maximum.accumulate(ratio)-1)),
                ongoing_annual_one_way_turnover=float(252*ongoing.turnover_one_way.mean()),
                maximum_missing_held_return_weight=float(rows.missing_held_return_weight.max())))
    metrics=metrics.merge(pd.DataFrame(extra),on=['window','strategy'],validate='one_to_one')
    metrics.to_csv(args.output/'metrics.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    wide=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    wealth=(1+wide).cumprod()
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    wealth.set_axis(pd.to_datetime(wealth.index)).plot(ax=axes[0])
    ((wealth.div(wealth[ARMS[0]],axis=0)-1)*100).set_axis(pd.to_datetime(wealth.index)).plot(ax=axes[1])
    axes[0].set_ylabel('Net wealth, initial=1')
    axes[1].set_ylabel('Wealth relative to matched passive (%)')
    axes[0].set_title('CSI 1000 weekly fixed price signals, 2020–2024 development; CNY 1bn')
    fig.tight_layout();fig.savefig(args.output/'comparison.png',dpi=150);plt.close(fig)
    hashes.update({str(args.baseline/'weekly_benchmark.parquet'):digest(args.baseline/'weekly_benchmark.parquet'),
        str(args.panel/'manifest.json'):digest(args.panel/'manifest.json'),str(Path(__file__)):digest(Path(__file__))})
    hashes.update({str(RISK/f'stock_risk/{year}.parquet'):digest(RISK/f'stock_risk/{year}.parquet') for year in range(2019,2025)})
    hashes.update({str(RISK/name):digest(RISK/name) for name in ('manifest.json','fit_diagnostics.csv')})
    risk_covariance_sha256={day:hashlib.sha256(np.asarray(cov).tobytes()).hexdigest() for day,cov in covs.items()}
    if digest(Path(__file__)) != source_sha256 or digest(baseline_manifest)!=baseline_manifest_sha256:
        raise ValueError('Source code or baseline manifest changed during the run')
    hashes[str(baseline_manifest)]=baseline_manifest_sha256
    summary = dict(risk_covariance_sha256=risk_covariance_sha256, private_targets_sha256=digest(private/'targets.parquet'), protocol_sha256=digest(args.output/'protocol.json'),inputs_sha256=hashes,
        output_sha256={p.name:digest(p) for p in args.output.iterdir() if p.is_file()},
        days=daily.trade_date.nunique(),decisions=len(days),holdout_accessed=False,
        missing_held_return_max=float(daily.missing_held_return_weight.max()),
        residual_valuation_exposure=daily.groupby('strategy').agg(
            max_missing_held_weight=('missing_held_return_weight','max'),max_outside_weight=('outside_weight','max'),
            terminal_outside_weight=('outside_weight','last'),terminal_cash_weight=('cash_weight','last')).to_dict(orient='index'),
        solver_status_counts=pd.DataFrame(decisions).status.value_counts().to_dict())
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(metrics.loc[metrics.window.eq('development')].to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--panel',type=Path,default=PROJECT/'data/causal-adjusted-quotes-20261210-v1')
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())

if __name__=='__main__':
    main()
