"""Development-only execution building blocks. No registry or economic run is created here.

A uses the legacy numerical alpha/one-day utility. B requires forecasts in five-session
simple-return units. D applies the B horizon to the old heuristic scores. C adds the raw-risk floor to B. A five-session
covariance proxy assumes stationary uncorrelated daily innovations. Actual interval
length may differ across holidays and midweek constituent reviews.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from final_reserved_account import Account, step
from guarded_impact_optimizer import solve_guarded
from index_build.execution_costs import CostModel, public_rates


@dataclass(frozen=True)
class Decision:
    basket: pd.Series
    risk: dict
    adv: np.ndarray
    volatility: np.ndarray
    capacity: np.ndarray
    locked: np.ndarray
    k: float


def development_day(day):
    if not isinstance(day,str) or not '2016-01-01' <= day <= '2024-12-31' or pd.Timestamp(day).strftime('%Y-%m-%d') != day:
        raise ValueError('An ISO development session in 2016–2024 is required')


def read_alpha(path, candidate, baskets, previous, mechanism):
    """Exact basket, prior session signal and explicit earliest execution availability."""
    if mechanism not in ('A','B','C','D') or not baskets:
        raise ValueError('Expected a development mechanism and decision calendar')
    for day in baskets:
        development_day(day)
    fields=['candidate','trade_date','signal_date','available_date','security_id','alpha','units']
    rows=pd.read_parquet(Path(path),columns=fields,filters=[
        ('candidate','=',candidate),('trade_date','>=',min(baskets)),('trade_date','<=',max(baskets))])
    if set(rows.trade_date)!=set(baskets) or rows.duplicated(['trade_date','security_id']).any():
        raise ValueError('Candidate/date coverage or duplicate security')
    result={}
    units='legacy_scaled_score' if mechanism in ('A','D') else 'expected_simple_return_5_sessions'
    for day,g in rows.groupby('trade_date'):
        if not (g.signal_date.eq(previous[day]).all() and previous[day]<day and
                g.available_date.notna().all() and g.available_date.ge(g.signal_date).all() and
                g.available_date.le(day).all() and g.units.eq(units).all()):
            raise ValueError('Invalid alpha clock or units')
        basket=baskets[day]
        aligned=g.set_index('security_id').alpha.reindex(basket.index)
        if len(g)!=len(basket) or not np.isfinite(aligned).all():
            raise ValueError('Expected a finite alpha for every current member')
        result[day]=aligned
    return result


def target(account, ids, ctx, day, signal, mechanism):
    development_day(day)
    if mechanism not in ('A','B','C','D') or not np.isfinite(ctx.k) or ctx.k<=0:
        raise ValueError('Invalid mechanism or prior risk multiplier')
    if not ctx.basket.index.equals(signal.index) or not np.isfinite(signal).all():
        raise ValueError('Alpha must match current members')
    nav=account.cash+account.holdings.sum()
    current=account.holdings/nav
    support=ctx.basket.index.union(ids[account.holdings>0]).sort_values()
    ix=ids.get_indexer(support)
    jj=ctx.risk['ids'].get_indexer(support)
    if min(ix)<0 or min(jj)<0:
        raise ValueError('Missing full-account risk support')
    b=ctx.basket.reindex(support,fill_value=0).to_numpy()
    alpha=signal.reindex(support,fill_value=0).to_numpy()
    k=max(1.,ctx.k) if mechanism=='C' else ctx.k
    horizon=1 if mechanism=='A' else 5
    stamp,transfer=public_rates(day)
    cost=CostModel(add_exchange_fees=True)
    fee=(cost.effective_commission_bp(day)+cost.half_spread_bp+transfer)/1e4
    root=ctx.risk['root'][:,jj]
    d=ctx.risk['d'][jj]
    used=k*horizon
    w,status,proof=solve_guarded(b,current[ix],alpha,ctx.risk['h'][jj],ctx.risk['beta_style'][jj],
        root*np.sqrt(used),d*used,np.nan_to_num(ctx.adv[ix],nan=0.),
        np.nan_to_num(ctx.volatility[ix],nan=0.),nav,fee,stamp/1e4,
        outside=b==0,locked=ctx.locked[ix],risk_cap=.0064*np.sqrt(horizon))
    if w is None:
        w=current[ix].copy()
        status+='_retain_actual'
    else:
        variance=np.square(root@(w-b)).sum()+d@(w-b)**2
        te=np.sqrt(252*k*variance)
        if te>.0064+2e-6:
            raise ValueError('Daily covariance annual TE exceeds original budget')
        proof=dict(proof,predicted_te=te)
    allw=np.zeros(len(ids));allw[ix]=w
    alla=np.zeros(len(ids));alla[ix]=alpha
    return allw,status,proof,alla,k


def run_account(candidate, mechanism, ids, days, baskets, contexts, signals, markets, previous):
    """Consume caller-supplied, development-only contexts after external registry lock.

    All arms start independently at CNY 1bn cash. Daily market loader is called
    for the current session after target computation. Return private attribution
    frames; no data access at import and no built-in economic run command.
    """
    if len(days)==0 or list(days)!=sorted(set(days)) or days[0] not in baskets:
        raise ValueError('Chronological daily calendar must start at initial deployment')
    if set(baskets)!=set(contexts) or set(baskets)!=set(signals) or not set(baskets)<=set(days):
        raise ValueError('Mismatched decision calendars')
    for day in days:
        development_day(day)
    if not ids.is_unique or candidate in ('passive_weekly','hgb_cardinal_unscaled','hgb_blend_cubic_unscaled'):
        raise ValueError('Unique security IDs and distinct research account name required')
    account=Account(candidate,np.zeros(len(ids)),1e9)
    ledger=[];decisions=[];positions=[]
    for day in days:
        inputs=None
        if day in baskets:
            basket=baskets[day];ctx=contexts[day]
            if not ctx.basket.equals(basket) or str(ctx.risk['risk_date'])[:10]!=previous[day] or previous[day]>=day:
                raise ValueError('Risk date or benchmark mismatch')
            w,status,proof,alpha,k=target(account,ids,ctx,day,signals[day],mechanism)
            inputs=(w,status,proof,alpha,(ctx.adv,ctx.volatility,ctx.capacity,ctx.locked),ctx.risk,k,k,previous[day])
        row,decision,plan,_=step(account,ids,day,markets(day),basket,inputs)
        ledger.append(row)
        if decision is not None:
            plan['alpha_times_target_active']=plan.expected_alpha*(plan.target_weight-plan.benchmark_weight)
            plan['alpha_times_filled_active']=plan.expected_alpha*(plan.postfill_weight-plan.benchmark_open_weight)
            decision['target_alpha']=plan.alpha_times_target_active.sum()
            decision['postfill_alpha']=plan.alpha_times_filled_active.sum()
            decision['filled_cost_fraction']=row['cost_fraction']
            decision['expected_trade_cost_fraction']=proof.get('expected_cost',float('nan'))
            decision['score_units']='legacy_scaled_score' if mechanism in ('A','D') else 'expected_simple_return_5_sessions'
            decision['one_day_risk_multiplier_input']=ctx.k
            decision['objective_covariance_sessions']=1 if mechanism=='A' else 5
            positions.append(plan);decisions.append(decision)
    return pd.DataFrame(ledger),pd.DataFrame(decisions),pd.concat(positions,ignore_index=True)


def attribution(ledger, passive):
    """Daily exact arithmetic attribution using the same funded passive ledger."""
    x=ledger.set_index('trade_date');y=passive.set_index('trade_date')
    if not x.index.is_unique or not x.index.equals(y.index):
        raise ValueError('Paired daily timestamps required')
    net=x.net_return-y.net_return
    costs=x.cost_fraction-y.cost_fraction
    pnl=lambda v:(v.overnight_pnl_cny+v.intraday_pnl_cny)/(v.prior_stock_cny+v.prior_cash_cny)
    gross=pnl(x)-pnl(y)
    if not np.allclose(gross-costs,net,rtol=0,atol=1e-12):
        raise ValueError('Funded gross-to-net bridge failed')
    return pd.DataFrame(dict(gross_active=gross,incremental_cost=costs,net_active=net))
