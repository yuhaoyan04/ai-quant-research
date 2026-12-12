"""Independent raw-ledger invariants and performance metrics, active under -O."""
import numpy as np
import pandas as pd
from quant_research.strict_integrity import require


def close(a,b,message,tol=1e-6):
    a=np.asarray(a,float);b=np.asarray(b,float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),message+' shape/nonfinite')
    error=float(np.max(np.abs(a-b),initial=0))
    require(error<=tol,message+': '+str(error));return error


def metrics(nav,dates,initial=1e8):
    v=np.asarray(nav,float);d=pd.DatetimeIndex(dates)
    require(len(v)>1 and len(v)==len(d) and np.isfinite(v).all() and (v>0).all() and d.is_unique and d.is_monotonic_increasing,'Invalid metric input')
    r=v/np.r_[initial,v[:-1]]-1;elapsed=(d[-1]-d[0]).days;require(elapsed>0,'Zero elapsed calendar')
    wealth=np.r_[initial,v];draw=1-wealth/np.maximum.accumulate(wealth);dd=float(draw.max());sd=float(r.std(ddof=1))
    growth=float(np.expm1(np.log(v[-1]/initial)*365.25/elapsed))
    return dict(sharpe=float(r.mean()/sd*np.sqrt(252)) if sd>0 else 0.,cagr=growth,max_drawdown=dd,calmar=growth/dd if dd>0 else None)


def reconcile(nav,pos,fills,claims,flows,sleeves):
    require(nav.trade_date.is_unique and nav.trade_date.is_monotonic_increasing,'Duplicate or unordered NAV dates')
    from quant_research.portfolio_development_v89 import development_scope
    from quant_research.ingest import ROOT
    development_scope(ROOT/'config/development_v89.yaml',str(nav.trade_date.min()),str(nav.trade_date.max()))
    require(not pos.duplicated(['trade_date','security_id']).any(),'Duplicate position identity')
    dates=nav.trade_date;prior=np.r_[1e8,nav.nav.to_numpy()[:-1]]
    e={};e['returns']=close(nav['return'],nav.nav.to_numpy()/prior-1,'Daily return',1e-12)
    e['position_value']=close(pos.value,pos.shares*pos.mark,'Position value',2e-6)
    close(pos[[f'sleeve_{i}_shares' for i in range(5)]].sum(axis=1),pos.shares,'Sleeve inventory',0)
    equity=pos.groupby('trade_date').value.sum().reindex(dates,fill_value=0).to_numpy()
    claim=np.zeros(len(dates)) if claims.empty else (claims.assign(v=claims.cash_claim+claims.stock_claim*claims.mark+claims.subscription_deposit).groupby('trade_date').v.sum().reindex(dates,fill_value=0).to_numpy())
    e['nav']=close(nav.nav,nav.cash+equity+claim,'Cash+stock+claims NAV',1e-4)
    for column in ['nav','cash']:close(sleeves.groupby('trade_date')[column].sum().reindex(dates),nav[column],'Sleeve '+column,1e-4)
    require(not sleeves.duplicated(['trade_date','sleeve']).any() and sleeves.groupby('trade_date').size().eq(5).all(),'Missing/duplicate sleeves')
    close(sleeves.groupby('trade_date').return_contribution.sum().reindex(dates),nav['return'],'Sleeve return attribution',1e-10)
    e['pnl']=close(nav.nav-prior,nav.overnight_pnl+nav.intraday_pnl+nav.corporate_action_pnl-nav.fees-nav.borrow_fee,'Overnight+intraday+actions-cost PnL',.1)
    if not fills.empty:
        require((fills.signal_date<fills.trade_date).all(),'Same-day/future factor execution')
        require((pd.to_datetime(fills.reference_at)<=pd.to_datetime(fills.submitted_at)).all() and (pd.to_datetime(fills.submitted_at)<=pd.to_datetime(fills.fill_at)).all(),'Execution clock order')
        require((fills.shares>0).all() and (fills.shares%1==0).all() and fills.side.isin(['buy','sell']).all(),'Invalid fill quantity/side')
        close(fills.old_shares+np.where(fills.side.eq('buy'),fills.shares,-fills.shares),fills.new_shares,'Per-fill inventory',0)
        close(fills.fee,fills.commission+fills.stamp+fills.transfer+fills.fixed_fee,'Fee components',.011)
        close(fills.notional,fills.fill_price*fills.shares,'Fill notional',.011)
        close(fills.cash_after-fills.cash_before,np.where(fills.side.eq('buy'),-fills.notional,fills.notional)-fills.fee,'Per-fill cash',.011)
        close(fills.groupby('trade_date').fee.sum().reindex(dates,fill_value=0),nav.fees,'Daily fees',1e-6)
    cashflow=np.zeros(len(dates)) if flows.empty else flows.groupby('trade_date').cash_delta.sum().reindex(dates,fill_value=0).to_numpy()
    traded=np.zeros(len(dates)) if fills.empty else fills.assign(v=np.where(fills.side.eq('buy'),-fills.notional,fills.notional)-fills.fee).groupby('trade_date').v.sum().reindex(dates,fill_value=0).to_numpy()
    e['cash']=close(nav.cash,np.r_[1e8,nav.cash.to_numpy()[:-1]]+traded+cashflow-nav.borrow_fee,'Daily cash conservation',.031)
    # Reconstruct the entire inventory transition from fills and actual deliveries.
    delta=fills.assign(delta=np.where(fills.side.eq('buy'),fills.shares,-fills.shares))[['trade_date','security_id','delta']] if not fills.empty else pd.DataFrame(columns=['trade_date','security_id','delta'])
    if not flows.empty:delta=pd.concat([delta,flows[['trade_date','security_id','inventory_delta']].rename(columns={'inventory_delta':'delta'})],ignore_index=True)
    delta=delta.groupby(['security_id','trade_date']).delta.sum().sort_index().groupby(level=0).cumsum()
    observed=pos.set_index(['security_id','trade_date']).shares
    index=delta.index.union(observed.index);expected=delta.reindex(index).groupby(level=0).ffill().fillna(0)
    close(expected.to_numpy(),observed.reindex(index,fill_value=0).to_numpy(),'Complete inventory transition',0)
    return e
