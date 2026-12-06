"""Read-only attribution of saved physical ledgers, on total-account capital.

Cash released from restricted collateral is not income. Dividend accrual and
payment cancel through claims, rather than counting the dividend twice.
"""
import numpy as np
import pandas as pd


LONG_KINDS={'long_buy','long_sell'}
SHORT_KINDS={'short_open','cover'}


def indexed_sum(frame,column):
    if frame.empty:return pd.Series(dtype=float,index=pd.MultiIndex.from_arrays([[],[]],names=['trade_date','security_id']))
    return frame.groupby(['trade_date','security_id'])[column].sum()


def attribute(nav,positions,fills,actions,rights,claims,borrow,*,initial_capital=1e8):
    """Split actual net PnL into net long/short inventory and assigned costs.

    Opposing delivery is rejected: splitting a net position after an internal
    stock-claim transfer needs an explicit gross-side transfer convention.
    """
    days=pd.Index(nav.trade_date,name='trade_date');prior=nav.set_index('trade_date').nav.shift().fillna(initial_capital)
    frames=[positions,fills,actions,rights,claims,borrow]
    keys=[]
    for f in frames:
        if not f.empty:keys.append(f[['trade_date','security_id']])
    k=pd.concat(keys,ignore_index=True).drop_duplicates()
    nxt=dict(zip(days[:-1],days[1:]))
    future=k.assign(trade_date=k.trade_date.map(nxt)).dropna(subset='trade_date')
    k=pd.concat([k,future],ignore_index=True).drop_duplicates().sort_values(['security_id','trade_date'])
    out=k.set_index(['trade_date','security_id'])
    for side in ['long','short']:
        out[f'{side}_wealth']=0.;out[f'{side}_cash_flow']=0.;out[f'{side}_fee']=0.;out[f'{side}_slippage']=0.
    if not positions.empty:
        out['long_wealth']=indexed_sum(positions.assign(v=positions.value.clip(lower=0)),'v').reindex(out.index,fill_value=0)
        out['short_wealth']=indexed_sum(positions.assign(v=positions.value.clip(upper=0)),'v').reindex(out.index,fill_value=0)
    if not claims.empty:
        c=claims.copy();stock=c.stock_claim*c.mark
        c['lv']=c.cash_claim.clip(lower=0)+stock.clip(lower=0)+c.subscription_deposit
        c['sv']=c.cash_claim.clip(upper=0)+stock.clip(upper=0)
        for side,col in [('long','lv'),('short','sv')]:out[f'{side}_wealth']+=indexed_sum(c,col).reindex(out.index,fill_value=0)
    if not fills.empty:
        assert fills.kind.isin(LONG_KINDS|SHORT_KINDS).all()
        for side,kinds in [('long',LONG_KINDS),('short',SHORT_KINDS)]:
            f=fills.loc[fills.kind.isin(kinds)].copy();f['flow']=np.where(f.side.eq('sell'),f.notional,-f.notional)
            for dest,col in [('cash_flow','flow'),('fee','fee'),('slippage','slippage')]:
                out[f'{side}_{dest}']+=indexed_sum(f,col).reindex(out.index,fill_value=0)
    if not actions.empty:
        delivery=actions.loc[actions.inventory_delta.fillna(0).ne(0)]
        if {'old_shares','inventory_delta'}<=set(delivery):
            if (delivery.old_shares.fillna(0)*delivery.inventory_delta).lt(0).any():
                raise ValueError('Opposing credited inventory needs a separate internal-transfer convention')
        a=actions.copy();a.cash_delta=a.cash_delta.fillna(0)
        owner=a.record_shares.fillna(0)
        if 'event_id' in a:
            recorded=a.loc[a.record_shares.notna()&a.record_shares.ne(0)].groupby('event_id').record_shares.first()
            owner=owner.where(owner.ne(0),a.event_id.map(recorded).fillna(0))
        if (a.cash_delta.ne(0)&owner.eq(0)).any():raise ValueError('Corporate cash has no recorded owner side')
        for side,keep in [('long',owner.gt(0)),('short',owner.lt(0))]:
            out[f'{side}_cash_flow']+=indexed_sum(a.loc[keep],'cash_delta').reindex(out.index,fill_value=0)
    if not rights.empty:
        r=rights.copy();r.cash_delta=r.cash_delta.fillna(0)
        short=r.phase.eq('borrowed_rights_compensation')
        for side,keep in [('long',~short),('short',short)]:
            out[f'{side}_cash_flow']+=indexed_sum(r.loc[keep],'cash_delta').reindex(out.index,fill_value=0)
    out['borrow_cost']=indexed_sum(borrow,'fee').reindex(out.index,fill_value=0) if not borrow.empty else 0.
    for side in ['long','short']:
        previous=out.groupby(level='security_id',sort=False)[f'{side}_wealth'].shift().fillna(0)
        out[f'{side}_security_pnl']=out[f'{side}_wealth']-previous+out[f'{side}_cash_flow']
        out[f'{side}_net_pnl']=out[f'{side}_security_pnl']-out[f'{side}_fee']-(out.borrow_cost if side=='short' else 0)
    daily=out.groupby(level='trade_date').sum(numeric_only=True).reindex(days,fill_value=0)
    daily['nav']=nav.set_index('trade_date').nav;daily['prior_nav']=prior
    daily['return']=nav.set_index('trade_date')['return']
    daily['pnl_error']=daily.long_net_pnl+daily.short_net_pnl-(daily.nav-prior)
    assert daily.pnl_error.abs().max()<.11,('leg reconciliation',daily.pnl_error.abs().max())
    for side in ['long','short']:daily[f'{side}_contribution']=daily[f'{side}_net_pnl']/prior
    daily['fee_drag']=(daily.long_fee+daily.short_fee)/prior
    daily['borrow_drag']=daily.borrow_cost/prior
    daily['slippage_drag']=(daily.long_slippage+daily.short_slippage)/prior
    daily['fixed_path_prefriction_return']=daily['return']+daily.fee_drag+daily.borrow_drag+daily.slippage_drag
    np.testing.assert_allclose(daily.long_fee+daily.short_fee,nav.set_index('trade_date').fees,atol=.011,rtol=0)
    np.testing.assert_allclose(daily.borrow_cost,nav.set_index('trade_date').borrow_fee,atol=.011,rtol=0)
    np.testing.assert_allclose(daily.long_slippage+daily.short_slippage,nav.set_index('trade_date').slippage,atol=.011,rtol=0)
    return daily.reset_index(),out.reset_index()
