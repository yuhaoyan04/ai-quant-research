"""Past EXCHANGE outstanding-loan scale sensitivity, never a broker locate feed."""
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal,ROUND_FLOOR
import json
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.sleeve_attribution import allocate_integer
from quant_research.intraday_backtest import child_size
from replay_end_to_end_v51 import CTX
from strategy_signals_v63 import predictions_for as base_predictions,portfolio_weights as base_weights

P=ROOT/'data/processed/a_share_borrow_market_v63'
MARKET={};CAL=[];BONUS={};SPEC={};OTHER=();CACHE={}


def load_source():
    if MARKET:return
    r=json.loads((P/'release.json').read_text());assert not r['holdout_accessed'] and not r['historical_broker_inventory_observed']
    assert digest(P/'stock_days.parquet')==r['files'][str((P/'stock_days.parquet').relative_to(ROOT))]
    f=pd.read_parquet(P/'stock_days.parquet',columns=['trade_date','instrument_id','borrow_shares'])
    assert pd.to_datetime(f.trade_date).max()<pd.Timestamp('2025-01-01')
    for day,g in f.groupby('trade_date',sort=True):MARKET[pd.Timestamp(day).date()]=dict(zip(g.instrument_id,g.borrow_shares.astype(int)))
    CAL.extend(d for d,i in sorted(CTX['ordinals'].items(),key=lambda p:p[1]))
    b=defaultdict(lambda:defaultdict(Decimal))
    for e in CTX['physical_distributions']:
        if e.stock_per_share:b[e.security_id][e.ex_date]+=e.stock_per_share
    for sid,rows in b.items():BONUS[sid]=sorted(rows.items())


def set_spec(spec):
    SPEC.clear();SPEC.update(spec);CACHE.clear()


def predictions_for(spec):
    set_spec(spec);return base_predictions(spec)


def prepare_sleeve(targets,refresh):
    global OTHER
    OTHER=tuple(t for i,t in enumerate(targets) if i!=refresh)


def cap(sid,code,day):
    key=(day,sid,code)
    if key in CACHE:return CACHE[key]
    lag=int(SPEC.get('borrow_lag',1));idx=CTX['ordinals'][day]
    source=CAL[idx-lag]
    if source>=day or source not in MARKET:raise ValueError('Historical borrowing scale requires a complete PRIOR session')
    q=int(MARKET[source].get(code,0));mult=Decimal(1)
    for ex,bonus in BONUS.get(sid,()):
        if source<ex<=day:mult*=1+bonus
    quantity=(10**12 if not SPEC.get('capacity_enabled',True) else
              int((Decimal(q)*Decimal(str(SPEC.get('borrow_fraction',.05)))*mult).to_integral_value(rounding=ROUND_FLOOR)))
    result=(quantity,source,q,str(mult));CACHE[key]=result;return result


def eligible(sid,row,day):
    maximum=cap(sid,row.instrument_id,day)[0]
    return child_size(row.instrument_id,'buy',maximum,0,parent=True)>0


def remaining_cap(sid,row,day):
    return max(0,cap(sid,row.instrument_id,day)[0]+sum(t.get(sid,0) for t in OTHER))


def expand_selection(selected,candidates,blocked,rows,day,budget,base_count):
    selected=list(selected);seen=set(selected)|set(blocked);limit=min(200,3*base_count)
    max_weight=min(1,3/base_count)
    def capacity(s):return min(max_weight,remaining_cap(s,rows[s],day)*rows[s].decision_quote/max(budget,1))
    available=sum(capacity(s) for s in selected)
    for sid in candidates:
        if available>=1-1e-10 or len(selected)>=limit:break
        if sid in seen:continue
        seen.add(sid);selected.append(sid);available+=capacity(sid)
    return selected


def waterfill(weights,caps):
    weights=np.maximum(np.asarray(weights,float),0);caps=np.maximum(np.asarray(caps,float),0)
    total=min(1.,float(caps.sum()))
    if not len(weights):return weights
    if caps.sum()<=1:return caps
    base=weights+.05/len(weights)
    lo,hi=0.,1.
    while np.minimum(caps,hi*base).sum()<total:hi*=2
    for _ in range(65):
        mid=(lo+hi)/2
        if np.minimum(caps,mid*base).sum()>total:hi=mid
        else:lo=mid
    w=np.minimum(caps,(lo+hi)/2*base)
    if abs(w.sum()-total)>1e-8:raise ValueError('Known-capacity waterfill failed')
    return w


def portfolio_weights(selected,scores,rows,kind,direction,old_target,budget):
    base=base_weights(selected,scores,rows,kind,direction,old_target,budget)
    if direction>0 or not selected:return base
    day=rows[selected[0]].trade_date;k=SPEC['names_total']//2
    bounds=[min(3/k,remaining_cap(s,rows[s],day)*rows[s].decision_quote/max(budget,1)) for s in selected]
    return waterfill(base,bounds)


def replace_net_target(targets,sid,new_net):
    old_net=sum(t.get(sid,0) for t in targets)
    if new_net==old_net:return
    if new_net>old_net:
        # Reduce negative intentions only, preserving positive other-sleeve legs.
        pos=sum(max(t.get(sid,0),0) for t in targets)
        q=allocate_integer(new_net-pos,[max(0,-t.get(sid,0)) for t in targets])
        for i,t in enumerate(targets):
            if t.get(sid,0)<0:
                if q[i]:t[sid]=int(q[i])
                else:t.pop(sid,None)
    else:
        neg=sum(min(t.get(sid,0),0) for t in targets)
        q=allocate_integer(new_net-neg,[max(0,t.get(sid,0)) for t in targets])
        for i,t in enumerate(targets):
            if t.get(sid,0)>0:
                if q[i]:t[sid]=int(q[i])
                else:t.pop(sid,None)
    assert sum(t.get(sid,0) for t in targets)==new_net


def cap_and_balance_targets(targets,rows,marks,day):
    names={s for t in targets for s in t}
    for sid in names:
        q=sum(t.get(sid,0) for t in targets)
        if q<0:
            maximum=0 if sid not in rows else cap(sid,rows[sid].instrument_id,day)[0]
            if -q>maximum:replace_net_target(targets,sid,-maximum)
    net={s:sum(t.get(s,0) for t in targets) for s in names}
    long=sum(q*marks.get(s,0) for s,q in net.items() if q>0)
    short=sum(-q*marks.get(s,0) for s,q in net.items() if q<0)
    scale=min(1.,short/long) if long>0 else 1.
    for sid,q in net.items():
        if q>0 and scale<1:replace_net_target(targets,sid,int(q*scale))
    return {s:sum(t.get(s,0) for t in targets) for s in names}
