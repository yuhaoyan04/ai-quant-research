"""Independent, read-only reconstruction of the single authorized final replay.

No optimizer, execution engine, account step, or feedback implementation is called.
Only aggregate receipts are public; every exception remains in the audit directory.
"""
import argparse
import hashlib
import json
import pickle
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-final-reserved-20261211-v1'
PUB=ROOT/'analysis'/NAME
DATA=ROOT/'data'/NAME
OUT=ROOT/'analysis/csi1000-final-reserved-independent-audit-20261211-v1'
PANEL=ROOT/'data/csi1000-final-quote-inputs-20261211-v1'
BASE=ROOT/'data/csi1000-final-baseline-inputs-20261211-v1'
MODEL=ROOT/'data/csi1000-final-model-inputs-20261211-v1'
RISK=ROOT/'data/csi1000-final-risk-inputs-20261211-v2'
FAST='csi1000-fast-shape-risk-scales-20261211-v1'
SLOW='csi1000-shape-risk-scales-20261211-v1'
MEAN='hgb_mean_fast20';PASSIVE='passive_weekly'
HEADS=['hgb_cardinal','hgb_blend_cubic']
ARMS=[MEAN,PASSIVE,*[x+'_unscaled' for x in HEADS]]
FIRST,LAST='2025-01-02','2026-11-25'
PLAN_PIN='a7f3dcec4849a8726a3d332f1e900437687cfa8655722a330205926af27871ed'
CNY_TOL=1e-4
WEIGHT_TOL=2e-6


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())


def put(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def close(a,b,label,tol=1e-11,rtol=1e-10,nan=False):
    if not np.allclose(a,b,atol=tol,rtol=rtol,equal_nan=nan):
        x,y=np.asarray(a,float),np.asarray(b,float)
        raise AssertionError((label,float(np.nanmax(np.abs(x-y)))))


def market(q,ids,day):
    """Independently decompose proxy returns and exchange opening price limits."""
    g=q.reindex(ids);r=g.reference_proxy_return.to_numpy(float)
    op,cl,ref=[g[k].to_numpy(float) for k in ['open','close','pre_close']]
    eligible=g.execution_eligible.eq(True).fillna(False).to_numpy(bool)&g.is_st.notna().to_numpy()
    real=eligible&np.isfinite(r)&(op>0)&(cl>0)
    intra=np.divide(cl,op,out=np.ones(len(g)),where=real)
    over=(1+np.nan_to_num(r,nan=0.))/intra
    codes=g.instrument_id.fillna('').astype(str)
    growth=codes.str.startswith(('sh.688','sh.689','sz.30')).to_numpy()
    lim=np.where(growth,.2,np.where(g.is_st.fillna(0).eq(1),.05,.1))
    upper=np.floor(ref*(1+lim)*100+.5+1e-9)/100
    lower=np.floor(ref*(1-lim)*100+.5+1e-9)/100
    return dict(over=over,intra=intra,buy=real&(op<upper-1e-8),sell=real&(op>lower+1e-8),
      cap=np.nan_to_num(g.modeled_volume_capacity.to_numpy(float)*op*.05,nan=0.),missing=~np.isfinite(r),present=ids.isin(q.index))


def fee_components(notional,adv,vol,sells,day):
    """Independent cash fees: inclusive commission, duty, transfer, spread, impact."""
    n=np.asarray(notional,float);valid=np.isfinite(adv)&(adv>0)&np.isfinite(vol)&(vol>=0)
    coefficient=np.divide(.5*np.asarray(vol),np.sqrt(np.maximum(adv,0)),out=np.zeros(len(n)),where=valid)
    handling=.341 if day>='2023-08-28' else .487
    stamp=.0005 if day>='2023-08-28' else .001
    transfer=.1 if day>='2022-04-29' else .2
    return np.array([(3.+handling+.2)*n.sum()/1e4,stamp*n.sum() if sells else 0.,
                     transfer*n.sum()/1e4,3.*n.sum()/1e4,coefficient@n**1.5])


def fill_audit(opening,cash,target_notional,buy,sell,adv,vol,capacity,allowed,day):
    """Check fills against the frozen desired quantity and an independent cash root."""
    change=target_notional-opening;valid=np.isfinite(adv)&(adv>0)&np.isfinite(vol)&(vol>=0)
    maximum=np.where(valid&np.isfinite(capacity),np.minimum(capacity,adv).clip(min=0),0.)
    expected_sells=np.where(allowed['sell'],np.minimum(np.maximum(-change,0),np.minimum(maximum,opening)),0.)
    requested=np.where(allowed['buy'],np.minimum(np.maximum(change,0),maximum),0.)
    close(sell,expected_sells,'independent sell quantities',CNY_TOL,0)
    sale_fees=fee_components(sell,adv,vol,True,day);available=cash+sell.sum()-sale_fees.sum()
    requested_fees=fee_components(requested,adv,vol,False,day)
    linear=requested.sum()+requested_fees[:-1].sum();impact=requested_fees[-1]
    if linear+impact<=available:scale=1.
    else:
        lo,hi=0.,1.
        for _ in range(64):
            mid=(lo+hi)*.5
            if linear*mid+impact*mid**1.5<=available:lo=mid
            else:hi=mid
        scale=lo
    close(buy,requested*scale,'independent funded buy quantities',CNY_TOL,0)
    charges=sale_fees+fee_components(buy,adv,vol,False,day)
    assert (buy>=0).all() and (sell>=0).all() and (buy*sell==0).all()
    after=max(0.,available-(buy.sum()+fee_components(buy,adv,vol,False,day).sum()))
    priced=valid&np.isfinite(capacity);direction=np.where(change>0,allowed['buy'],allowed['sell']);eligible=priced&direction
    diag=dict(desired_cny=np.abs(change).sum(),missing_input_cny=np.abs(change)[~priced].sum(),
      direction_blocked_cny=np.abs(change)[priced&~direction].sum(),
      capacity_blocked_cny=max(0.,np.abs(change)[eligible].sum()-requested.sum()-sell.sum()),
      cash_blocked_cny=max(0.,requested.sum()-buy.sum()),filled_cny=buy.sum()+sell.sum())
    return charges,after,diag


def risk_exposures(c,loc,a,cash,k):
    factor=float(np.square(c['root'][:,loc]@a).sum());specific=float(c['d'][loc]@a**2)
    return dict(variance=factor+specific,factor=factor,specific=specific,base=np.sqrt(252*(factor+specific)),
      used=np.sqrt(252*k*(factor+specific)),share=(np.abs(a).sum()+cash)/2,name=float(np.max(np.abs(a))),
      beta_style=float(c['beta_style'][loc]@a),industry=float(np.max(np.abs(c['h'][loc].T@a))))


def check_plan(g,row,account,c,scores,b,liquid,mkt,k,sk):
    day,arm=row.name;g=g.set_index('security_id',verify_integrity=True);ids=g.index
    current=g.current_weight.to_numpy();w=g.target_weight.to_numpy();post=g.postfill_weight.to_numpy()
    bench=b.reindex(ids).fillna(0).to_numpy();over=g.overnight_factor.to_numpy()
    close(g.benchmark_weight,bench,'reference basket',1e-15)
    bo=bench*over/(bench@over);close(g.benchmark_open_weight,bo,'same-phase opening reference',1e-14)
    assert np.array_equal(g.outside,bench==0)
    loc=pd.Index(c['ids']).get_indexer(ids);assert (loc>=0).all()
    np.testing.assert_array_equal(c['beta_style'],c['beta_style_legacy'])
    assert np.isfinite(c['root']).all() and np.isfinite(c['d']).all() and (c['d']>0).all()
    assert np.asarray(c['h'])[loc].sum(axis=1).tolist()==[1]*len(loc)
    assert c['signal_date']<c['risk_date']<day and row.risk_date==row.signal_date==c['risk_date']
    assert g.risk_date.eq(c['risk_date']).all() and g.signal_date.eq(c['risk_date']).all()
    close(g.risk_multiplier,k,'effective covariance multiplier');close(g.slow_k,sk,'slow multiplier')
    source=scores.reindex(ids)
    for head in HEADS:
        expected=source['alpha_'+head].fillna(0).to_numpy()
        np.testing.assert_array_equal(g['alpha_'+head],expected)
        assert np.array_equal(g['fallback_reason_'+head],source['fallback_reason_'+head].fillna('outside'))
        assert g['model_fit_date_'+head].eq(day[:4]+'-01-01').all()
        assert source.loc[source['alpha_'+head].notna(),'source_model_fit_date_'+head].eq(day[:4]+'-01-01').all()
    assert np.array_equal(g.x_eligible,source.x_eligible.astype('boolean').fillna(False))
    if arm==MEAN:alpha=.5*(source.alpha_hgb_cardinal.fillna(0)+source.alpha_hgb_blend_cubic.fillna(0)).to_numpy()
    elif arm==PASSIVE:alpha=np.zeros(len(g))
    else:alpha=source['alpha_'+arm.removesuffix('_unscaled')].fillna(0).to_numpy()
    np.testing.assert_array_equal(g.expected_alpha,alpha)
    active=arm!=PASSIVE;assert g.optimizer_lock_applies.eq(active).all()
    li=liquid.reindex(ids);close(g.prior_adv_cny,li.adv,'prior ADV',1e-5)
    close(g.prior_volatility,li.vol,'prior daily impact volatility',1e-10,2e-9,True)
    close(g.impact_daily_volatility,li.vol,'impact volatility is not risk-scaled',1e-10,2e-9,True)
    assert np.array_equal(g.locked,li.locked)
    v=mkt.reindex(ids);close(over,v.over,'quote overnight factor',1e-14)
    for side in ['buy','sell']:assert np.array_equal(g[side+'_allowed'],v[side])
    capacity=np.minimum(.05*li.adv.to_numpy(),v.cap.to_numpy());close(g.execution_capacity_cny,capacity,'dual liquidity bound',1e-5)
    pcash=1-w.sum();ecash=float(account.post_trade_cash_cny/(account.post_trade_cash_cny+account.post_trade_stock_cny))
    close(g.planned_cash,pcash,'planned cash');close(g.postfill_cash_weight,ecash,'actual cash')
    p=risk_exposures(c,loc,w-bench,pcash,k);r=risk_exposures(c,loc,post-bo,ecash,k)
    for stage,stats in [('planned',p),('postfill',r)]:
        for metric,mult in [('base_forecast_te',1.),('slow_forecast_te',sk),('forecast_te_used',k)]:
            value=np.sqrt(252*stats['variance']*mult);close(g[stage+'_'+metric],value,stage+metric);close(row[stage+'_'+metric],value,stage+metric)
        for field in ['share','name','beta_style','industry']:
            key=('planned_whole_' if stage=='planned' else 'postfill_')+field;close(row[key],stats[field],key)
    close(row.planned_turnover,np.abs(w-current).sum()/2,'target turnover')
    close(row.outside_weight,post[bench==0].sum(),'postfill outside stock')
    close(row.postfill_stale_risk_weight,post[np.asarray(c['stale'])[loc]].sum(),'stale forecast support')
    assert np.array_equal(g.risk_stale,np.asarray(c['stale'])[loc])
    blocked='retain_actual' in str(row.status)
    objective_error=0.
    if active:
        nav=g.prior_nav_cny.iat[0];trade=w-current
        assert (w[bench==0]<=current[bench==0]+WEIGHT_TOL).all()
        close(w[li.locked],current[li.locked],'locked target',WEIGHT_TOL,0)
        if blocked:np.testing.assert_array_equal(w,current)
        else:
            assert min(w)>=-WEIGHT_TOL and (w<=np.maximum(bench,.01)+WEIGHT_TOL).all()
            assert p['name']<=.004+WEIGHT_TOL and p['share']<=.04+WEIGHT_TOL and p['industry']<=.016+WEIGHT_TOL
            assert abs(p['beta_style'])<=.04+WEIGHT_TOL and p['used']<=.0064+WEIGHT_TOL
            assert -WEIGHT_TOL<=pcash<=.005+WEIGHT_TOL and np.abs(trade).sum()/2<=.15+WEIGHT_TOL
            assert (np.abs(trade)<=.05*np.nan_to_num(li.adv.to_numpy())/nav+WEIGHT_TOL).all()
            expected=fee_components(np.maximum(trade,0)*nav,li.adv.to_numpy(),li.vol.to_numpy(),False,day).sum()/nav
            expected+=fee_components(np.maximum(-trade,0)*nav,li.adv.to_numpy(),li.vol.to_numpy(),True,day).sum()/nav
            close(row.guarded_expected_cost,expected,'funded nonlinear expected fees',1e-8,0)
            assert expected<=pcash+WEIGHT_TOL
            assert row.solver_cone_form=='soc' and max(row.solver_primal_residual,row.solver_dual_residual)<=1e-7
            assert row.solver_economic_objective_gap<=1e-8
            close(row.solver_objective_gap/1e4,row.solver_economic_objective_gap,'duality-gap units',1e-14)
            utility=25*k*p['variance']-alpha@(w-bench)+expected-.0005*(current-bench).sum()/2
            objective_error=abs(row.solver_objective_value/1e4-utility)
            assert objective_error<=1e-8,('objective certificate',day,arm,objective_error)
    else:np.testing.assert_array_equal(w,bench)
    flags=dict(used_risk_breach=r['used']>.008+1e-6,base_risk_breach=r['base']>.008+1e-6,
      whole_share_breach=r['share']>.05+1e-6,whole_name_breach=r['name']>.005+1e-6,
      whole_industry_breach=r['industry']>.02+1e-6,whole_beta_breach=abs(r['beta_style'])>.05+1e-6)
    for field,value in flags.items():assert bool(row[field])==value,(day,arm,field)
    return dict(trade_date=day,strategy=arm,rows=len(g),retain=blocked,outer_breaches=sum(flags.values()),
      objective_error_nav=objective_error,base_factor_variance=p['factor'],base_specific_variance=p['specific'],
      planned_used_te=p['used'],postfill_used_te=r['used'])


def load_quotes(ids):
    cols=['trade_date','available_date','security_id','instrument_id','adjustment_segment','reference_proxy_return','amount',
          'execution_eligible','open','close','pre_close','is_st','modeled_volume_capacity']
    tables=[]
    for year in [2024,2025,2026]:
        q=pd.read_parquet(PANEL/f'year={year}/data.parquet',columns=cols,filters=[('security_id','in',list(ids))])
        q.trade_date=q.trade_date.astype(str);q.available_date=q.available_date.astype(str);tables.append(q)
    q=pd.concat(tables,ignore_index=True);calendar=pd.Index(sorted(q.trade_date.unique()));assert calendar[-1]==LAST
    following=dict(zip(calendar[:-1],calendar[1:]));timely=q.available_date.le(q.trade_date.map(following).fillna(''))
    def grid(key):return q.assign(v=q[key].where(timely)).pivot(index='trade_date',columns='security_id',values='v').reindex(index=calendar,columns=ids)
    adv=grid('amount').rolling(20,min_periods=20).mean().fillna(0)
    segment=grid('adjustment_segment');vol=grid('reference_proxy_return').rolling(60,min_periods=60).std().where(segment.eq(segment.shift(60)))
    return {d:g.set_index('security_id',verify_integrity=True) for d,g in q.groupby('trade_date')},calendar,adv,vol


def opening_audit(states,quotes):
    source={MEAN:('csi1000-consensus-portfolios-20261211-v1',MEAN),PASSIVE:('csi1000-consensus-portfolios-20261211-v1',PASSIVE),
            **{h+'_unscaled':('csi1000-alpha-shape-portfolios-20261211-v1',h) for h in HEADS}}
    errors={}
    for arm,(pkg,oldarm) in source.items():
        path=ROOT/'data'/pkg/f'plans/{oldarm}/2024/data.parquet'
        bound=read(ROOT/'analysis'/pkg/'summary.json')['private_parts_sha256'];assert digest(path)==bound[f'plans/{oldarm}/2024/data.parquet']
        g=pd.read_parquet(path,filters=[('trade_date','=','2024-12-30')]).set_index('security_id')
        h=g.postfill_weight.to_numpy()*g.postfill_nav_cny.iat[0]
        h*=market(quotes['2024-12-30'],g.index,'2024-12-30')['intra']
        d=market(quotes['2024-12-31'],g.index,'2024-12-31');h*=d['over']*d['intra']
        target=states.loc[states.strategy.eq(arm)].set_index('security_id')
        close(target.stock_cny.reindex(g.index),h,'independent December31 carried stocks',CNY_TOL,0)
        extra=target.loc[~target.index.isin(g.index),'stock_cny'];assert (np.abs(extra)<=CNY_TOL).all()
        close(target.cash_cny,g.postfill_cash_cny.iat[0],'carried cash',CNY_TOL,0)
        errors[arm]=float(np.max(np.abs(target.stock_cny.reindex(g.index)-h)))
    return errors


def observation(book,q,day,after):
    s=q.reindex(book['ids']);present=book['ids'].isin(q.index);r=s.reference_proxy_return.to_numpy(float)
    avail=s.available_date.fillna('').astype(str).to_numpy();bad=present&(~np.isfinite(r)|(r<=-1));adopted=present&~bad
    no_time=adopted&np.isin(avail,['','NaT']);absent=~present;a=book['a'];receipt=max(avail[adopted&~no_time],default='')
    known=max(after,receipt) if after else '';z=float(a@np.where(absent,0.,r)) if not bad.any() else np.nan
    valid=bool(known and known<=LAST and not (bad.any() or no_time.any()))
    return dict(source_arm=book['arm'],source_decision_date=book['day'],source_risk_date=book['risk_date'],
      label_day=day,z_proxy=z,raw_forecast_variance=book['vf'],label_known_date=known,proxy_available=valid,
      strict_available=valid and not absent.any(),unknown_legs=int(absent.sum()),unknown_abs_weight=float(np.abs(a[absent]).sum()),
      unknown_signed_weight=float(a[absent].sum()),invalid_existing_row_legs=int(bad.sum()),missing_availability_legs=int(no_time.sum()),
      maximum_adopted_quote_available_date=receipt)


def calibration_audit(books,quotes,calendar,risks,plans,decisions):
    """Rebuild new/bridged labels, all new slow/fast coefficients without clock code."""
    olddaily=pd.read_csv(ROOT/'analysis'/FAST/'source_daily_proxy.csv',float_precision='round_trip',keep_default_na=False)
    olddaily=olddaily.loc[olddaily.source_arm.isin(HEADS)&olddaily.label_day.between('2023-01-01','2024-12-30')].copy()
    for col in ['z_proxy','raw_forecast_variance']:olddaily[col]=olddaily[col].map(lambda x:float(x) if x!='' else np.nan)
    oldwindows=pd.read_csv(ROOT/'analysis'/SLOW/'reference_windows.csv',float_precision='round_trip',keep_default_na=False)
    oldwindows=oldwindows.loc[oldwindows.source_arm.isin(HEADS)&oldwindows.source_decision_date.ge('2023-01-01')].copy()
    pending=oldwindows.loc[oldwindows.calendar_next_known.eq('')]
    oldbook=pd.read_parquet(ROOT/'data'/FAST/'reference_books.parquet')
    allbooks={}
    for r in pending.itertuples():
        g=oldbook.loc[oldbook.source_arm.eq(r.source_arm)&oldbook.source_decision_date.eq(r.source_decision_date)&oldbook.active_weight.ne(0)]
        allbooks[(r.source_arm,r.source_decision_date)]=dict(ids=pd.Index(g.security_id),a=g.active_weight.to_numpy(),vf=float(r.forecast_variance),arm=r.source_arm,day=r.source_decision_date,risk_date=r.source_risk_date)
    for day,arm in sorted(plans):
        if not arm.endswith('_unscaled'):continue
        head=arm.removesuffix('_unscaled')
        g=books.loc[books.source_arm.eq(head)&books.source_decision_date.eq(day)]
        p=plans[(day,head+'_unscaled')].set_index('security_id');a=p.target_weight-p.benchmark_weight;a=a.loc[a.ne(0)]
        assert set(g.security_id)==set(a.index);close(g.set_index('security_id').active_weight.reindex(a.index),a,'reference full active book',1e-15)
        c=risks[day];loc=pd.Index(c['ids']).get_indexer(g.security_id);assert (loc>=0).all();signed=g.active_weight.to_numpy()
        vf=float(np.square(c['root'][:,loc]@signed).sum()+c['d'][loc]@signed**2)
        close(g.raw_forecast_variance,vf,'source raw covariance forecast',1e-15)
        assert g.source_risk_date.eq(c['risk_date']).all()
        allbooks[(head,day)]=dict(ids=pd.Index(g.security_id),a=signed,vf=float(g.raw_forecast_variance.iat[0]) if len(g) else 0.,arm=head,day=day,risk_date=c['risk_date'])
    assert len(allbooks)==204
    fullcal=pd.Index(pd.read_csv(BASE/'calendar.csv',dtype=str).trade_date);fullcal=fullcal[fullcal<=LAST]
    next_day=dict(zip(fullcal[:-1],fullcal[1:]));labels=[];windows=[]
    for head in HEADS:
        choices=sorted(day for h,day in allbooks if h==head)
        for day in fullcal[fullcal>='2024-12-31']:
            prior=[d for d in choices if d<day];book=allbooks[(head,prior[-1])]
            labels.append(observation(book,quotes[day],day,next_day.get(day,'')))
    for (head,day),book in allbooks.items():
        i=fullcal.get_loc(day);future=fullcal[i+1:i+21]
        obs=[observation(book,quotes[d],d,next_day.get(d,'')) for d in future]
        end=str(future[-1]) if len(future) else '';complete=len(future)==20
        vr=float(np.var([x['z_proxy'] for x in obs],ddof=1)) if complete else np.nan
        known=max((x['label_known_date'] for x in obs),default='') if complete and next_day.get(end,'') else ''
        ok=complete and bool(known) and all(x['proxy_available'] for x in obs) and np.isfinite(vr) and vr>0
        windows.append(dict(source_arm=head,source_decision_date=day,source_risk_date=book['risk_date'],label_start=str(future[0]) if len(future) else '',label_end=end,
          available_sessions=len(future),label_available_date=known if complete else '',forecast_variance=book['vf'],realized_variance_proxy=vr,
          proxy_available=ok,strict_available=ok and all(x['strict_available'] for x in obs),unknown_leg_days=sum(x['unknown_legs'] for x in obs),unknown_abs_weight_day_sum=sum(x['unknown_abs_weight'] for x in obs)))
    labels=pd.DataFrame(labels);windows=pd.DataFrame(windows)
    given=pd.read_parquet(DATA/'daily_reference_labels.parquet').set_index(['source_arm','label_day']).sort_index()
    actual=labels.set_index(['source_arm','label_day']).sort_index();assert len(actual)==len(given)==920
    for col in actual:
        if pd.api.types.is_numeric_dtype(actual[col]):close(given[col],actual[col],'daily source label '+col,1e-13,1e-10,True)
        else:assert np.array_equal(given[col].fillna(''),actual[col].fillna('')),col
    givenw=pd.read_parquet(DATA/'slow_reference_windows.parquet').set_index(['source_arm','source_decision_date']).sort_index()
    actualw=windows.set_index(['source_arm','source_decision_date']).sort_index();assert len(givenw)==len(actualw)==204
    for col in ['source_risk_date','label_start','label_end','label_available_date','available_sessions','forecast_variance','realized_variance_proxy','proxy_available','strict_available']:
        if pd.api.types.is_numeric_dtype(actualw[col]):close(givenw[col],actualw[col],'NEXT20 '+col,1e-13,1e-10,True)
        else:assert np.array_equal(givenw[col].fillna(''),actualw[col].fillna('')),col
    oldwindows=oldwindows.loc[~oldwindows.calendar_next_known.eq('')]
    for col in ['forecast_variance','realized_variance_proxy','unknown_leg_days','unknown_abs_weight_day_sum']:oldwindows[col]=oldwindows[col].map(lambda x:float(x) if x!='' else np.nan)
    slow=pd.concat([oldwindows,windows],ignore_index=True);daily=pd.concat([olddaily,labels],ignore_index=True)
    reported=pd.read_csv(PUB/'reference_scales.csv',float_precision='round_trip',keep_default_na=False).set_index(['trade_date','source_arm'])
    results={};records=[]
    for day in sorted(decisions.index.get_level_values(0).unique()):
        rd=risks[day]['risk_date'];rp=fullcal.get_loc(rd);left=fullcal[max(0,rp-252):rp];cutoff=str((pd.Timestamp(day)-pd.Timedelta(days=364)).date())
        for head in HEADS:
            q=slow.loc[slow.source_arm.eq(head)&slow.source_decision_date.ge(cutoff)&slow.source_decision_date.lt(day)&slow.proxy_available&slow.label_available_date.ne('')&slow.label_available_date.lt(day)&slow.label_end.lt(rd)]
            n=len(q);svr=float(q.realized_variance_proxy.sum());svf=float(q.forecast_variance.sum());sk=(26+n*svr/svf)/(26+n) if n>=13 else 1.
            f=daily.loc[daily.source_arm.eq(head)&daily.label_day.isin(left)&daily.proxy_available&daily.label_known_date.ne('')&daily.label_known_date.lt(day)]
            count=len(f);rho=np.nan;vp=vr=mu=np.nan;neff=0.;sq=0.;available=False
            if count:
                ages=np.array([rp-1-fullcal.get_loc(d) for d in f.label_day]);w=2.**(-ages/20);w/=w.sum();sq=float(w@w);neff=1/sq
                z=f.z_proxy.to_numpy(float);mu=float(w@z);vp=float(w@f.raw_forecast_variance.to_numpy(float));vr=float(w@(z-mu)**2/(1-sq))
                if count>=60 and np.isfinite(vr) and vr>0 and np.isfinite(vp) and vp>0:rho=vr/vp;available=np.isfinite(rho) and rho>0
            effective=max(sk,rho) if available else sk;row=reported.loc[(day,head)]
            assert int(row.half_life)==20 and row.variant==head+'_fast20'
            for key,value in [('slow_k',sk),('effective_k',effective),('n',count),('slow_n',n),('slow_sum_vr',svr),('slow_sum_vf',svf),('n_eff',neff),('sum_w_squared',sq),('weighted_mean_z',mu),('v_real',vr),('v_pred',vp)]:close(float(row[key]),value,'independent calibration '+key,1e-12,1e-10,True)
            assert str(row.risk_date)==rd and bool(row.fast_available)==available
            assert str(row.slow_last_end)==str(q.label_end.max()) and str(row.slow_last_known)==str(q.label_available_date.max())
            assert str(row.last_label_day)==str(f.label_day.max()) and str(row.last_known_date)==str(f.label_known_date.max())
            assert f.label_day.lt(rd).all() and f.label_known_date.lt(day).all()
            close(float(row.fast_ratio) if row.fast_ratio!='' else np.nan,rho,'EWMA ratio',1e-12,1e-10,True)
            results[(day,head)]=(effective,sk);records.append(dict(trade_date=day,source_arm=head,n=count,slow_n=n,k_error=abs(float(row.effective_k)-effective)))
    return results,pd.DataFrame(records),dict(daily_rows=len(actual),window_rows=len(actualw),right_censored=int((~actualw.proxy_available).sum()))


def run():
    mf=read(PUB/'manifest.json');assert mf['protocol_sha256']==PLAN_PIN
    for f,h in mf['files_sha256'].items():assert digest(PUB/f)==h,f
    for f,h in mf['private_files_sha256'].items():assert digest(DATA/f)==h,f
    lock=read(PUB/'inputs-v2.json')
    assert digest(PUB/'inputs-v2.json')=='13267b61a1a36586b860f28e018d6bc87e173bcef795bb194bc22e735760ece1'
    registration=read(ROOT/'analysis/csi1000-final-freeze-20261211-v1/attempt-001.json')
    assert registration['inputs_sha256']==digest(PUB/'inputs-v2.json') and registration['protocol_sha256']==PLAN_PIN
    for p,h in lock['files_sha256'].items():assert digest(p)==h,p
    assert digest(ROOT/'analysis/csi1000-final-freeze-20261211-v1/protocol.json')==PLAN_PIN
    daily=pd.read_parquet(DATA/'daily_all.parquet');dec=pd.read_parquet(DATA/'decisions_all.parquet').set_index(['trade_date','strategy'],verify_integrity=True)
    assert len(daily)==1836 and set(daily.strategy)==set(ARMS) and len(dec)==392
    calendar=pd.Index(pd.read_csv(BASE/'test_calendar.csv',dtype=str).trade_date);assert len(calendar)==459
    states=pd.read_parquet(DATA/'replayed_opening_state.parquet');bm=pd.read_parquet(BASE/'weekly_benchmark.parquet')
    baskets={d:g.set_index('security_id').benchmark_weight.sort_index() for d,g in bm.groupby('trade_date')}
    ids=pd.Index(sorted(set(bm.security_id)|set(states.security_id)))
    quotes,qcalendar,adv,vol=load_quotes(ids);opening_errors=opening_audit(states,quotes)
    with (RISK/'risk_contexts.pkl').open('rb') as f:risks=pickle.load(f)
    scores=pd.read_parquet(MODEL/'scores.parquet').set_index(['trade_date','security_id'])
    plans={}
    for arm in ARMS:
        for year in [2025,2026]:
            p=pd.read_parquet(DATA/f'plans/{arm}/{year}/data.parquet')
            assert p.strategy.eq(arm).all()
            for day,g in p.groupby('trade_date'):plans[(day,arm)]=g
    assert len(plans)==392
    books=pd.read_parquet(DATA/'reference_books.parquet')
    scales,scale_receipt,clock_report=calibration_audit(books,quotes,qcalendar,risks,plans,dec)
    ledger=daily.set_index(['trade_date','strategy'],verify_integrity=True);records=[];cash_records=[];errors={}
    for arm in ARMS:
        seed=states.loc[states.strategy.eq(arm)].set_index('security_id');h=seed.stock_cny.reindex(ids).fillna(0).to_numpy();cash=float(seed.cash_cny.iat[0]);basket=baskets['2024-12-30']
        worst={col:0. for col in daily if col not in ['trade_date','strategy']}
        for day in calendar:
            row=ledger.loc[(day,arm)];prior=float(h.sum()+cash);prior_stock=h.sum();prior_cash=cash;m=market(quotes[day],ids,day)
            invalid_existing=m['present']&m['missing'];assert not (h[invalid_existing]>0).any()
            opening=h*m['over'];open_nav=opening.sum()+cash;buy=sell=np.zeros(len(ids));fees=np.zeros(5)
            if (day,arm) in plans:
                basket=baskets[day];g=plans[(day,arm)].set_index('security_id');gl=ids.get_indexer(g.index);assert (gl>=0).all()
                close(g.current_weight,h[gl]/prior,'true prior close holdings',1e-12)
                assert np.abs(h[~ids.isin(g.index)]).sum()<=CNY_TOL
                close(g.prior_nav_cny,prior,'prior NAV',CNY_TOL,0);close(g.prior_cash_cny,cash,'prior cash',CNY_TOL,0)
                close(g.current_open_weight,opening[gl]/open_nav,'actual opening holdings',1e-12)
                for key,value in [('over',m['over']),('cap',m['cap']),('buy',m['buy']),('sell',m['sell'])]:
                    if key=='over':mkt=pd.DataFrame(index=ids)
                    mkt[key]=value
                stamp=qcalendar[qcalendar.get_loc(day)-1];previous=quotes[stamp].reindex(ids)
                locked=~(previous.execution_eligible.eq(True).fillna(False).to_numpy(bool)&previous.is_st.notna().to_numpy())|~np.isfinite(vol.loc[stamp])|~np.isfinite(adv.loc[stamp])|(adv.loc[stamp]<=0)
                liquidity=pd.DataFrame(dict(adv=adv.loc[stamp],vol=vol.loc[stamp],locked=locked),index=ids)
                dr=dec.loc[(day,arm)];k=max(scales[(day,x)][0] for x in HEADS) if arm==MEAN else 1.;sk=max(scales[(day,x)][1] for x in HEADS) if arm==MEAN else 1.
                rec=check_plan(g.reset_index(),dr,row,risks[day],scores.loc[day],basket,liquidity,mkt,k,sk);records.append(rec)
                for head in HEADS:
                    close(dr[head+'_effective_k'],scales[(day,head)][0],'head effective multiplier');close(dr[head+'_slow_k'],scales[(day,head)][1],'head slow multiplier')
                buy=np.zeros(len(ids));sell=np.zeros(len(ids));buy[gl]=g.buy_cny;sell[gl]=g.sell_cny
                w=np.zeros(len(ids));w[gl]=g.target_weight
                target=opening.copy() if rec['retain'] else w*prior*m['over']
                capacity=np.minimum(.05*adv.loc[stamp].to_numpy(),m['cap'])
                fees,cash,diag=fill_audit(opening,cash,target,buy,sell,adv.loc[stamp].to_numpy(),vol.loc[stamp].to_numpy(),capacity,m,day)
                for key,value in diag.items():close(dr[key],value,'execution notional partition '+key,CNY_TOL,0)
                close(dr.open_nav_cny,open_nav,'open decision NAV',CNY_TOL,0)
                post=opening+buy-sell;postnav=post.sum()+cash
                close(g.postfill_weight,post[gl]/postnav,'actual postfill stocks',1e-12);close(g.postfill_nav_cny,postnav,'postfill NAV',CNY_TOL,0);close(g.postfill_cash_cny,cash,'funded cash',CNY_TOL,0)
                active=arm!=PASSIVE
                if active:
                    assert np.max((buy+sell)[liquidity.locked]/(prior*m['over'][liquidity.locked]),initial=0)<=WEIGHT_TOL
                    outside=~ids.isin(basket.index);assert np.max(buy[outside]/(prior*m['over'][outside]),initial=0)<=WEIGHT_TOL
            post=opening+buy-sell;h=post*m['intra'];nav=h.sum()+cash
            values=dict(nav=nav,net_return=nav/prior-1,prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,opening_stock_cny=opening.sum(),
              buy_cny=buy.sum(),sell_cny=sell.sum(),fees_cny=fees.sum(),post_trade_stock_cny=post.sum(),post_trade_cash_cny=cash,
              close_stock_cny=h.sum(),overnight_pnl_cny=opening.sum()-prior_stock,intraday_pnl_cny=h.sum()-post.sum(),
              turnover_one_way=(buy.sum()+sell.sum())/prior/2,cost_fraction=fees.sum()/prior,cash_weight=cash/nav,
              outside_weight=h[~ids.isin(basket.index)].sum()/nav,missing_held_return_weight=(opening/m['over'])[m['missing']].sum()/prior)
            for col,value in values.items():
                difference=abs(row[col]-value);worst[col]=max(worst[col],float(difference));close(row[col],value,'daily '+col,CNY_TOL if col.endswith('_cny') or col=='nav' else 1e-12,0)
            assert cash>=-CNY_TOL and np.min(h)>=-CNY_TOL and fees.sum()>=0
            cash_records.append(dict(strategy=arm,trade_date=day,fee_error_cny=abs(row.fees_cny-fees.sum()),pnl_error_cny=abs(nav-(prior+values['overnight_pnl_cny']+values['intraday_pnl_cny']-fees.sum()))))
        errors[arm]=worst
    result=pd.DataFrame(records);assert len(result)==392
    result.to_csv(OUT/'decisions.csv',index=False,mode='x');pd.DataFrame(cash_records).to_csv(OUT/'accounting.csv',index=False,mode='x');scale_receipt.to_csv(OUT/'calibration.csv',index=False,mode='x')
    receipt=dict(passed=True,study_manifest_sha256=digest(PUB/'manifest.json'),audit_source_sha256=digest(Path(__file__)),protocol_sha256=PLAN_PIN,
      accounts=4,account_days=1836,decision_groups=392,stock_rows=int(result.rows.sum()),initial_state_max_errors_cny=opening_errors,
      retained_decisions=int(result.retain.sum()),outer_breach_flags=int(result.outer_breaches.sum()),maximum_objective_error_nav=float(result.objective_error_nav.max()),
      ledger_max_errors=errors,calibration=clock_report,maximum_k_error=float(scale_receipt.k_error.max()),private_files_sha256=mf['private_files_sha256'],
      independence='Quote marks, directional limits, funded fills, fee schedule, factor/specific risk and slow/EWMA coefficients reconstructed without calling producer optimizer/account/execution/feedback code',
      limitations='Audit validates the frozen proxy and stated execution model, not economic delisting recovery, actual auction fills, impact realism, historical index publication time, or live trading admission.')
    put(OUT/'receipt.json',receipt)
    put(OUT/'manifest.json',dict(passed=True,study_manifest_sha256=receipt['study_manifest_sha256'],source_sha256=digest(Path(__file__)),files_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:
        m=read(OUT/'manifest.json');assert m['passed'] and m['source_sha256']==digest(Path(__file__))
        for f,h in m['files_sha256'].items():assert digest(OUT/f)==h
        assert digest(PUB/'manifest.json')==m['study_manifest_sha256'];print('PASS final reserved private audit receipts')
    else:
        OUT.mkdir(exist_ok=False,parents=True)
        try:
            with threadpool_limits(limits=1):run()
        except BaseException:
            with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
