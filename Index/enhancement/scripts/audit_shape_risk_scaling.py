"""Independently check shape-specific matured variance estimates and funded portfolios."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_alpha_shapes import transfer
from audit_oldsignal_refinement import holdings
from audit_supervised_quote_study import ANALYSIS,DATA,decision_market,put,read_json
from audit_weekly_subsets_independent import digest,near

SCALE='csi1000-shape-risk-scales-20261211-v1'
STUDY='csi1000-shape-risk-portfolios-20261211-v1'
PARENT='csi1000-alpha-shape-portfolios-20261211-v1'
SHAPES='csi1000-alpha-shapes-20261211-v1'
OUT=ANALYSIS/'csi1000-shape-risk-independent-audit-20261211-v1'
PARENT_PIN='444b7e0abc411b93eb596b20eee35a7cab4abad015a92fce4aec29074cbb2f77'
SHAPE_PIN='ee9bfa0d3a62a845e3978e3acaf0b7cd546a48ec75cc167b3d3b30988fb8a0e4'
ARMS=['ridge_cardinal','hgb_cardinal','old_cubic','hgb_blend_cubic']
CONTROLS=['passive_weekly','raw_old_guarded',*ARMS]
KEYS=['trade_date','security_id']


def risk_inputs():
    path=DATA/'fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
    assert digest(path)=='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'
    with path.open('rb') as f:return pickle.load(f)


def calendar_returns():
    root=DATA/'causal-adjusted-quotes-20261210-v1'
    assert digest(root/'manifest.json')=='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
    pins={v['year']:v['sha256'] for v in read_json(root/'manifest.json')['years']}
    parts=[]
    for year in range(2019,2025):
        file=root/f'year={year}/data.parquet';assert digest(file)==pins[year]
        data=pq.ParquetFile(file).read(columns=['trade_date','security_id','available_date','reference_proxy_return','observed_trade']).to_pandas()
        if year==2019:data=data.loc[data.trade_date.ge('2019-12-01')]
        parts.append(data)
    q=pd.concat(parts,ignore_index=True)
    del parts
    calendar=pd.DatetimeIndex(sorted(q.trade_date.unique()));following=dict(zip(calendar[:-1],calendar[1:]))
    q['avail_ordinal']=(q.available_date.to_numpy(dtype='datetime64[D]')-np.datetime64('1970-01-01')).astype('timedelta64[D]').astype('int64')
    ret=q.pivot(index='trade_date',columns='security_id',values='reference_proxy_return')
    receipt=q.pivot(index='trade_date',columns='security_id',values='avail_ordinal')
    assert np.array_equal(ret.index.to_numpy(dtype='datetime64[D]'),calendar.to_numpy(dtype='datetime64[D]'))
    trade=q.pivot(index='trade_date',columns='security_id',values='observed_trade').eq(True)
    return calendar,ret,receipt,trade


def books(reference_path=None):
    assert digest(ANALYSIS/PARENT/'manifest.json')==PARENT_PIN
    risk=risk_inputs();parent=read_json(ANALYSIS/PARENT/'summary.json')
    calendar,returns,dates,trades=calendar_returns();daily=returns.to_numpy();avail=dates.to_numpy();traded=trades.to_numpy();all_ids=returns.columns
    rows=[]
    for arm in ARMS:
        for yr in range(2020,2025):
            file=f'plans/{arm}/{yr}/data.parquet';path=DATA/PARENT/file
            assert digest(path)==parent['private_parts_sha256'][file]
            cols=['trade_date','security_id','benchmark_weight','target_weight']
            table=pq.ParquetFile(path).read(columns=cols).to_pandas()
            if reference_path is not None:
                keys=['trade_date','security_id']
                transformed=pd.read_parquet(reference_path,filters=[('source_arm','=',arm),
                    ('source_decision_date','>=',str(yr)),('source_decision_date','<',str(yr+1))]).rename(columns={'source_decision_date':'trade_date'})
                a=transformed.sort_values(keys).reset_index(drop=True);b=table.sort_values(keys).reset_index(drop=True)
                pd.testing.assert_frame_equal(a[cols],b[cols],check_exact=True)
                assert np.array_equal(a.active_weight,b.target_weight-b.benchmark_weight)
                assert np.array_equal(a.source_risk_date,a.trade_date.map(lambda date:risk[date]['risk_date']))
            for date,g in table.groupby('trade_date'):
                t=pd.Timestamp(date);pos=calendar.get_loc(t)
                a=(g.target_weight-g.benchmark_weight).to_numpy()
                c=risk[date];loc=c['ids'].get_indexer(g.security_id)
                assert (loc>=0).all() and c['signal_date']<c['risk_date']<date
                f=c['root'][:,loc]@a
                vf=float(f@f+(a*a)@c['d'][loc])
                columns=all_ids.get_indexer(g.security_id);assert (columns>=0).all()
                record=dict(trade_date=date,arm=arm,risk_date=c['risk_date'],forecast_variance=vf,
                    gross_active=float(np.abs(a).sum()),first_label='',last_label='',known='',realized_variance=np.nan,
                    missing_gross_active_max=np.nan,missing_gross_active_mean=np.nan,missing_weight_fraction_max=np.nan,
                    lost_security_days=0)
                if pos+1<len(calendar):
                    window=daily[pos+1:pos+21][:,columns]
                    missing=~np.isfinite(window)
                    unknown_mass=missing@np.abs(a)
                    receipts=avail[pos+1:pos+21][:,columns]
                    absent=np.isnan(receipts);existing_invalid=missing&~absent&(a!=0)
                    unknown=missing&(a!=0)
                    assert not existing_invalid.any(),'Present but invalid quote cannot be treated as an absent-row valuation carry'
                    losses=np.where(absent,0.,window)[:,a!=0]@a[a!=0]
                    assert np.isfinite(losses).all()
                    unknown_signed=unknown@a
                    observed=(~missing)&(a!=0)
                    max_date=(np.datetime64('1970-01-01')+np.timedelta64(int(np.nanmax(receipts[observed])),'D')) if observed.any() else calendar[pos+21]
                    assert (receipts[observed]>0).all(),'Present reference quote lacks a valid availability date'
                    known=max(calendar[pos+21],pd.Timestamp(max_date)).date().isoformat() if pos+21<len(calendar) else ''
                    record.update(first_label=calendar[pos+1].date().isoformat(),
                        last_label=calendar[min(pos+20,len(calendar)-1)].date().isoformat(),known=known,
                        realized_variance=float(losses.var(ddof=1)) if len(losses)==20 else np.nan,
                        sessions=len(losses),nonzero=int((a!=0).sum()),finite_leg_days=int(observed.sum()),
                        traded_leg_days=int((traded[pos+1:pos+21][:,columns]&observed).sum()),missing_gross_active_max=float(unknown_mass.max()),
                        missing_gross_active_mean=float(unknown_mass.mean()),
                        missing_weight_fraction_max=float(unknown_mass.max()/np.abs(a).sum()),
                        lost_security_days=int(unknown.sum()),absent_leg_days=int((absent&(a!=0)).sum()),
                        missing_gross_active_day_sum=float(unknown_mass.sum()),missing_signed_active_day_sum=float(unknown_signed.sum()),
                        missing_signed_active_maxabs=float(np.max(np.abs(unknown_signed))),
                        strict_observed_days=int((~unknown.any(axis=1)).sum()))
                rows.append(record)
    out=pd.DataFrame(rows)
    assert len(out)==4*257
    return out


def verify_ledgers(daily):
    parent=pd.read_csv(ANALYSIS/PARENT/'daily.csv')
    assert digest(ANALYSIS/PARENT/'daily.csv')==read_json(ANALYSIS/PARENT/'manifest.json')['files_sha256']['daily.csv']
    assert len(daily)==1212*10 and set(daily.strategy)==set(CONTROLS)|{a+'_risk_scaled' for a in ARMS}
    for arm in CONTROLS:
        ref=parent.loc[parent.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        got=daily.loc[daily.strategy.eq(arm),ref.columns].sort_values('trade_date').reset_index(drop=True)
        assert len(ref.columns)==20 and len(ref)==1212
        pd.testing.assert_frame_equal(got,ref,check_exact=True)
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date');prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        near(g.prior_stock_cny+g.prior_cash_cny,prev,'prior capital',1e-4)
        near(g.post_trade_cash_cny,g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,'funded cash',1e-4)
        near(g.post_trade_stock_cny,g.opening_stock_cny+g.buy_cny-g.sell_cny,'stock ledger',1e-4)
        near(g.nav,g.post_trade_cash_cny+g.close_stock_cny,'closing capital',1e-4)
        near(g.nav,prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,'P&L',1e-4)


def warm_controls(scales,daily,part_hashes):
    parent=pd.read_csv(ANALYSIS/PARENT/'daily.csv');report={}
    current=DATA/STUDY;prior=DATA/PARENT
    fields=KEYS+['benchmark_weight','current_weight','target_weight','postfill_weight','benchmark_open_weight',
        'current_open_weight','buy_cny','sell_cny','prior_nav_cny','postfill_nav_cny','prior_cash_cny','postfill_cash_cny',
        'overnight_factor','prior_adv_cny','prior_volatility','planned_cash','postfill_cash_weight','outside','locked',
        'risk_stale','expected_alpha']
    def compare(left,right,keys):
        left=left.sort_values(keys).reset_index(drop=True);right=right.sort_values(keys).reset_index(drop=True)
        assert len(left)==len(right) and list(left)==list(right)
        pd.testing.assert_frame_equal(left[keys],right[keys],check_exact=True)
        discrepancies={}
        for col in left:
            x,y=left[col],right[col]
            if x.equals(y):continue
            assert np.array_equal(x.isna(),y.isna()) and pd.api.types.is_numeric_dtype(x)
            diff=np.abs(x-y);maxdiff=float(diff.max())
            tol=1e-4 if col.endswith('_cny') or col=='nav' else 1e-12
            assert maxdiff<=tol,(col,maxdiff)
            discrepancies[col]=dict(maximum_absolute_difference=maxdiff,different_values=int((diff>0).sum()))
        return discrepancies
    for a in ARMS:
        g=scales.xs(a,level='source_arm').sort_index()
        stop=g.loc[~g.warmup].index[0]
        dates=g.loc[g.index<stop].index;assert len(dates)==17 and g.loc[dates,'k'].eq(1).all()
        new=a+'_risk_scaled'
        path=f'plans/{new}/2020/data.parquet';pc=f'plans/{a}/2020/data.parquet'
        assert digest(current/path)==part_hashes[path]
        left=pd.read_parquet(current/path,columns=fields,filters=[('trade_date','in',list(dates))])
        right=pd.read_parquet(prior/pc,columns=fields,filters=[('trade_date','in',list(dates))])
        stocks=compare(left,right,KEYS)
        x=daily.loc[daily.strategy.eq(new)&daily.trade_date.lt(stop)].drop(columns='strategy')
        y=parent.loc[parent.strategy.eq(a)&parent.trade_date.lt(stop)].drop(columns='strategy')
        ledger=compare(x,y,['trade_date'])
        report[a]=dict(first_scaled_decision=stop,prior_decisions=len(dates),prior_days=len(x),stock_rows=len(left),
            stock_fields_after_keys=len(fields)-2,daily_fields_after_keys=len(x.columns)-1,
            all_stock_fields_exact=not bool(stocks),all_daily_fields_exact=not bool(ledger),
            stock_roundoff=stocks,daily_roundoff=ledger)
    return report


def accounts():
    pub=ANALYSIS/STUDY;private=DATA/STUDY;summary=read_json(pub/'summary.json')
    assert not summary['holdout_accessed']
    for file,h in read_json(pub/'manifest.json')['files_sha256'].items():assert digest(pub/file)==h
    assert digest(ANALYSIS/PARENT/'manifest.json')==PARENT_PIN
    parentpin=read_json(ANALYSIS/PARENT/'summary.json')['private_parts_sha256']
    dayfile=pd.read_csv(pub/'daily.csv');verify_ledgers(dayfile)
    piv=dayfile.pivot(index='trade_date',columns='strategy',values='net_return').sort_index()
    excess=piv.sub(piv.passive_weekly,axis=0)
    reported_te=pd.read_csv(pub/'realized_rolling_risk.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    te_rows=[]
    for w in [20,252]:
        te=excess.rolling(w,min_periods=w).std(ddof=1)*np.sqrt(252)
        for arm in te:
            rr=reported_te.xs(arm,level='strategy').reindex(te.index)
            col=rr[f'trailing{w}_tracking_error']
            assert np.allclose(te[arm],col,rtol=1e-11,atol=1e-14,equal_nan=True)
            assert np.array_equal(rr[f'trailing{w}_available'],te[arm].notna()) and np.array_equal(rr[f'trailing{w}_exceeds_008'],te[arm].gt(.008))
            values=te[arm].dropna()
            te_rows.append(dict(strategy=arm,sessions=w,complete_windows=len(values),
                mean_realized_te=float(values.mean()),maximum_realized_te=float(values.max()),
                latest_realized_te=float(values.iat[-1]),above_008=int((values>.008).sum())))
    ledger=dayfile.set_index(['trade_date','strategy'],verify_integrity=True)
    dec=pd.read_csv(pub/'decisions.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    assert len(dec)==10*257
    alpha_path=DATA/SHAPES/'scores.parquet';assert digest(alpha_path)==SHAPE_PIN
    alpha=pd.read_parquet(alpha_path,columns=KEYS+['alpha_'+a for a in ARMS]).set_index(KEYS,verify_integrity=True)
    sig={a:alpha[['alpha_'+a]].rename(columns={'alpha_'+a:'alpha_old'}) for a in ARMS}
    risk=risk_inputs();market=decision_market(dec.index.get_level_values('trade_date').unique())
    ks=read_scalars();allfacts=[];control_rows={arm:0 for arm in CONTROLS};alloc=[];retained=[]
    assert len(summary['private_parts_sha256'])==50
    for file,pin in sorted(summary['private_parts_sha256'].items()):
        path=private/file;assert digest(path)==pin
        arm=path.parent.parent.name;year=int(path.parent.name);assert 2020<=year<=2024
        f=pq.ParquetFile(path).read().to_pandas()
        assert f.strategy.eq(arm).all() and f.trade_date.str.startswith(str(year)).all()
        if arm in CONTROLS:
            orig=DATA/PARENT/file;assert digest(orig)==parentpin[file]
            cols=KEYS+['benchmark_weight','current_weight','target_weight','postfill_weight','benchmark_open_weight',
                'current_open_weight','buy_cny','sell_cny','prior_nav_cny','postfill_nav_cny','prior_cash_cny','postfill_cash_cny',
                'overnight_factor','prior_adv_cny','prior_volatility','planned_cash','postfill_cash_weight','outside','locked','risk_stale']
            old=pq.ParquetFile(orig).read(columns=cols).to_pandas().sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(f[cols].sort_values(KEYS).reset_index(drop=True),old,check_exact=True)
            assert f.execution_mode.eq('archived_target_replay').all() and (f.expected_alpha==0).all()
            control_rows[arm]+=len(f)
        else:assert arm.endswith('_risk_scaled') and arm.removesuffix('_risk_scaled') in ARMS
        source=arm.removesuffix('_risk_scaled')
        for dt,g in f.groupby('trade_date'):
            r=dec.loc[(dt,arm)];acct=ledger.loc[(dt,arm)]
            cur=g.current_weight.to_numpy();b=g.benchmark_weight.to_numpy();w=g.target_weight.to_numpy()
            post=g.postfill_weight.to_numpy();bo=g.benchmark_open_weight.to_numpy()
            a=w-b;filled=post-bo;isnew=arm not in CONTROLS
            k=ks.loc[(dt,source),'k'] if isnew else 1.
            near(g.risk_multiplier,k,'private k',1e-13);near(r.risk_multiplier,k,'reported k',1e-13)
            if isnew:
                sr=ks.loc[(dt,source)]
                assert g.source_arm.eq(source).all() and r.source_arm==source
                assert g.scale_n.eq(sr.n).all() and r.scale_n==sr.n
                for key in ['last_label_end','last_available_date']:
                    assert g[key].fillna('').eq(sr[key]).all()
                    assert (r[key] if pd.notna(r[key]) else '')==sr[key]
            assert g.base_risk_payload_sha256.eq('70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc').all()
            fr=risk[dt];loc=fr['ids'].get_indexer(g.security_id);assert (loc>=0).all()
            R=fr['root'][:,loc];D=fr['d'][loc]
            for weight,basefield,usedfield in [(a,'planned_base_forecast_te','planned_forecast_te_used'),(filled,'postfill_base_forecast_te','postfill_forecast_te_used')]:
                base=np.sqrt(252*(np.square(R@weight).sum()+D@(weight*weight)))
                used=np.sqrt(252*(np.square((np.sqrt(k)*R)@weight).sum()+(k*D)@(weight*weight)))
                near(base,r[basefield],basefield,1e-11);near(used,r[usedfield],usedfield,1e-11)
                near(g[basefield],base,basefield,1e-11);near(g[usedfield],used,usedfield,1e-11)
                near(k*base**2,used**2,'variance ratio',1e-14)
            if source in ARMS:
                al=sig[source].loc[dt].alpha_old.reindex(g.security_id).fillna(0).to_numpy()
                tc=transfer(R,D,al,a,filled);other=transfer(R*np.sqrt(k),D*k,al,a,filled)
                for term in ['risk_space_tc_planned','risk_space_tc_postfill']:
                    near(tc[term],other[term],'invariant risk-space cosine under uniform variance scale',1e-12)
                pos=np.maximum(filled[b>0],0.);ss=pos@pos
                alloc.append(dict(trade_date=dt,strategy=arm,k=k,base_tc_planned=tc['risk_space_tc_planned'],
                    base_tc_postfill=tc['risk_space_tc_postfill'],used_tc_planned=other['risk_space_tc_planned'],
                    used_tc_postfill=other['risk_space_tc_postfill'],forecast_te_base=r.postfill_base_forecast_te,
                    forecast_te_used=r.postfill_forecast_te_used,active_share=(np.abs(filled).sum()+g.postfill_cash_weight.iloc[0])/2,
                    in_basket_effective_overweight_names=(pos.sum()**2/ss if ss>0 else 0.)))
            if not isnew:continue
            assert r.execution_mode=='optimized' and g.execution_mode.eq('optimized').all()
            qt=market[dt].reindex(g.security_id)
            near(g.overnight_factor,qt.over.fillna(1),'source quote opening factor',1e-14)
            for side in ('buy','sell'):
                cap=np.where(qt[side].astype('boolean').fillna(False),qt.cap.fillna(0),0)
                assert np.all(g[side+'_cny'].to_numpy()<=cap+1e-6)
            near(g.postfill_nav_cny,acct.post_trade_stock_cny+acct.post_trade_cash_cny,'postfill NAV',1e-4)
            near(g.prior_cash_cny,acct.prior_cash_cny,'prior cash',1e-4);near(g.postfill_cash_cny,acct.post_trade_cash_cny,'postfill cash',1e-4)
            plan,act,report=holdings(g,acct,r,fr,sig[source],k)
            stale=fr['stale'][loc];assert np.array_equal(stale,g.risk_stale)
            near(g.loc[stale,'postfill_weight'].sum(),r.postfill_stale_risk_weight,'stale risk')
            flags={'used_risk_breach':act['used']>.008+1e-6,'base_risk_breach':act['base']>.008+1e-6,
                'whole_share_breach':act['share']>.05+1e-6,'whole_name_breach':act['name']>.005+1e-6,
                'whole_industry_breach':act['industry']>.02+1e-6,'whole_beta_breach':abs(act['beta_style'])>.05+1e-6}
            for col,v in flags.items():assert bool(r[col])==bool(v)
            if report['blocked']:
                assert np.array_equal(w,cur)
                hi=np.minimum(np.maximum(.01,b)-b,.004);lo=np.maximum(-b,-.004)
                out=b==0;hi[out]=np.minimum(hi[out],cur[out])
                excess=np.maximum.reduce([np.zeros(len(g)),cur-b-hi,lo-(cur-b)])
                conflict=g.locked.to_numpy()&(excess>1e-10)
                if 'locked_name_infeasible' in r.status:assert conflict.any()
                retained.append(dict(trade_date=dt,strategy=arm,status=r.status,locked_name_conflicts=int(conflict.sum()),
                    maximum_locked_bound_violation=float(excess[conflict].max()) if conflict.any() else 0.,
                    target_equals_original=True,executed_buy_cny=float(g.buy_cny.sum()),executed_sell_cny=float(g.sell_cny.sum())))
            allfacts.append(dict(**report,base_te=act['base'],used_te=act['used'],outer=any(flags.values())))
    f=pd.DataFrame(allfacts);assert len(f)==1028 and f.groupby('strategy').size().eq(257).all() and all(control_rows.values())
    allocations=pd.DataFrame(alloc);assert len(allocations)==8*257
    warm=warm_controls(ks,dayfile,summary['private_parts_sha256'])
    pd.DataFrame(te_rows).to_csv(OUT/'realized_risk.csv',index=False,mode='x')
    allocations.sort_values(['trade_date','strategy']).to_csv(OUT/'allocation.csv',index=False,mode='x')
    arms={arm:dict(decisions=len(g),rows=int(g.rows.sum()),statuses=g.status.value_counts().to_dict(),retains=int(g.blocked.sum()),
        outer_breaches=int(g.outer.sum()),max_postfill_base_te=float(g.base_te.max()),max_postfill_used_te=float(g.used_te.max())) for arm,g in f.groupby('strategy')}
    put(OUT/'accounts.json',dict(passed=True,source_manifest_sha256=digest(pub/'manifest.json'),
        source_scale_check_sha256=digest(OUT/'scales.json'),parent_sha256=PARENT_PIN,holdout_accessed=False,
        control_exact_stock_rows=control_rows,exact_control_daily_cells=6*1212*20,optimized_stock_rows=int(f.rows.sum()),by_arm=arms,warm_control_match=warm,
        max_stock_reconciliation_error_cny=float(f.cny_max_error.max()),private_parts_sha256=summary['private_parts_sha256'],retained_details=retained))


def verify_scales():
    root=ANALYSIS/SCALE;mf=read_json(root/'manifest.json')
    assert mf['source_pins']['source_manifest_sha256']==PARENT_PIN and not mf['holdout_accessed']
    for name,h in mf['files_sha256'].items():assert digest(root/name)==h
    for name,h in mf['private_files_sha256'].items():assert digest(DATA/SCALE/name)==h
    windows=books(DATA/SCALE/'reference_books.parquet').set_index(['trade_date','arm'],verify_integrity=True).sort_index()
    source=pd.read_csv(root/'reference_windows.csv',keep_default_na=False,na_values=[''],float_precision='round_trip')
    source=source.set_index(['source_decision_date','source_arm'],verify_integrity=True).sort_index()
    assert windows.index.tolist()==source.index.tolist()
    numerics={'forecast_variance':'forecast_variance','realized_variance':'realized_variance_proxy','gross_active':'active_abs_weight',
        'lost_security_days':'unknown_leg_days','missing_gross_active_max':'maximum_unknown_abs_weight','missing_gross_active_day_sum':'unknown_abs_weight_day_sum',
        'missing_signed_active_day_sum':'unknown_signed_weight_day_sum','missing_signed_active_maxabs':'maximum_abs_unknown_signed_weight',
        'strict_observed_days':'effective_fully_observed_days','sessions':'available_sessions','nonzero':'nonzero_legs',
        'finite_leg_days':'finite_reference_leg_days','traded_leg_days':'observed_trade_leg_days'}
    errors={}
    for local,other in numerics.items():
        xv=windows[local].to_numpy();yv=source[other].to_numpy()
        assert np.allclose(xv,yv,rtol=2e-11,atol=1e-15,equal_nan=True),(local,other)
        errors[local]=float(np.nanmax(np.abs(xv-yv)))
    for local,other in [('first_label','label_start'),('last_label','label_end'),('known','label_available_date'),('risk_date','source_risk_date')]:
        assert np.array_equal(windows[local],source[other].fillna(''))
    windows['usable']=windows.known.ne('')&windows.known.le('2024-12-31')&windows.realized_variance.gt(0)
    strict=windows.usable&windows.lost_security_days.eq(0)
    assert np.array_equal(windows.usable,source.proxy_available) and np.array_equal(strict,source.strict_available)
    near(1-windows.missing_gross_active_day_sum/(windows.sessions*windows.gross_active),source.observed_abs_exposure_coverage,'unknown abs exposure coverage',1e-12)
    assert (source.invalid_existing_row_leg_days==0).all() and (source.missing_availability_leg_days==0).all()
    scales=read_scalars()
    strict_diag=pd.read_csv(root/'strict_maturity_diagnostic.csv').set_index(['trade_date','source_arm'])
    max_diff=0.;summary={}
    for arm in ARMS:
        f=windows.xs(arm,level='arm')
        for day,r in f.iterrows():
            limit=(pd.Timestamp(day)-pd.Timedelta(days=364)).date().isoformat()
            ready=f.loc[(f.index>=limit)&(f.index<day)&f.usable&f.known.lt(day)&f.last_label.lt(r.risk_date)]
            n=len(ready);sd=scales.loc[(day,arm)]
            vf=float(ready.forecast_variance.sum());vr=float(ready.realized_variance.sum())
            k=1 if n<13 else (26+n*(vr/vf))/(26+n)
            assert sd.n==sd.train_n==n and sd.warmup==(n<13)
            assert sd.last_label_end==(ready.last_label.max() if n else '')
            assert sd.last_available_date==(ready.known.max() if n else '')
            assert sd.last_source_decision_date==(max(ready.index) if n else '')
            strict_count=int(ready.lost_security_days.eq(0).sum())
            assert strict_count==strict_diag.loc[(day,arm),'strict_mature_n']
            near(sd.sumVr,vr,'pooled realized variance',1e-15);near(sd.sumVf,vf,'pooled base variance',1e-15)
            assert abs(sd.k-k)<1e-10
            max_diff=max(max_diff,abs(sd.k-k))
        valid=f.loc[f.usable];ks=scales.xs(arm,level='source_arm')
        summary[arm]=dict(calendar_complete=len(valid),right_censored=int((~f.usable).sum()),
            strict_available=int(valid.lost_security_days.eq(0).sum()),with_absent_legs=int(valid.lost_security_days.gt(0).sum()),
            absent_leg_days=int(valid.lost_security_days.sum()),maximum_unknown_abs_nav_weight=float(valid.missing_gross_active_max.max()),
            maximum_unknown_fraction_of_gross=float(valid.missing_weight_fraction_max.max()),
            warmup_decisions=int(ks.warmup.sum()),first_calibrated=ks.loc[~ks.warmup].index.min(),minimum_k=float(ks.k.min()),maximum_k=float(ks.k.max()))
    forward=pd.read_csv(root/'forward_forecasts.csv').set_index(['source_decision_date','source_arm']).sort_index()
    fsum=pd.read_csv(root/'forward_summary.csv',dtype={'period':str}).set_index(['source_arm','period','model'])
    assert len(forward)==len(windows)==1028 and len(fsum)==4*7*2
    for arm in ARMS:
        w=windows.xs(arm,level='arm');fs=forward.xs(arm,level='source_arm')
        k=scales.xs(arm,level='source_arm').k.reindex(w.index)
        near(fs.k_at_source_decision,k,'forward as-of k')
        for model in ['raw','scaled']:
            vf=w.forecast_variance*(k if model=='scaled' else 1.)
            near(fs['scaled_forecast_variance' if model=='scaled' else 'forecast_variance'],vf,'paired forecast',1e-15)
            ratio=w.realized_variance.where(w.usable)/vf
            Q=ratio-1-np.log(ratio)
            assert np.allclose(Q,fs['qlike_'+model],rtol=1e-10,atol=1e-13,equal_nan=True)
            for period in ['2020-2024','2021-2024']+list(map(str,range(2020,2025))):
                mask=np.ones(len(w),bool) if period=='2020-2024' else (w.index>='2021-01-01') if period=='2021-2024' else w.index.str.startswith(period)
                use=mask&w.usable.to_numpy()
                rr=fsum.loc[(arm,period,model)]
                assert rr.reference_windows==mask.sum() and rr.paired_available_windows==use.sum()
                near(rr.sumratio,vf[use].sum()/w.loc[use,'realized_variance'].sum(),'paired forward sumratio',1e-12)
                near(rr.mean_normalized_qlike,Q[use].mean(),'paired forward QLIKE',1e-12)
    put(OUT/'scales.json',dict(passed=True,forward_diagnostic_cells=56,reference_windows=len(windows),scales_checked=len(scales),maximum_k_absolute_difference=max_diff,
        reference_maximum_differences=errors,by_source=summary,holdout_accessed=False,source_manifest_sha256=digest(root/'manifest.json'),
        risk_scale_sha256=digest(root/'risk_scale.csv'),limitation='Missing source rows use frozen valuation carry. Economic returns on absent legs and delisting payouts remain unknown. Overlapping 20-session outcomes are dependent.'))


def read_scalars():
    return pd.read_csv(ANALYSIS/SCALE/'risk_scale.csv',keep_default_na=False).set_index(['trade_date','source_arm'],verify_integrity=True)


def finalize():
    s=read_json(OUT/'scales.json');a=read_json(OUT/'accounts.json')
    assert s['passed'] and a['passed'] and s['source_manifest_sha256']==digest(ANALYSIS/SCALE/'manifest.json')
    assert a['source_manifest_sha256']==digest(ANALYSIS/STUDY/'manifest.json')
    builder=Path(__file__).with_name('build_shape_risk_scales.py')
    engine=Path(__file__).with_name('study_shape_risk_portfolios.py')
    assert read_json(ANALYSIS/SCALE/'manifest.json')['code_sha256']==digest(builder)
    assert read_json(ANALYSIS/STUDY/'inputs.json')['source_pins'][str(engine.resolve())]==digest(engine)
    scripts=['audit_shape_risk_scaling.py','audit_alpha_shapes.py','audit_oldsignal_refinement.py',
             'audit_supervised_quote_study.py','audit_weekly_subsets_independent.py','study_shape_risk_portfolios.py','build_shape_risk_scales.py']
    put(OUT/'manifest.json',dict(passed=True,holdout_accessed=False,scope='Stage evidence through the 2024 final exchange session',
        files_sha256={n:digest(OUT/n) for n in ['protocol.json','scales.json','accounts.json','allocation.csv','realized_risk.csv']},
        code_sha256={n:digest(Path(__file__).with_name(n)) for n in scripts}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['scales','accounts','finalize','check'])
    mode=p.parse_args().mode
    if mode=='scales':verify_scales()
    elif mode=='accounts':accounts()
    elif mode=='finalize':finalize()
    else:
        m=read_json(OUT/'manifest.json')
        for n,h in m['files_sha256'].items():assert digest(OUT/n)==h,n
        for n,h in m['code_sha256'].items():assert digest(Path(__file__).with_name(n))==h,n
        print('PASS independent risk scalar and funded portfolio receipts')
