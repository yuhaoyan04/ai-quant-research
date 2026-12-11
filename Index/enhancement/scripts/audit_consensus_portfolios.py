"""Reconstruct funded consensus allocations and coordinate-box utility from archived evidence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_oldsignal_refinement import holdings
from audit_shape_risk_scaling import risk_inputs
from audit_supervised_quote_study import ANALYSIS, DATA, decision_market, put, read_json
from audit_weekly_subsets_independent import digest, near

STUDY = 'csi1000-consensus-portfolios-20261211-v1'
PARENT = 'csi1000-fast-risk-portfolios-20261211-v1'
SCALE = 'csi1000-fast-shape-risk-scales-20261211-v1'
SHAPE = 'csi1000-alpha-shapes-20261211-v1'
OUT = ANALYSIS/'csi1000-consensus-independent-audit-20261211-v1'
CONFIG = ANALYSIS.parent/'config/consensus-evaluation-20261211-v1.json'
CONFIG_SHA = 'de6ca3feb58d159b7155a5949321cd50b15f9102cfb23dd02a21702644b1607f'
SOURCES = ['hgb_cardinal', 'hgb_blend_cubic']
NEW = [f'hgb_{mode}_fast{hl}' for mode in ['mean','box'] for hl in [20,60]]
CONTROL = [f'{s}_fast{h}' for s in SOURCES for h in [20,60]]+['raw_old_guarded','passive_weekly']
KEY = ['trade_date','security_id']
FIELDS = KEY+['benchmark_weight','current_weight','target_weight','postfill_weight','benchmark_open_weight',
              'current_open_weight','buy_cny','sell_cny','prior_nav_cny','postfill_nav_cny','prior_cash_cny',
              'postfill_cash_cny','overnight_factor','prior_adv_cny','prior_volatility','planned_cash',
              'postfill_cash_weight','outside','locked','risk_stale']


def source_manifest(name, pin):
    root = ANALYSIS/name
    assert digest(root/'manifest.json') == pin
    return read_json(root/'manifest.json')


def load_sources():
    assert digest(CONFIG) == CONFIG_SHA
    spec = read_json(CONFIG)
    assert set(spec['new_arms']) == set(NEW) and set(spec['controls']) == set(CONTROL)
    parent = source_manifest(PARENT, spec['source_account_manifest_sha256'])
    shape = source_manifest(SHAPE, spec['source_scores_manifest_sha256'])
    scales = source_manifest(SCALE, spec['source_scales_manifest_sha256'])
    scorefile = DATA/SHAPE/'scores.parquet'
    assert digest(scorefile)==shape['scores_sha256']
    assert digest(scorefile) == 'ee9bfa0d3a62a845e3978e3acaf0b7cd546a48ec75cc167b3d3b30988fb8a0e4'
    ss = pd.read_parquet(scorefile,columns=KEY+['alpha_'+s for s in SOURCES]+['signal_date','x_eligible']+['fallback_reason_'+s for s in SOURCES]+['source_model_fit_date_'+s for s in SOURCES])
    assert len(ss)==257000 and not ss.duplicated(KEY).any() and ss.signal_date.lt(ss.trade_date).all()
    ss = ss.set_index(KEY)
    ss['alpha_old'] = (ss.alpha_hgb_cardinal+ss.alpha_hgb_blend_cubic)/2
    assert np.isfinite(ss.alpha_old).all()
    scalefile = ANALYSIS/SCALE/'scales.csv'
    assert digest(scalefile)==scales['scales_sha256']
    scale = pd.read_csv(scalefile,float_precision='round_trip').set_index(['trade_date','source_arm','half_life'],verify_integrity=True)
    pday = ANALYSIS/PARENT/'daily.csv'; psum = ANALYSIS/PARENT/'summary.json'
    assert digest(pday)==parent['files_sha256']['daily.csv'] and digest(psum)==parent['files_sha256']['summary.json']
    return ss,scale,pd.read_csv(pday),read_json(psum)['private_parts_sha256']


def reference_liquidity(year, dates, ids):
    """Rebuild lagged 20-day traded amount / 60-day volatility and locks for the requested decisions."""
    source = DATA/'causal-adjusted-quotes-20261210-v1'
    assert digest(source/'manifest.json')=='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
    parts={r['year']:r['sha256'] for r in read_json(source/'manifest.json')['years']}
    cols=['trade_date','security_id','available_date','reference_proxy_return','adjustment_segment','amount','execution_eligible','is_st']
    frames=[]
    for yr in [year-1,year]:
        assert 2019<=yr<=2024
        path=source/f'year={yr}/data.parquet'
        assert digest(path)==parts[yr]
        frames.append(pd.read_parquet(path,columns=cols,filters=[('security_id','in',list(ids))]))
    q=pd.concat(frames,ignore_index=True)
    calendar=pd.Index(sorted(q.trade_date.unique()))
    after=pd.Series(calendar[1:],index=calendar[:-1])
    gate=q.available_date.le(q.trade_date.map(after))
    def grid(column, gated=True):
        tmp=q[['trade_date','security_id',column]].copy()
        if gated:tmp[column]=tmp[column].where(gate)
        return tmp.pivot(index='trade_date',columns='security_id',values=column).reindex(columns=ids)
    ret=grid('reference_proxy_return')
    segments=grid('adjustment_segment')
    volatility=ret.rolling(60,min_periods=60).std(ddof=1).where(segments.eq(segments.shift(60)))
    adv=grid('amount').rolling(20,min_periods=20).mean().fillna(0)
    allowed=grid('execution_eligible',False).eq(True) & grid('is_st',False).notna()
    result={}
    for day in dates:
        stamp=calendar[calendar.get_loc(pd.Timestamp(day))-1]
        result[day]=pd.DataFrame(dict(adv=adv.loc[stamp],vol=volatility.loc[stamp],
            locked=(~allowed.loc[stamp]|volatility.loc[stamp].isna()|adv.loc[stamp].le(0))))
    return result


def economic_objective(g, mean, radius, variance, day):
    """Economic objective normalized to NAV and the solver's affine sell-duty constant."""
    b=g.benchmark_weight.to_numpy()
    w=g.target_weight.to_numpy()
    cur=g.current_weight.to_numpy()
    a=w-b; trade=w-cur
    nav=g.prior_nav_cny.iat[0]
    adv=g.prior_adv_cny.to_numpy();vol=g.prior_volatility.to_numpy()
    c=np.divide(.5*np.nan_to_num(vol)*np.sqrt(nav),np.sqrt(adv),out=np.zeros(len(w)),where=adv>0)
    stamp=(10 if day<'2023-08-28' else 5)/1e4
    handling=.487 if day<'2023-08-28' else .341
    transfer=.2 if day<'2022-04-29' else .1
    bilateral=(6+.2+handling+transfer)/1e4
    fee=bilateral*np.abs(trade).sum()+stamp*np.maximum(-trade,0).sum()+c@np.abs(trade)**1.5
    penalty=radius@np.abs(a)
    worst=np.where(a>=0,mean-radius,mean+radius)@a
    near(worst,mean@a-penalty,'box adverse endpoints',1e-15)
    value=25*variance-worst+fee
    return dict(fee=fee,penalty=penalty,mean=float(mean@a),worst=worst,value=value,
                solver=value-stamp*(cur-b).sum()/2)


def ledger_audit(day,parent):
    assert set(day.strategy)==set(CONTROL+NEW) and len(day)==10*1212
    for name in CONTROL:
        x=day.loc[day.strategy.eq(name)].sort_values('trade_date').reset_index(drop=True)
        y=parent.loc[parent.strategy.eq(name)].sort_values('trade_date').reset_index(drop=True)
        assert len(x.columns)==20
        pd.testing.assert_frame_equal(x,y,check_exact=True)
    for _,g in day.groupby('strategy'):
        g=g.sort_values('trade_date')
        prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        near(g.prior_cash_cny+g.prior_stock_cny,prev,'prior NAV',1e-4)
        near(g.post_trade_cash_cny,g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,'funded cash',1e-4)
        near(g.post_trade_stock_cny,g.opening_stock_cny+g.buy_cny-g.sell_cny,'post stock',1e-4)
        near(g.nav,g.post_trade_cash_cny+g.close_stock_cny,'close NAV',1e-4)
        near(g.nav,prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,'pnl',1e-4)


def realized_check(day, pub):
    wide=day.pivot(index='trade_date',columns='strategy',values='net_return').sort_index()
    excess=wide.sub(wide.passive_weekly,axis=0)
    report=pd.read_csv(pub/'realized_rolling_risk.csv').set_index(['strategy','trade_date'],verify_integrity=True)
    rows=[]
    for name in wide:
        reported=report.loc[name].reindex(wide.index)
        for n in [20,252]:
            actual=excess[name].rolling(n,min_periods=n).std(ddof=1)*np.sqrt(252)
            assert np.allclose(reported[f'trailing{n}_tracking_error'],actual,rtol=1e-10,atol=1e-14,equal_nan=True)
            assert np.array_equal(reported[f'trailing{n}_exceeds_008'],actual.gt(.008))
            rows.append(dict(strategy=name,window=n,nonmissing=int(actual.notna().sum()),
                             above_008=int(actual.gt(.008).sum()),maximum=float(actual.max())))
    return pd.DataFrame(rows)


def verify_contracts(g, row, scores, scales, risk, account, mkt, liquidity):
    day,arm=row.name
    hl=int(arm.rsplit('fast',1)[1])
    signed=scores.loc[day].reindex(g.security_id)
    assert np.array_equal(signed.alpha_old.isna(),g.outside)
    first=signed.alpha_hgb_cardinal.fillna(0).to_numpy()
    second=signed.alpha_hgb_blend_cubic.fillna(0).to_numpy()
    mean=(first+second)/2
    halfwidth=np.abs(first-second)/2
    u=halfwidth if '_box_' in arm else np.zeros(len(g))
    for field,v in [('alpha_cardinal',first),('alpha_blend_cubic',second),('alpha_mean',mean),
                    ('expected_alpha',mean),('alpha_uncertainty',u),('alpha_disagreement_halfwidth',halfwidth)]:
        assert np.array_equal(g[field],v),field
    assert g.execution_mode.eq('optimized').all() and g.half_life.eq(hl).all()
    assert g.signal_date.eq(risk['risk_date']).all() and g.risk_date.eq(risk['risk_date']).all()
    assert g.model_fit_date.eq(day[:4]+'-01-01').all() and day[:4]+'-01-01'<day
    assert g.base_risk_payload_sha256.eq('70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc').all()
    assert np.array_equal(g.x_eligible,signed.x_eligible.astype('boolean').fillna(False).to_numpy(bool))
    for short,arm_id in zip(['cardinal','blend'],SOURCES):
        assert np.array_equal(g['fallback_reason_'+short],signed['fallback_reason_'+arm_id].fillna('outside'))
        fit=signed['source_model_fit_date_'+arm_id].dropna().unique()
        assert len(fit)==1 and fit[0]==day[:4]+'-01-01' and g['source_model_fit_date_'+short].eq(fit[0]).all()
    source=[scales.loc[(day,s,hl)] for s in SOURCES]
    for r in source:
        assert r.risk_date==risk['risk_date']
        if r.fast_available:assert r.last_known_date<day and r.last_label_day<r.risk_date
    sk=max(r.slow_k for r in source);k=max(r.effective_k for r in source)
    for short,r in zip(['cardinal','blend'],source):
        for kind in ['effective_k','slow_k']:
            field=short+'_'+kind
            near(g[field],r[kind],field);near(row[field],r[kind],field)
    assert g.scale_n.eq(min(x.n for x in source)).all()
    near(g.n_eff,min(x.n_eff for x in source),'common minimum effective observations')
    for date_field in ['last_label_day','last_known_date']:
        stamps=[x[date_field] for x in source if pd.notna(x[date_field])]
        stamp=max(stamps,default='')
        assert g[date_field].fillna('').eq(stamp).all()
    for key,v in [('risk_multiplier',k),('effective_k',k),('slow_k',sk)]:
        near(g[key],v,key);near(row[key],v,key)
    available=liquidity.reindex(g.security_id)
    assert not available.locked.isna().any()
    assert np.array_equal(g.locked,available.locked)
    near(g.prior_adv_cny,available.adv,'lagged ADV',1e-5)
    assert np.allclose(g.prior_volatility,available.vol,rtol=2e-9,atol=1e-10,equal_nan=True)
    assert np.allclose(g.impact_daily_volatility,available.vol,rtol=2e-9,atol=1e-10,equal_nan=True)
    quote=mkt.reindex(g.security_id)
    near(g.overnight_factor,quote.over.fillna(1.),'open mark',1e-14)
    capacity=np.minimum(.05*available.adv.to_numpy(),quote.cap.fillna(0).to_numpy())
    near(g.execution_capacity_cny,capacity,'execution capacity',1e-5)
    for side in ['buy','sell']:
        allowed=quote[side].astype('boolean').fillna(False).to_numpy(bool)
        assert np.array_equal(g[side+'_allowed'],allowed)
        assert (g[side+'_cny'].to_numpy()<=np.where(allowed,capacity,0)+1e-6).all()
    for key,v in [('prior_cash_cny',account.prior_cash_cny),('postfill_cash_cny',account.post_trade_cash_cny),
                  ('postfill_nav_cny',account.post_trade_cash_cny+account.post_trade_stock_cny)]:
        near(g[key],v,key,1e-4)
    planned,actual,rec=holdings(g,account,row,risk,scores,k)
    loc=risk['ids'].get_indexer(g.security_id);assert (loc>=0).all()
    a=(g.target_weight-g.benchmark_weight).to_numpy()
    post=(g.postfill_weight-g.benchmark_open_weight).to_numpy()
    for tilt,stage in [(a,'planned'),(post,'postfill')]:
        raw=float(np.square(risk['root'][:,loc]@tilt).sum()+risk['d'][loc]@tilt**2)
        for factor,key in [(1.,'base_forecast_te'),(sk,'slow_forecast_te'),(k,'forecast_te_used')]:
            te=np.sqrt(raw*factor*252);field=stage+'_'+key
            near(g[field],te,field,1e-11);near(row[field],te,field,1e-11)
    objective=economic_objective(g,mean,u,planned['base']**2*k/252,day)
    near(row.planned_alpha_uncertainty_penalty,objective['penalty'],'planned uncertainty debit',1e-13)
    near(row.postfill_alpha_uncertainty_penalty,u@np.abs(post),'opening-position uncertainty debit',1e-13)
    obj_delta=np.nan
    if not rec['blocked']:
        near(row.solver_alpha_uncertainty_penalty,objective['penalty'],'solver uncertainty debit',1e-12)
        near(row.guarded_expected_cost,objective['fee'],'funded ex ante cost',1e-8)
        obj_delta=abs(row.solver_objective_value/1e4-objective['solver'])
        # Hard economic accuracy in NAV units; independent of objective intercept and scale.
        assert obj_delta<=1e-8,(day,arm,obj_delta)
    else:
        assert np.array_equal(g.target_weight,g.current_weight)
    flags={'used_risk_breach':actual['used']>.008+1e-6, 'base_risk_breach':actual['base']>.008+1e-6,
           'slow_risk_breach':actual['base']*np.sqrt(sk)>.008+1e-6,'whole_share_breach':actual['share']>.05+1e-6,
           'whole_name_breach':actual['name']>.005+1e-6,'whole_industry_breach':actual['industry']>.02+1e-6,
           'whole_beta_breach':abs(actual['beta_style'])>.05+1e-6}
    for key,value in flags.items():assert bool(row[key])==value
    return dict(**rec,any_outer=any(flags.values()),objective_error=obj_delta,
                planned_penalty=objective['penalty'],postfill_penalty=u@np.abs(post),
                base_te=actual['base'],effective_te=actual['used'],slow_k=sk,effective_k=k,
                outside_weight=actual.get('outside',row.outside_weight))


def run():
    pub=ANALYSIS/STUDY
    mf=read_json(pub/'manifest.json')
    for name,h in mf['files_sha256'].items():assert digest(pub/name)==h,name
    report=read_json(pub/'summary.json')
    private=report['private_parts_sha256']
    assert len(private)==50 and mf['private_interfaces']['plans']['parts_sha256']==private
    evidence=read_json(pub/'inputs.json')
    assert not evidence['holdout_accessed']
    addendum=read_json(pub/'metadata_addendum.json')
    assert addendum['source_protocol_sha256']==digest(pub/'protocol.json')
    assert not addendum['financial_parameters_changed'] and addendum['source_heads']==SOURCES
    assert evidence['source_pins'][str((pub/'metadata_addendum.json').resolve())]==digest(pub/'metadata_addendum.json')
    for name in ['study_consensus_portfolios.py','consensus_impact_optimizer.py']:
        file=Path(__file__).with_name(name)
        assert evidence['source_pins'][str(file.resolve())]==digest(file)
    assert digest(Path(__file__).with_name('consensus_impact_optimizer.py'))=='4f36c42af2aa0e3e899c9180de7325b8c2e7a7abdae39e68f89d290bd7a338b3'
    scores,scales,parent,parent_parts=load_sources()
    day=pd.read_csv(pub/'daily.csv')
    ledger_audit(day,parent)
    ledger=day.set_index(['trade_date','strategy'],verify_integrity=True)
    dec=pd.read_csv(pub/'decisions.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    days=sorted(dec.index.get_level_values(0).unique())
    assert len(dec)==2570 and len(days)==257 and days[-1]<='2024-12-31'
    risk=risk_inputs();market=decision_market(days)
    audited=[];controls={arm:0 for arm in CONTROL};retains=[]
    for year in range(2020,2025):
        decisions=[dt for dt in days if dt.startswith(str(year))]
        ids=set().union(*(risk[dt]['ids'] for dt in decisions))
        liquidity=reference_liquidity(year,decisions,sorted(ids))
        for arm in CONTROL+NEW:
            file=f'plans/{arm}/{year}/data.parquet';path=DATA/STUDY/file
            assert digest(path)==private[file]
            rows=pq.ParquetFile(path).read().to_pandas()
            assert rows.strategy.eq(arm).all() and list(rows.trade_date.unique())==decisions
            if arm in CONTROL:
                assert rows.execution_mode.eq('archived_target_replay').all() and rows.expected_alpha.eq(0).all()
                path=DATA/PARENT/file
                assert digest(path)==parent_parts[file]
                fields=FIELDS+['impact_daily_volatility','execution_capacity_cny','buy_allowed','sell_allowed',
                               'optimizer_lock_applies','effective_k','slow_k','planned_forecast_te_used','postfill_forecast_te_used']
                raw=pq.ParquetFile(path).read(columns=fields).to_pandas()
                pd.testing.assert_frame_equal(rows[fields].sort_values(KEY).reset_index(drop=True),
                                              raw.sort_values(KEY).reset_index(drop=True),check_exact=True)
                controls[arm]+=len(rows)
            else:
                for dt,g in rows.groupby('trade_date'):
                    obs=verify_contracts(g,dec.loc[(dt,arm)],scores,scales,risk[dt],ledger.loc[(dt,arm)],market[dt],liquidity[dt])
                    audited.append(obs)
                    if obs['blocked']:retains.append({'strategy':arm,'date':dt,'reason':obs['status']})
        print('Verified',year,flush=True)
    result=pd.DataFrame(audited)
    assert len(result)==1028 and all(controls.values())
    rolling=realized_check(day,pub)
    per_arm=[]
    for arm,g in result.groupby('strategy'):
        per_arm.append(dict(strategy=arm,decisions=len(g),security_rows=int(g.rows.sum()),
            accepted=int((~g.blocked).sum()),retains=int(g.blocked.sum()),postfill_outer_breaches=int(g.any_outer.sum()),
            max_objective_error_nav=float(g.objective_error.max()),max_postfill_effective_te=float(g.effective_te.max()),
            average_planned_uncertainty_penalty_nav=float(g.planned_penalty.mean()),
            average_postfill_uncertainty_penalty_nav=float(g.postfill_penalty.mean()),
            maximum_stock_balance_error_cny=float(g.cny_max_error.max()),max_outside=float(g.outside_weight.max())))
    plan_sha=digest(CONFIG.with_name('consensus-statistics-20261211-v1.json'))
    assert plan_sha=='d38eb67b8fef23ce6518d3e91ad4ec7c413a5ad8359f9c9f947944e6370101ab'
    cal_receipt=digest(ANALYSIS/'csi1000-fast-risk-independent-audit-20261211-v1/scales.json')
    assert cal_receipt==evidence['independent_private_scale_gate']['receipt_sha256']
    rolling.to_csv(OUT/'realized.csv',index=False,mode='x')
    pd.DataFrame(per_arm).to_csv(OUT/'accounts.csv',index=False,mode='x')
    put(OUT/'accounts.json',dict(passed=True,holdout_accessed=False,study_manifest_sha256=digest(pub/'manifest.json'),
        indexed_metadata_addendum_sha256=digest(pub/'metadata_addendum.json'),source_config_sha256=CONFIG_SHA,source_parent_manifest_sha256=read_json(CONFIG)['source_account_manifest_sha256'],
        source_alpha_manifest_sha256=read_json(CONFIG)['source_scores_manifest_sha256'],
        source_scales_manifest_sha256=read_json(CONFIG)['source_scales_manifest_sha256'],
        decision_groups=len(result),optimized_security_rows=int(result.rows.sum()),control_exact_stock_rows=controls,
        by_strategy={a['strategy']:a for a in per_arm},source_scale_receipt_sha256=cal_receipt,financial_plan_sha256=CONFIG_SHA,statistical_plan_sha256=plan_sha,
        control_exact_daily_cells=6*1212*20,private_parts_sha256=private,retained=retains,
        limitations='Signed interval endpoints are a scenario on two heads of the same HGB model. Unobserved liquidation returns, historical benchmark availability and independent out-of-sample validation remain unresolved.'))
    files=['protocol.json','realized.csv','accounts.csv','accounts.json']
    scripts=['audit_consensus_portfolios.py','study_consensus_portfolios.py','consensus_impact_optimizer.py',
             'audit_oldsignal_refinement.py','audit_shape_risk_scaling.py','audit_supervised_quote_study.py','audit_weekly_subsets_independent.py']
    put(OUT/'manifest.json',dict(passed=True,holdout_accessed=False,files_sha256={f:digest(OUT/f) for f in files},
                                 code_sha256={f:digest(Path(__file__).with_name(f)) for f in scripts}))


def check():
    manifest=read_json(OUT/'manifest.json')
    for f,h in manifest['files_sha256'].items():assert digest(OUT/f)==h
    for f,h in manifest['code_sha256'].items():assert digest(Path(__file__).with_name(f))==h
    receipt=read_json(OUT/'accounts.json')
    assert receipt['study_manifest_sha256']==digest(ANALYSIS/STUDY/'manifest.json')
    assert receipt['source_config_sha256']==digest(CONFIG)
    assert receipt['passed'] and receipt['decision_groups']==1028 and len(receipt['private_parts_sha256'])==50
    print('PASS consensus independent audit')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Verify public receipt and source hashes only')
    if parser.parse_args().check:check()
    else:run()
