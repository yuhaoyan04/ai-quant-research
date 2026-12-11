"""Independently audit whole-head robust objectives, matched-source accounts and funded fills."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_oldsignal_refinement import holdings
from audit_shape_risk_scaling import risk_inputs
from audit_supervised_quote_study import ANALYSIS, DATA, decision_market, put, read_json
from audit_weekly_subsets_independent import digest, near

STUDY = 'csi1000-coherent-portfolios-20261211-v1'
PARENT = 'csi1000-consensus-portfolios-20261211-v1'
SCALE = 'csi1000-fast-shape-risk-scales-20261211-v1'
SHAPE = 'csi1000-alpha-shapes-20261211-v1'
OUT = ANALYSIS/'csi1000-coherent-independent-audit-20261211-v1'
CONFIG = ANALYSIS.parent/'config/coherent-evaluation-20261211-v1.json'
CONFIG_SHA = '5133800aec0849191b0c9082d4043bfd5c71630f766e5c5700339b63724b25a3'
SOURCES = ['hgb_cardinal', 'hgb_blend_cubic']
NEW = [f'hgb_{s}{h}' for s in ['cardinal_common','blend_common','coherent_fast'] for h in [20,60]]
CONTROL = [f'hgb_{s}_fast{h}' for s in ['mean','box'] for h in [20,60]]+['raw_old_guarded','passive_weekly']
from audit_consensus_portfolios import FIELDS, KEY, reference_liquidity, economic_objective, realized_check



def source_manifest(name, pin):
    root = ANALYSIS/name
    assert digest(root/'manifest.json') == pin
    return read_json(root/'manifest.json')


def load_sources():
    assert digest(CONFIG) == CONFIG_SHA
    spec = read_json(CONFIG)
    assert set(spec['new_arms']) == set(NEW) and set(spec['controls']) == set(CONTROL)
    parent = source_manifest(PARENT, spec['source_study_manifest_sha256'])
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


def ledger_audit(day,parent):
    assert set(day.strategy)==set(CONTROL+NEW) and len(day)==12*1212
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


def matched_prefix_check(scales, daily):
    # Before the first larger shared multiplier, the common single-source arm has
    # the same funded starting state, forecast, covariance, and guard as its fast parent.
    spec=read_json(CONFIG); name='csi1000-fast-risk-portfolios-20261211-v1'
    parent=source_manifest(name,spec['source_fast_study_manifest_sha256'])
    orig=ANALYSIS/name
    for filename in ['daily.csv','summary.json']:
        assert digest(orig/filename)==parent['files_sha256'][filename]
    prior=pd.read_csv(orig/'daily.csv')
    parts=read_json(orig/'summary.json')['private_parts_sha256']
    result={}
    for hl in [20,60]:
        k=scales.xs(hl,level='half_life').effective_k.unstack('source_arm').sort_index()
        for index,source in enumerate(SOURCES):
            old=source+'_fast'+str(hl);new=('hgb_cardinal_common' if index==0 else 'hgb_blend_common')+str(hl)
            change=k.index[k[source].ne(k.max(axis=1))]
            assert len(change)
            end=change[0]
            current=daily.loc[daily.strategy.eq(new)&daily.trade_date.lt(end)].drop(columns='strategy').reset_index(drop=True)
            reference=prior.loc[prior.strategy.eq(old)&prior.trade_date.lt(end)].drop(columns='strategy').reset_index(drop=True)
            pd.testing.assert_frame_equal(current,reference,check_exact=True)
            count=0
            for year in range(2020,int(end[:4])+1):
                fil=f'plans/{old}/{year}/data.parquet';assert digest(DATA/name/fil)==parts[fil]
                columns=FIELDS+['expected_alpha','effective_k']
                a=pd.read_parquet(DATA/name/fil,columns=columns,filters=[('trade_date','<',end)]).sort_values(KEY).reset_index(drop=True)
                b=pd.read_parquet(DATA/STUDY/f'plans/{new}/{year}/data.parquet',columns=columns,filters=[('trade_date','<',end)]).sort_values(KEY).reset_index(drop=True)
                pd.testing.assert_frame_equal(a,b,check_exact=True);count+=len(a)
            result[new]=dict(first_different_scale=end,prior_exact_decisions=int((k.index<end).sum()),
                prior_exact_sessions=len(current),prior_exact_stock_rows=count)
    return result


def verify_contracts(g, row, scores, scales, risk, account, mkt, liquidity):
    day,arm=row.name
    hl=int(arm[-2:])
    signed=scores.loc[day].reindex(g.security_id)
    assert np.array_equal(signed.alpha_old.isna(),g.outside)
    first=signed.alpha_hgb_cardinal.fillna(0).to_numpy()
    second=signed.alpha_hgb_blend_cubic.fillna(0).to_numpy()
    mean=(first+second)/2
    coherent='_coherent_' in arm
    center=mean if coherent else first if '_cardinal_' in arm else second
    source_delta=(first-second)/2
    delta=source_delta if coherent else np.zeros(len(g))
    for field,v in [('alpha_cardinal',first),('alpha_blend_cubic',second),('expected_alpha',center),
                    ('alpha_difference',delta),('alpha_mean',mean),('alpha_center',center),('source_difference_half',source_delta)]:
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
    signal=pd.DataFrame({'alpha_old':center[~g.outside.to_numpy()]},index=pd.MultiIndex.from_arrays(
        [g.trade_date[~g.outside],g.security_id[~g.outside]],names=KEY))
    planned,actual,rec=holdings(g,account,row,risk,signal,k)
    # Reconstruct the entire intended-notional partition at the open. Filled sells
    # cannot exceed the prior position. Missing, direction and capacity are disjoint.
    request=(g.target_weight-g.current_weight).to_numpy()*g.prior_nav_cny.iat[0]*g.overnight_factor.to_numpy()
    if rec['blocked']:request=np.zeros_like(request)
    quoted=(available.adv.gt(0)&available.vol.ge(0)).to_numpy()
    direction=np.where(request>0,g.buy_allowed,g.sell_allowed)
    eligible=quoted & direction
    permitted=np.minimum(np.abs(request),capacity)
    opening_holding=g.current_open_weight.to_numpy()*(account.opening_stock_cny+account.prior_cash_cny)
    permitted=np.where(request<0,np.minimum(permitted,opening_holding),permitted)
    permitted=np.where(eligible,permitted,0.)
    filled=float((g.buy_cny+g.sell_cny).sum())
    partition={'missing_input_cny':abs(request[~quoted]).sum(), 'direction_blocked_cny':abs(request[quoted&~direction]).sum(),
               'capacity_blocked_cny':np.maximum(abs(request[eligible]).sum()-permitted.sum(),0),
               'cash_blocked_cny':np.maximum(permitted.sum()-filled,0.), 'filled_cny':filled}
    near(row.desired_cny,abs(request).sum(),'desired execution notional',1e-4)
    for key,value in partition.items():near(row[key],value,'independent '+key,1e-4)
    loc=risk['ids'].get_indexer(g.security_id);assert (loc>=0).all()
    a=(g.target_weight-g.benchmark_weight).to_numpy()
    post=(g.postfill_weight-g.benchmark_open_weight).to_numpy()
    for tilt,stage in [(a,'planned'),(post,'postfill')]:
        raw=float(np.square(risk['root'][:,loc]@tilt).sum()+risk['d'][loc]@tilt**2)
        for factor,key in [(1.,'base_forecast_te'),(sk,'slow_forecast_te'),(k,'forecast_te_used')]:
            te=np.sqrt(raw*factor*252);field=stage+'_'+key
            near(g[field],te,field,1e-11);near(row[field],te,field,1e-11)
    no_penalty=economic_objective(g,center,np.zeros(len(center)),planned['base']**2*k/252,day)
    # The rule uses one shared convex-mixture coefficient for all securities. The
    # linear functional therefore attains the minimum at one of two whole heads.
    for tilt,stage in [(a,'planned'),(post,'postfill')]:
        worst=min(first@tilt,second@tilt) if coherent else center@tilt
        charge=abs(delta@tilt)
        near(center@tilt-worst,charge,'two full-head extreme returns',1e-14)
        box=np.abs(source_delta)@np.abs(tilt)
        assert charge<=box+1e-14
        near(row[stage+'_alpha_coherent_penalty'],charge,stage+' signed objective',1e-12)
    near(row.planned_nominal_active_alpha,center@a,'reported center return',1e-13)
    near(row.planned_worst_coherent_alpha,(min(first@a,second@a) if coherent else center@a),'reported adverse full endpoint',1e-13)
    penalty=abs(delta@a)
    objective={**no_penalty, 'penalty':penalty,'solver':no_penalty['solver']+penalty}
    obj_delta=np.nan
    if not rec['blocked']:
        near(row.solver_alpha_coherent_penalty,penalty,'solver coherent debit',1e-12)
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
                planned_penalty=objective['penalty'],postfill_penalty=abs(delta@post),full_box_penalty=np.abs(source_delta)@np.abs(a),
                desired_cny=float(abs(request).sum()),**partition,
                base_te=actual['base'],effective_te=actual['used'],slow_k=sk,effective_k=k,
                outside_weight=actual.get('outside',row.outside_weight))


def run():
    pub=ANALYSIS/STUDY
    mf=read_json(pub/'manifest.json')
    for name,h in mf['files_sha256'].items():assert digest(pub/name)==h,name
    report=read_json(pub/'summary.json')
    private=report['private_parts_sha256']
    assert len(private)==60 and mf['private_interfaces']['plans']['parts_sha256']==private
    evidence=read_json(pub/'inputs.json')
    assert not evidence['holdout_accessed']
    for name in ['study_coherent_portfolios.py','coherent_impact_optimizer.py','guarded_impact_optimizer.py']:
        path=Path(__file__).with_name(name)
        assert evidence['source_pins'][str(path.resolve())]==digest(path)
    assert digest(Path(__file__).with_name('coherent_impact_optimizer.py'))=='0b107867df3cbe9873e7fc376ab34c7d88155e82f5754541609f9472588f70a1'
    scores,scales,parent,parent_parts=load_sources()
    day=pd.read_csv(pub/'daily.csv')
    ledger_audit(day,parent)
    ledger=day.set_index(['trade_date','strategy'],verify_integrity=True)
    dec=pd.read_csv(pub/'decisions.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    days=sorted(dec.index.get_level_values(0).unique())
    assert len(dec)==3084 and len(days)==257 and days[-1]<='2024-12-31'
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
    assert len(result)==1542 and all(controls.values())
    # All actual parent portfolio risk flags, including the historical box20 breach,
    # come from the same archived holdings and independent frozen parent evidence.
    parent_dec=pd.read_csv(ANALYSIS/PARENT/'decisions.csv').set_index(['trade_date','strategy']).sort_index()
    riskcols=['used_risk_breach','base_risk_breach','slow_risk_breach','whole_share_breach','whole_name_breach',
              'whole_industry_breach','whole_beta_breach','postfill_forecast_te_used']
    old=parent_dec.loc[parent_dec.index.get_level_values('strategy').isin(CONTROL),riskcols]
    pd.testing.assert_frame_equal(dec.loc[old.index,riskcols],old,check_exact=True)
    assert old.loc[('2024-10-08','hgb_box_fast20'),'used_risk_breach']
    matched_prefix=matched_prefix_check(scales,day)
    rolling=realized_check(day,pub)
    per_arm=[]
    for arm,g in result.groupby('strategy'):
        per_arm.append(dict(strategy=arm,decisions=len(g),security_rows=int(g.rows.sum()),
            accepted=int((~g.blocked).sum()),retains=int(g.blocked.sum()),postfill_outer_breaches=int(g.any_outer.sum()),
            mean_matched_coordinate_box_penalty=float(g.full_box_penalty.mean()),
            max_objective_error_nav=float(g.objective_error.max()),max_postfill_effective_te=float(g.effective_te.max()),
            average_planned_uncertainty_penalty_nav=float(g.planned_penalty.mean()),
            average_postfill_uncertainty_penalty_nav=float(g.postfill_penalty.mean()),
            maximum_stock_balance_error_cny=float(g.cny_max_error.max()),max_outside=float(g.outside_weight.max())))
    plan_sha=digest(CONFIG.with_name('coherent-statistics-20261211-v1.json'))
    assert plan_sha=='03b24a03098adae7e9edd537837e4accf11533f3dae6ed48eb20953542c73f4b'
    assert plan_sha==evidence['source_pins'][str(CONFIG.with_name('coherent-statistics-20261211-v1.json').resolve())]
    cal_receipt=digest(ANALYSIS/'csi1000-fast-risk-independent-audit-20261211-v1/scales.json')
    assert cal_receipt==evidence['independent_private_scale_gate']['receipt_sha256']
    result.loc[result.any_outer|result.blocked,['trade_date','strategy','status','any_outer','base_te','effective_te',
        'desired_cny','filled_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny','missing_input_cny']].to_csv(
            OUT/'exceptions.csv',index=False,mode='x')
    rolling.to_csv(OUT/'realized.csv',index=False,mode='x')
    pd.DataFrame(per_arm).to_csv(OUT/'accounts.csv',index=False,mode='x')
    put(OUT/'accounts.json',dict(passed=True,holdout_accessed=False,study_manifest_sha256=digest(pub/'manifest.json'),
        source_config_sha256=CONFIG_SHA,source_parent_manifest_sha256=read_json(CONFIG)['source_study_manifest_sha256'],
        source_alpha_manifest_sha256=read_json(CONFIG)['source_scores_manifest_sha256'],
        source_scales_manifest_sha256=read_json(CONFIG)['source_scales_manifest_sha256'],
        decision_groups=len(result),optimized_security_rows=int(result.rows.sum()),control_exact_stock_rows=controls,
        by_strategy={a['strategy']:a for a in per_arm},source_scale_receipt_sha256=cal_receipt,financial_plan_sha256=CONFIG_SHA,statistical_plan_sha256=plan_sha,
        control_exact_daily_cells=6*1212*20,private_parts_sha256=private,retained=retains,
        matched_single_source_prefix=matched_prefix,parent_postfill_outer_breach_20241008_preserved=True,
        limitations='Whole-vector extreme outcomes are a scenario on two heads of the same HGB model. Unobserved liquidation returns, historical benchmark availability and independent out-of-sample validation remain unresolved.'))
    files=['protocol.json','exceptions.csv','realized.csv','accounts.csv','accounts.json']
    scripts=['audit_coherent_portfolios.py','audit_consensus_portfolios.py','study_coherent_portfolios.py','coherent_impact_optimizer.py','guarded_impact_optimizer.py',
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
    assert receipt['passed'] and receipt['decision_groups']==1542 and len(receipt['private_parts_sha256'])==60
    print('PASS coherent independent audit')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Verify public receipt and source hashes only')
    if parser.parse_args().check:check()
    else:run()
