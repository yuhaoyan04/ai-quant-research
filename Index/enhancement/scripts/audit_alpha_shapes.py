"""Verify frozen score shapes and all nine accounts without constructing new portfolios."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_oldsignal_refinement import holdings
from audit_supervised_quote_study import ANALYSIS,DATA,decision_market,put,read_json
from audit_weekly_subsets_independent import digest,near

SHAPES='csi1000-alpha-shapes-20261211-v1'
STUDY='csi1000-alpha-shape-portfolios-20261211-v1'
OUT=ANALYSIS/'csi1000-alpha-shape-independent-audit-20261211-v1'
MODEL='csi1000-final-quote-models-20261210-v1'
PARENT='csi1000-supervised-enhancement-20261210-v1'
NEW=['ridge_cardinal','hgb_cardinal','old_cubic','hgb_blend_cubic']
CONTROLS=['raw_old_guarded','passive_weekly','ridge_rank','hgb_rank','hgb_old_blend']
KEYS=['trade_date','security_id']
PRED_PIN='1e584a374df81a10683f99247fa0d8fdc4652ae5dcf56552dc928ede768954ad'
PARENT_PIN='55ada6997f0418a86b1ca98ecde8f389292cb6e6c9b1a679ef85be663583d167'


def scale(values,target):
    a=np.asarray(values,float);t=np.asarray(target,float)
    center=a-a.mean()
    if t.std()==0:return np.zeros(len(t))
    if center.std()==0:return t-t.mean()
    return center*(t.std()/center.std())


def score_check():
    pub=ANALYSIS/SHAPES;private=DATA/SHAPES;manifest=read_json(pub/'manifest.json')
    source=DATA/MODEL/'scores.parquet';assert digest(source)==PRED_PIN
    cols=KEYS+['signal_date','model_fit_date','x_eligible','date_fallback','date_coverage','legacy_blend',
               'score_hgb_old_blend','raw_pred_ridge','raw_pred_hgb','fallback_reason']
    qa=pd.read_csv(pub/'decision_quality.csv').set_index(['trade_date','arm'],verify_integrity=True)
    for name,h in manifest['files_sha256'].items():assert digest(pub/name)==h
    original=pd.read_parquet(source,columns=cols).set_index(KEYS,verify_integrity=True).sort_index()
    shaped=pd.read_parquet(private/'scores.parquet').set_index(KEYS,verify_integrity=True).sort_index()
    assert original.index.equals(shaped.index) and len(shaped)==257000
    assert digest(private/'scores.parquet')==manifest['scores_sha256']
    legacy_path=DATA/'csi1000-causal-alpha-20261210-v1/scores.parquet'
    assert digest(legacy_path)=='2ddfbbdf175c5946cb0eb5c92120a49e6e5c1763aef6b537bcd47d675e6a01c0'
    old=pd.read_parquet(legacy_path,columns=KEYS+['legacy_blend']).set_index(KEYS).sort_index().legacy_blend
    pd.testing.assert_series_equal(original.legacy_blend,old,check_exact=True)
    max_diff=0.;max_sd_err=0.;eligible_rows=fallback_rows=groups=0;tie_rows=[]
    for day,y in shaped.groupby(level='trade_date'):
        assert '2020-01-01'<=day<='2024-12-31' and len(y)==1000
        x=original.loc[y.index]
        assert x.signal_date.nunique()==x.model_fit_date.nunique()==1
        assert x.signal_date.iat[0]<day and x.model_fit_date.iat[0]==day[:4]+'-01-01'<day
        ok=x.x_eligible.to_numpy(bool);old=x.legacy_blend.to_numpy()
        assert np.array_equal(y.x_eligible,ok) and np.array_equal(x.signal_date,y.signal_date)
        assert x.date_coverage.eq(ok.mean()).all() and x.date_fallback.eq(ok.mean()<.8).all()
        eligible_rows+=int(ok.sum());fallback_rows+=int((~ok).sum());groups+=1
        values={'old_cubic':scale(old**3,old),'hgb_blend_cubic':scale(x.score_hgb_old_blend.to_numpy()**3,old)}
        for model in ['ridge','hgb']:
            raw=x['raw_pred_'+model].to_numpy()[ok]
            assert np.isfinite(raw).all()
            fallback=old.copy()
            if ok.mean()>=.8:
                ranks=pd.Series(raw).rank(method='average').to_numpy()
                rank=(2*(ranks-1)/(len(ranks)-1)-1) if len(ranks)>1 else np.zeros(len(ranks))
                rank-=rank.mean()
                center=raw-raw.mean()
                fallback[ok]=center*(rank.std()/center.std()) if center.std()>0 else 0.
                near(fallback[ok].mean(),0.,'eligible centered predictions')
                near(fallback[ok].std(),rank.std(),'eligible cardinal versus ordinal dispersion')
                row=qa.loc[(day,model+'_cardinal')]
                near(row.eligible_prefull_sd,fallback[ok].std(),'published eligible SD')
                near(row.eligible_prefull_mean,fallback[ok].mean(),'published eligible mean')
                near(row.eligible_rank_sd,rank.std(),'published eligible rank SD')
            lane=model+'_cardinal'
            values[lane]=scale(fallback,old)
            if ok.mean()>=.8:
                ordered=np.argsort(raw,kind='stable')
                assert np.all(np.diff(y['score_'+lane].to_numpy()[ok][ordered])>=-1e-13)
        for lane,value in values.items():
            if lane in ['old_cubic','hgb_blend_cubic']:
                source_order=old if lane=='old_cubic' else x.score_hgb_old_blend.to_numpy()
                i=np.argsort(source_order,kind='stable')
                z=y['score_'+lane].to_numpy()[i];u=source_order[i]
                assert np.all(np.diff(z)>=0)
                edges=np.r_[0,np.flatnonzero(np.diff(z)!=0)+1,len(z)]
                merged_pairs=merged_groups=0;max_span=max_peak_alpha=0.
                cube=u**3;mult=old.std()/np.std(cube)
                for left,right in zip(edges[:-1],edges[1:]):
                    if right-left<=1 or u[right-1]==u[left]:continue
                    block=u[left:right];_,counts=np.unique(block,return_counts=True)
                    pairs=((right-left)*(right-left-1)-np.sum(counts*(counts-1)))//2
                    merged_pairs+=int(pairs);merged_groups+=1
                    max_span=max(max_span,float(u[right-1]-u[left]))
                    max_peak_alpha=max(max_peak_alpha,float(.0025*mult*(cube[right-1]-cube[left])))
                tie_rows.append(dict(trade_date=day,arm=lane,new_tie_groups=merged_groups,new_tie_pairs=merged_pairs,
                    max_original_score_span=max_span,max_original_alpha_span=.0025*max_span,
                    max_cubic_alpha_spread_before_centering=max_peak_alpha,adjacent_inversions=0))
            assert y['uses_supervised_model_'+lane].eq(lane!='old_cubic').all()
            if lane=='old_cubic':assert y['source_model_fit_date_'+lane].isna().all() and y['fallback_reason_'+lane].eq('not_applicable').all()
            else:assert np.array_equal(y['source_model_fit_date_'+lane],x.model_fit_date)
            assert np.array_equal(y.date_coverage,x.date_coverage) and np.array_equal(y.date_fallback,x.date_fallback)
            actual=y['score_'+lane].to_numpy();alpha=y['alpha_'+lane].to_numpy()
            diff=float(np.max(np.abs(actual-value)));max_diff=max(diff,max_diff)
            assert diff<1e-12 and np.allclose(alpha,.0025*value,rtol=1e-13,atol=1e-15)
            near(actual.mean(),0,lane+' mean');max_sd_err=max(max_sd_err,float(abs(actual.std()-old.std())))
        assert max_sd_err<1e-12
    assert groups==257
    ties=pd.DataFrame(tie_rows)
    if (OUT/'order.csv').exists():
        pd.testing.assert_frame_equal(pd.read_csv(OUT/'order.csv'),ties,check_exact=False,atol=1e-25,rtol=1e-12)
    else:ties.to_csv(OUT/'order.csv',index=False,mode='x')
    receipt=dict(passed=True,decisions=groups,member_rows=len(shaped),score_cells=4*len(shaped),
        eligible_rows=eligible_rows,member_fallback_rows=fallback_rows,max_score_absolute_difference=max_diff,
        max_legacy_sd_difference=max_sd_err,eligible_cardinal_order_preserved=True,
        prediction_source_sha256=PRED_PIN,source_manifest_sha256=digest(pub/'manifest.json'),
        scores_sha256=digest(private/'scores.parquet'),holdout_accessed=False,future_labels_read=False)
    if (OUT/'scores.json').exists():assert receipt==read_json(OUT/'scores.json')
    else:put(OUT/'scores.json',receipt)


def ledgers(daily,prior10):
    v3=ANALYSIS/'csi1000-alpha-allocation-20261210-v3/daily.csv'
    assert digest(v3)=='2b48d1cf54ea1c2dab6208f4102d436d5ce6a9b8d272093a907c6f0a29062305'
    original=pd.read_csv(v3)
    assert len(daily)==9*1212 and set(daily.strategy)==set(NEW+CONTROLS)
    for arm in CONTROLS:
        prior=original if arm in ('raw_old_guarded','passive_weekly') else prior10
        oldname='oldalpha_guarded' if arm=='raw_old_guarded' else arm
        baseline=prior.loc[prior.strategy.eq(oldname)].sort_values('trade_date').reset_index(drop=True)
        test=daily.loc[daily.strategy.eq(arm),baseline.columns].sort_values('trade_date').reset_index(drop=True).assign(strategy=oldname)
        assert len(baseline.columns)==20
        pd.testing.assert_frame_equal(test,baseline,check_exact=True)
    for arm,g in daily.groupby('strategy'):
        assert len(g)==1212 and g.trade_date.max()=='2024-12-31'
        g=g.sort_values('trade_date');prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        near(g.prior_stock_cny+g.prior_cash_cny,prev,'prior capital',1e-4)
        near(g.post_trade_stock_cny,g.opening_stock_cny+g.buy_cny-g.sell_cny,'stock ledger',1e-4)
        near(g.post_trade_cash_cny,g.prior_cash_cny-g.buy_cny+g.sell_cny-g.fees_cny,'cash ledger',1e-4)
        near(g.nav,g.close_stock_cny+g.post_trade_cash_cny,'NAV',1e-4)
        near(g.nav,prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,'daily gross and fee',1e-4)
        assert g.post_trade_cash_cny.ge(0).all()


def transfer(root,d,alpha,planned,post):
    data=dict(estimated_alpha_dot_active_planned=float(alpha@planned),
              estimated_alpha_dot_active_postfill=float(alpha@post),
              risk_space_tc_planned=np.nan,risk_space_tc_postfill=np.nan,tc_status='valid')
    if not np.isfinite(alpha).all() or not np.isfinite(root).all() or not np.isfinite(d).all() or np.any(d<=0):
        data['tc_status']='invalid_input';return data
    if not np.any(alpha):
        data['tc_status']='zero_alpha';return data
    inv_d_alpha=alpha/d
    middle=np.eye(root.shape[0])+(root/d)@root.T
    try:factor=np.linalg.solve(middle,root@inv_d_alpha)
    except np.linalg.LinAlgError:
        data['tc_status']='solve_failed';return data
    inv_alpha=inv_d_alpha-(root.T@factor)/d
    alpha_risk=alpha@inv_alpha
    if not np.isfinite(alpha_risk) or alpha_risk<=0:
        data['tc_status']='invalid_inverse_quadratic';return data
    for name,a in [('planned',planned),('postfill',post)]:
        active_var=np.sum((root@a)**2)+d@(a*a)
        denom=np.sqrt(active_var*alpha_risk)
        if not np.isfinite(denom) or denom<=0:
            data['tc_status']='zero_or_invalid_'+name+'_risk';continue
        tc=data['estimated_alpha_dot_active_'+name]/denom
        if not np.isfinite(tc) or abs(tc)>1+1e-10:
            data['tc_status']='invalid_'+name+'_cosine';continue
        data['risk_space_tc_'+name]=float(tc)
    return data


def account_check():
    pub=ANALYSIS/STUDY;private=DATA/STUDY;summary=read_json(pub/'summary.json')
    mf=read_json(pub/'manifest.json')
    for name,h in mf['files_sha256'].items():assert digest(pub/name)==h
    parent=ANALYSIS/PARENT
    assert digest(parent/'manifest.json')==PARENT_PIN
    pins=read_json(parent/'summary.json')['private_parts_sha256']
    assert digest(parent/'daily.csv')==read_json(parent/'manifest.json')['files_sha256']['daily.csv']
    daily=pd.read_csv(pub/'daily.csv');ledgers(daily,pd.read_csv(parent/'daily.csv'))
    accounts=daily.set_index(['trade_date','strategy'],verify_integrity=True)
    dec=pd.read_csv(pub/'decisions.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    assert len(dec)==257*9
    q=read_json(OUT/'scores.json')
    sp=DATA/SHAPES/'scores.parquet';assert digest(sp)==q['scores_sha256']
    scores=pd.read_parquet(sp).set_index(KEYS,verify_integrity=True)
    sig={arm:scores[['alpha_'+arm]].rename(columns={'alpha_'+arm:'alpha_old'}) for arm in NEW}
    risk_path=DATA/'fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
    assert digest(risk_path)=='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'
    with risk_path.open('rb') as stream:risk=pickle.load(stream)
    raw_path=DATA/MODEL/'scores.parquet';assert digest(raw_path)==PRED_PIN
    parent_alpha=pd.read_parquet(raw_path,columns=KEYS+['legacy_blend','ridge_rank','hgb_rank','hgb_old_blend']).set_index(KEYS,verify_integrity=True)
    market=decision_market(dec.index.get_level_values('trade_date').unique())
    exact={arm:0 for arm in CONTROLS};results=[];allocation=[]
    for file,sha in sorted(summary['private_parts_sha256'].items()):
        path=private/file;assert digest(path)==sha
        arm=path.parent.parent.name;year=int(path.parent.name)
        assert 2020<=year<=2024 and arm in NEW+CONTROLS
        f=pq.ParquetFile(path).read().to_pandas()
        assert f.strategy.eq(arm).all() and f.trade_date.str.startswith(str(year)).all()
        for day,g in f.groupby('trade_date'):
            row=dec.loc[(day,arm)];a=(g.postfill_weight-g.benchmark_open_weight).to_numpy()
            is_member=g.benchmark_weight.gt(0).to_numpy();positive=np.maximum(a[is_member],0.)
            total=positive.sum();squares=positive@positive
            outside=g.loc[~is_member,'postfill_weight'].sum();cash=g.postfill_cash_weight.iat[0]
            share=(np.abs(a).sum()+cash)/2
            near(share,row.postfill_share,'cash-inclusive active share')
            near(outside,row.outside_weight,'outside weight')
            fr=risk[day];loc=fr['ids'].get_indexer(g.security_id);assert np.all(loc>=0)
            te=np.sqrt(252*(np.square(fr['root'][:,loc]@a).sum()+fr['d'][loc]@np.square(a)))
            near(te,row.postfill_forecast_te_used,'postfill TE all nine')
            if arm in NEW:alpha=g.expected_alpha.to_numpy()
            elif arm=='passive_weekly':alpha=np.zeros(len(g))
            else:
                pf=parent_alpha.loc[day].reindex(g.security_id)
                series=.0025*pf.legacy_blend if arm=='raw_old_guarded' else pf[arm]
                assert np.array_equal(series.notna(),is_member)
                alpha=series.fillna(0).to_numpy()
            t=transfer(fr['root'][:,loc],fr['d'][loc],alpha,(g.target_weight-g.benchmark_weight).to_numpy(),a)
            allocation.append(dict(**t,trade_date=day,strategy=arm,in_basket_positive_active_weight=total,
                in_basket_overweight_count_gt_1e_10=int(np.sum(positive>1e-10)),
                in_basket_effective_positive_names=(total**2/squares if squares>0 else 0),
                outside_weight=outside,cash_weight=cash,active_share=share,postfill_forecast_te=te))
        if arm in CONTROLS:
            parent_path=DATA/PARENT/file;assert digest(parent_path)==pins[file]
            cols=KEYS+['benchmark_weight','current_weight','target_weight','postfill_weight','benchmark_open_weight',
               'current_open_weight','buy_cny','sell_cny','prior_nav_cny','postfill_nav_cny','prior_cash_cny','postfill_cash_cny',
               'overnight_factor','prior_adv_cny','prior_volatility','planned_cash','postfill_cash_weight','outside','locked','risk_stale']
            ref=pq.ParquetFile(parent_path).read(columns=cols).to_pandas().sort_values(KEYS).reset_index(drop=True)
            got=f[cols].sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(got,ref,check_exact=True)
            assert f.execution_mode.eq('archived_target_replay').all() and (f.expected_alpha==0).all()
            exact[arm]+=len(f)
            continue
        for day,g in f.groupby('trade_date'):
            r=dec.loc[(day,arm)];cash=accounts.loc[(day,arm)]
            assert g.execution_mode.eq('optimized').all() and r.execution_mode=='optimized'
            assert r.risk_multiplier==1 and g.risk_multiplier.eq(1.).all()
            assert g.signal_date.eq(r.signal_date).all() and r.signal_date<day
            qt=market[day].reindex(g.security_id)
            near(g.overnight_factor,qt.over.fillna(1),'quote opening adjustment',1e-14)
            for side in ('buy','sell'):
                cap=np.where(qt[side].astype('boolean').fillna(False),qt.cap.fillna(0),0)
                assert np.all(g[side+'_cny'].to_numpy()<=cap+1e-6)
            X=scores.loc[day].reindex(g.security_id)
            assert g.eligibility_applies.eq(arm!='old_cubic').all()
            assert np.array_equal(g.fallback_reason,X['fallback_reason_'+arm].fillna('outside'))
            assert np.array_equal(g.x_eligible,X.x_eligible.astype('boolean').fillna(False))
            if arm=='old_cubic':
                assert g.source_model_fit_date.fillna('').eq('').all() and pd.isna(r.model_fit_date)
            else:
                assert g.source_model_fit_date.eq(day[:4]+'-01-01').all() and r.model_fit_date==day[:4]+'-01-01'<day
            near(g.postfill_nav_cny,cash.post_trade_stock_cny+cash.post_trade_cash_cny,'postfill NAV',1e-4)
            near(g.prior_cash_cny,cash.prior_cash_cny,'prior cash',1e-4)
            near(g.postfill_cash_cny,cash.post_trade_cash_cny,'postfill cash',1e-4)
            plan,actual,report=holdings(g,cash,r,risk[day],sig[arm],1.)
            for key,val in [('planned_base_forecast_te',plan['base']),('planned_forecast_te_used',plan['used']),
                            ('postfill_base_forecast_te',actual['base']),('postfill_forecast_te_used',actual['used'])]:
                near(r[key],val,key)
            flags={'used_risk_breach':actual['used']>.008+1e-6,'base_risk_breach':actual['base']>.008+1e-6,
                   'whole_share_breach':actual['share']>.05+1e-6,'whole_name_breach':actual['name']>.005+1e-6,
                   'whole_industry_breach':actual['industry']>.02+1e-6,'whole_beta_breach':abs(actual['beta_style'])>.05+1e-6}
            for k,v in flags.items():assert bool(r[k])==bool(v)
            fr=risk[day];stale=fr['stale'][fr['ids'].get_indexer(g.security_id)]
            assert np.array_equal(stale,g.risk_stale)
            near(g.loc[stale,'postfill_weight'].sum(),r.postfill_stale_risk_weight,'stale risk')
            results.append(dict(**report,outer=any(flags.values()),post_te=actual['used']))
    facts=pd.DataFrame(results)
    assert len(facts)==1028 and facts.groupby('strategy').size().eq(257).all() and len(summary['private_parts_sha256'])==45
    assert all(exact.values())
    allocation=pd.DataFrame(allocation)
    assert len(allocation)==9*257 and not allocation.duplicated(['trade_date','strategy']).any()
    allocation.sort_values(['trade_date','strategy']).to_csv(OUT/'allocation.csv',index=False,mode='x')
    arms={a:dict(rows=int(g.rows.sum()),decisions=len(g),statuses=g.status.value_counts().to_dict(),
        retained=int(g.blocked.sum()),outer_breach=int(g.outer.sum()),max_postfill_te=float(g.post_te.max())) for a,g in facts.groupby('strategy')}
    put(OUT/'accounts.json',dict(passed=True,new_decisions=len(facts),new_stock_rows=int(facts.rows.sum()),by_strategy=arms,
        control_exact_stock_rows=exact,control_exact_daily_cells=5*1212*20,max_stock_reconciliation_error_cny=float(facts.cny_max_error.max()),
        private_parts_sha256=summary['private_parts_sha256'],study_manifest_sha256=digest(pub/'manifest.json'),
        parent_study_manifest_sha256=PARENT_PIN,scores_receipt_sha256=digest(OUT/'scores.json'),holdout_accessed=False))


def finalize():
    s=read_json(OUT/'scores.json');a=read_json(OUT/'accounts.json')
    assert s['passed'] and a['passed'] and s['source_manifest_sha256']==digest(ANALYSIS/SHAPES/'manifest.json')
    assert a['study_manifest_sha256']==digest(ANALYSIS/STUDY/'manifest.json')
    alpha_source=Path(__file__).with_name('build_alpha_shapes.py')
    engine=Path(__file__).with_name('study_alpha_shapes.py')
    assert read_json(ANALYSIS/SHAPES/'manifest.json')['code_sha256']==digest(alpha_source)
    locked=read_json(ANALYSIS/STUDY/'inputs.json')['source_pins']
    assert locked[str(engine.resolve())]==digest(engine)
    validation=ANALYSIS/'csi1000-alpha-shape-validation-20261211-v1'
    v=read_json(validation/'receipt.json')
    assert v['original_builtin_check_failed'] and v['independent_check_passed'] and v['source_scores_sha256']==s['scores_sha256']
    decisions=pd.read_csv(ANALYSIS/STUDY/'decisions.csv')
    blocked=decisions.loc[decisions.strategy.isin(NEW)&decisions.status.str.endswith('_retain_actual')]
    fallback=[]
    for row in blocked.itertuples():
        day=row.trade_date;arm=row.strategy
        file=f'plans/{arm}/{day[:4]}/data.parquet';path=DATA/STUDY/file
        assert digest(path)==a['private_parts_sha256'][file]
        g=pd.read_parquet(path,filters=[('trade_date','=',day)])
        current=g.current_weight.to_numpy();b=g.benchmark_weight.to_numpy();active=current-b
        hi=np.minimum(np.maximum(.01,b)-b,.004);lo=np.maximum(-b,-.004)
        outside=g.outside.to_numpy();hi[outside]=np.minimum(hi[outside],current[outside])
        delta=np.maximum.reduce([np.zeros(len(g)),active-hi,lo-active])
        obstructed=g.locked.to_numpy()&(delta>1e-10)
        assert np.array_equal(g.target_weight,current)
        if 'locked_name_infeasible' in row.status:assert obstructed.any()
        fallback.append(dict(trade_date=day,strategy=arm,status=row.status,locked_name_conflicts=int(obstructed.sum()),
            conflicts_outside=int((obstructed&outside).sum()),locked_underweights=int((obstructed&(active<lo)).sum()),
            max_bound_violation_weight=float(delta[obstructed].max()) if obstructed.any() else 0.,
            largest_conflicting_absolute_active_weight=float(np.abs(active[obstructed]).max()) if obstructed.any() else 0.,
            all_targets_equal_current=True,executed_buy_cny=float(g.buy_cny.sum()),executed_sell_cny=float(g.sell_cny.sum())))
    put(OUT/'retained.json',dict(decisions=fallback,thresholds_preserved=True))
    names=['audit_alpha_shapes.py','audit_oldsignal_refinement.py','audit_supervised_quote_study.py','audit_weekly_subsets_independent.py',
           'study_alpha_shapes.py','build_alpha_shapes.py']
    put(OUT/'manifest.json',dict(passed=True,holdout_accessed=False,upstream_original_builtin_check_failed=True,
        upstream_independent_validation_manifest_sha256=digest(validation/'manifest.json'),scope='2019–2024 price-only development evidence',
        files_sha256={name:digest(OUT/name) for name in ['protocol.json','scores.json','accounts.json','allocation.csv','order.csv','retained.json']},
        code_sha256={name:digest(Path(__file__).with_name(name)) for name in names}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['scores','accounts','finalize','check'])
    mode=parser.parse_args().mode
    if mode=='scores':score_check()
    elif mode=='accounts':account_check()
    elif mode=='finalize':finalize()
    else:
        mf=read_json(OUT/'manifest.json')
        for name,h in mf['files_sha256'].items():assert digest(OUT/name)==h
        for name,h in mf['code_sha256'].items():assert digest(Path(__file__).with_name(name))==h
        print('PASS public files and audit/producer code')
