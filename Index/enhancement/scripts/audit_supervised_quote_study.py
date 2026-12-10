"""Read-only audit of the fixed annual quote models and funded enhancement accounts."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_subsets_independent import digest,near,portfolio_risk
from index_paths import ENHANCEMENT

FEATURE='final-quote-supervised-features-20261210-v1'
MODEL='csi1000-final-quote-models-20261210-v1'
STUDY='csi1000-supervised-enhancement-20261210-v1'
RECEIPT='csi1000-supervised-independent-audit-20261210-v1'
ANALYSIS=ENHANCEMENT/'analysis'
DATA=ENHANCEMENT/'data'
OUT=ANALYSIS/RECEIPT
FEATURE_HASH='f64bc92b77cc84ed68283850e4523be0fb86cbede4857aeadbba3ca34816ced1'
COLS=[f'x{i:02d}' for i in range(1,19)]
NEW=('ridge_rank','hgb_rank','ridge_old_blend','hgb_old_blend')
ARM_SET=set(NEW)|{'passive_weekly','raw_old_guarded'}


def read_json(p):return json.loads(p.read_text())


def put(p,v):
    with p.open('x') as f:
        json.dump(v,f,indent=2,allow_nan=False)
        f.write('\n')


def read_features():
    mpath=ANALYSIS/FEATURE/'manifest.json'
    assert digest(mpath)==FEATURE_HASH
    mf=read_json(mpath);tables={}
    assert mf['feature_columns']==COLS
    for file,want in mf['private_files_sha256'].items():
        p=DATA/FEATURE/file;assert digest(p)==want
        year=int(p.parent.name.split('=')[1]);assert 2016<=year<=2024
        cols=['trade_date','security_id','feature_date','x_eligible','open5d','is_train_anchor','label_exit','label_known','target',*COLS]
        f=pd.read_parquet(p,columns=cols)
        assert f.trade_date.str.startswith(str(year)).all() and f.feature_date.lt(f.trade_date).all()
        valid=f.target.notna()
        assert f.loc[valid,'x_eligible'].all() and f.loc[valid,'is_train_anchor'].all()
        assert f.loc[valid,'label_known'].gt(f.loc[valid,'label_exit']).all()
        assert f.loc[f.x_eligible,COLS].notna().all(axis=None)
        assert (f.x_eligible&f.open5d.isna()).any() and (~f.x_eligible&f.open5d.notna()).any()
        tables[year]=f
    return tables


def training_evidence(tables,year,coef,intercept):
    # Check first-order conditions on the independently reconstructed training set.
    cutoff=f'{year}-01-01';sumx=np.zeros(18);sumxx=np.zeros((18,18));sumxy=np.zeros(18);sumy=0.
    n=days=purged=0;end=known=''
    for y in range(year-4,year):
        f=tables[y];valid=f.is_train_anchor&f.x_eligible&f.target.notna()
        mature=f.label_known.fillna('9999').lt(cutoff)
        purged+=int((valid&~mature).sum());g=f.loc[valid&mature]
        assert g.trade_date.lt(cutoff).all() and g.label_known.lt(cutoff).all()
        n+=len(g);days+=g.trade_date.nunique()
        # One total unit for every date here; multiply by n/days for mean-one row weights below.
        wt=1/g.groupby('trade_date').target.transform('size').to_numpy(float)
        near(pd.Series(wt,index=g.index).groupby(g.trade_date).sum(),1,'equal date training weight')
        x=g[COLS].to_numpy(float);t=g.target.to_numpy(float)
        sumx+=wt@x;sumy+=float(wt@t);sumxx+=x.T@(wt[:,None]*x);sumxy+=x.T@(wt*t)
        end=max(end,g.trade_date.max());known=max(known,g.label_known.max())
    bias_resid=float(abs((sumy-sumx@coef)/days-intercept))
    grad=(sumxx@coef+sumx*intercept-sumxy)/days+.001*coef
    assert bias_resid<1e-7 and np.max(np.abs(grad))<1e-7,'Unmatched Ridge first-order conditions'
    return dict(year=year,first_calendar_year=year-4,last_calendar_year=year-1,rows=n,anchors=days,
        excluded_unmatured_targets=purged,last_train_anchor=end,last_known=known,penalty=n*.001,
        ridge_max_normal_equation_residual=float(np.abs(grad).max()),ridge_intercept_residual=bias_resid)


def control_ledgers(daily):
    assert set(daily.strategy)==ARM_SET
    source=ANALYSIS/'csi1000-alpha-allocation-20261210-v3/daily.csv'
    assert digest(source)=='2b48d1cf54ea1c2dab6208f4102d436d5ce6a9b8d272093a907c6f0a29062305'
    old=pd.read_csv(source)
    for arm,prior in [('passive_weekly','passive_weekly'),('raw_old_guarded','oldalpha_guarded')]:
        desired=old.loc[old.strategy.eq(prior)].sort_values('trade_date').reset_index(drop=True)
        got=daily.loc[daily.strategy.eq(arm),desired.columns].assign(strategy=prior).sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(got,desired,check_exact=True)
    assert len(daily)==6*1212 and daily.trade_date.max()=='2024-12-31'
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date');prior=np.r_[1e9,g.nav.to_numpy()[:-1]]
        near(g.prior_stock_cny+g.prior_cash_cny,prior,'prior balance',1e-4)
        near(g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,g.post_trade_cash_cny,'cash balance',1e-4)
        near(g.opening_stock_cny+g.buy_cny-g.sell_cny,g.post_trade_stock_cny,'stock balance',1e-4)
        near(g.close_stock_cny+g.post_trade_cash_cny,g.nav,'close portfolio',1e-4)
        near(prior+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,g.nav,'P&L balance',1e-4)
        assert g.post_trade_cash_cny.ge(0).all()


def normalized(z,old):
    z=np.array(z,float);center=z-z.mean();sd=np.std(center);ref=np.std(old)
    if ref==0:return np.zeros(len(z))
    if sd==0:return old-old.mean()
    return center*(ref/sd)


def model_audit():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from threadpoolctl import threadpool_limits
    import joblib
    pub=ANALYSIS/MODEL;private=DATA/MODEL;m=read_json(pub/'manifest.json')
    assert m['feature_manifest_sha256']==FEATURE_HASH and not m['holdout_accessed']
    for name,h in m['private_files_sha256'].items():assert digest(private/name)==h,name
    for name,h in m['files_sha256'].items():assert digest(pub/name)==h,name
    tables=read_features();scores=pd.read_parquet(private/'scores.parquet')
    keys=['trade_date','security_id']
    assert len(scores)==257000 and not scores.duplicated(keys).any()
    legacy_path=DATA/'csi1000-causal-alpha-20261210-v1/scores.parquet'
    basket_path=DATA/'csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
    assert digest(legacy_path)=='2ddfbbdf175c5946cb0eb5c92120a49e6e5c1763aef6b537bcd47d675e6a01c0'
    assert digest(basket_path)=='76f19ec7d0cc099e0ac05b50afa923913e328c0dfdaeaa30e24a5d8260de4f6a'
    legacy=pd.read_parquet(legacy_path,columns=[*keys,'legacy_blend']).set_index(keys).sort_index()
    basket=pd.read_parquet(basket_path,columns=keys).set_index(keys).sort_index()
    assert scores.set_index(keys).sort_index().index.equals(basket.index)
    pd.testing.assert_series_equal(legacy.legacy_blend,scores.set_index(keys).sort_index().legacy_blend,check_exact=True)
    hgb_params=dict(loss='squared_error',learning_rate=.05,max_iter=100,max_leaf_nodes=15,min_samples_leaf=200,
                    l2_regularization=10,max_bins=63,early_stopping=False,random_state=42)
    fit=pd.read_csv(pub/'annual_fit_audit.csv').set_index(['fit_year','model'])
    purge=pd.read_csv(pub/'purge_audit.csv').set_index('fit_date')
    annual=[];observed=0;unobs=0;max_pred=0.;max_scaled=0.;fallback_days=0
    for year in range(2020,2025):
        models={model:joblib.load(private/'models'/f'{model}-{year}.joblib') for model in ['ridge','hgb']}
        ridge=models['ridge'];hgb=models['hgb']
        assert isinstance(ridge,Ridge) and isinstance(hgb,HistGradientBoostingRegressor)
        assert ridge.fit_intercept and ridge.solver=='cholesky' and ridge.n_features_in_==hgb.n_features_in_==18
        assert all(hgb.get_params()[k]==v for k,v in hgb_params.items()) and hgb.n_iter_==100
        stats=training_evidence(tables,year,ridge.coef_,ridge.intercept_)
        near(ridge.alpha,stats['penalty'],'Ridge penalty')
        cutoff=f'{year}-01-01'
        assert stats['excluded_unmatured_targets']==purge.loc[cutoff,'finite_target_unmatured_label']
        for name in models:
            row=fit.loc[(year,name)]
            assert (row.rows,row.dates,row.label_known_max,row.training_last_trade_date)==(stats['rows'],stats['anchors'],stats['last_known'],stats['last_train_anchor'])
        score=scores.loc[scores.trade_date.str.startswith(str(year))].sort_values(keys).reset_index(drop=True)
        archived=pd.read_parquet(private/'scores_by_year'/f'{year}.parquet').sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(score,archived,check_exact=True)
        feature=tables[year].set_index(keys)
        xx=feature.reindex(pd.MultiIndex.from_frame(score[keys]))
        good=xx.x_eligible.astype('boolean').fillna(False).to_numpy(bool)
        assert np.array_equal(good,score.x_eligible)
        assert np.array_equal(xx.feature_date.notna(),score.feature_row_present)
        assert score.model_fit_date.eq(cutoff).all() and score.signal_date.lt(score.trade_date).all()
        assert np.array_equal(xx.loc[good,'feature_date'],score.loc[good,'signal_date'])
        observed+=int((good&xx.open5d.notna().to_numpy()).sum());unobs+=int((good&xx.open5d.isna().to_numpy()).sum())
        for name,model in models.items():
            with threadpool_limits(limits=2):pred=model.predict(xx.loc[good,COLS].to_numpy(dtype=float))
            assert np.isfinite(pred).all() and score.loc[~good,'raw_pred_'+name].isna().all()
            delta=np.abs(score.loc[good,'raw_pred_'+name].to_numpy()-pred)
            max_pred=max(max_pred,float(delta.max()));assert delta.max()<1e-12
        for day,s in score.groupby('trade_date'):
            ok=s.x_eligible.to_numpy(bool);old=s.legacy_blend.to_numpy()
            assert s.date_coverage.eq(ok.mean()).all() and s.date_fallback.eq(ok.mean()<.8).all()
            if ok.mean()<.8:fallback_days+=1
            for name in models:
                raw=old.copy()
                if ok.mean()>=.8:
                    v=s.loc[ok,'raw_pred_'+name].rank(method='average').to_numpy(float)
                    rank=2*(v-1)/(len(v)-1)-1 if len(v)>1 else np.zeros(len(v))
                    raw[ok]=rank-rank.mean()
                rank_score=normalized(raw,old);blend=normalized((old+rank_score)/2,old)
                for arm,z in [(name+'_rank',rank_score),(name+'_old_blend',blend)]:
                    diff=np.max(np.abs(s['score_'+arm].to_numpy()-z));max_scaled=max(max_scaled,float(diff))
                    assert diff<1e-12
                    near(s[arm],.0025*z,'applied scale',1e-14);assert np.array_equal(s[arm],s['alpha_'+arm])
                    near(np.std(s['score_'+arm]),np.std(old),'original SD',1e-14)
        annual.append(stats)
    put(OUT/'models.json',dict(passed=True,models=10,annual=annual,all_predictions_recomputed=True,
         eligible_with_Y=observed,eligible_without_Y=unobs,date_level_fallbacks=fallback_days,
         max_prediction_abs_error=max_pred,max_score_abs_error=max_scaled,source_model_manifest=digest(pub/'manifest.json'),
         scores_sha256=m['scores_sha256'],feature_manifest_sha256=FEATURE_HASH,
         limitations='HistGradientBoostingRegressor predictions and settings checked against serialized models. Tree building was not rerun. Ridge additionally verified by independent weighted normal equations.'))


def decision_market(days):
    # Revalue opening marks and both directional fill limits from the underlying quote file.
    root=DATA/'causal-adjusted-quotes-20261210-v1'
    assert digest(root/'manifest.json')=='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
    pinned={r['year']:r['sha256'] for r in read_json(root/'manifest.json')['years']}
    output={}
    for year in range(2020,2025):
        path=root/f'year={year}/data.parquet';assert digest(path)==pinned[year]
        dd=pd.DatetimeIndex(sorted(d for d in days if d[:4]==str(year)))
        q=pd.read_parquet(path,columns=['trade_date','security_id','instrument_id','reference_proxy_return','execution_eligible',
            'is_st','open','close','pre_close','modeled_volume_capacity'],filters=[('trade_date','in',list(dd))])
        for dt,g in q.groupby('trade_date'):
            day=dt.date().isoformat();g=g.set_index('security_id',verify_integrity=True)
            observed=g.execution_eligible.eq(True)&g.is_st.notna()&g.reference_proxy_return.notna()&g.open.gt(0)&g.close.gt(0)
            limits=np.where(g.instrument_id.str.startswith(('sh.688','sh.689'))|
                (g.instrument_id.str.startswith('sz.30')&(day>='2020-08-24')),.20,np.where(g.is_st.eq(1),.05,.10))
            up=np.floor(g.pre_close*(1+limits)*100+.5+1e-9)/100
            down=np.floor(g.pre_close*(1-limits)*100+.5+1e-9)/100
            intra=(g.close/g.open).where(observed,1.)
            output[day]=pd.DataFrame(dict(over=(1+g.reference_proxy_return.fillna(0))/intra,
                buy=observed & g.open.lt(up-1e-8),sell=observed & g.open.gt(down+1e-8),
                cap=(g.modeled_volume_capacity*g.open*.05).fillna(0)))
    assert set(output)==set(days)
    return output


def accounts_audit():
    import pyarrow.parquet as pq
    from audit_oldsignal_refinement import holdings
    pub=ANALYSIS/STUDY;private=DATA/STUDY;summary=read_json(pub/'summary.json')
    final_manifest=read_json(pub/'manifest.json')
    for key,h in final_manifest['files_sha256'].items():assert digest(pub/key)==h,key
    stored=read_json(pub/'inputs.json')
    assert stored['source_pins'][str(Path(__file__).with_name('study_supervised_enhancement.py').resolve())]==digest(Path(__file__).with_name('study_supervised_enhancement.py'))
    assert summary['raw_control_and_passive_exact'] and not summary['holdout_accessed']
    model=read_json(OUT/'models.json');score_path=DATA/MODEL/'scores.parquet'
    assert digest(score_path)==model['scores_sha256']
    scores=pd.read_parquet(score_path).set_index(['trade_date','security_id'],verify_integrity=True)
    # The frozen checker accepts a generic alpha_old Series, and here receives the exact
    # named supervised arm. Archived controls have no fitted alpha in these simulations.
    signal={arm:scores[[arm]].rename(columns={arm:'alpha_old'}) for arm in NEW}
    daily=pd.read_csv(pub/'daily.csv');control_ledgers(daily)
    accounts=daily.set_index(['trade_date','strategy'],verify_integrity=True)
    dec=pd.read_csv(pub/'decisions.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    assert len(dec)==6*257
    risk_path=DATA/'fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
    assert digest(risk_path)=='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'
    with risk_path.open('rb') as f:risk=pickle.load(f)
    old_path=DATA/'csi1000-oldsignal-refinement-20261210-v2/plans.parquet'
    assert digest(old_path)=='f08953a93f248943d7e7e35031fa6d898ae33cbbbd2139866ea7eabea2842772'
    market=decision_market(dec.index.get_level_values('trade_date').unique())
    results=[];exact_rows=0
    for path,sha in sorted(summary['private_parts_sha256'].items()):
        p=private/path;assert digest(p)==sha
        arm=p.parent.parent.name;year=int(p.parent.name)
        assert arm in ARM_SET and 2020<=year<=2024
        frame=pq.ParquetFile(p).read().to_pandas()
        assert frame.strategy.eq(arm).all() and frame.trade_date.str.startswith(str(year)).all()
        if arm not in NEW:
            cols=['trade_date','security_id','benchmark_weight','target_weight','current_weight','postfill_weight',
                'benchmark_open_weight','current_open_weight','buy_cny','sell_cny','prior_nav_cny','overnight_factor',
                'outside','locked','planned_cash','postfill_cash_weight']
            prior=pd.read_parquet(old_path,columns=cols,filters=[('strategy','=',arm),('trade_date','>=',f'{year}-01-01'),('trade_date','<=',f'{year}-12-31')])
            sort=['trade_date','security_id']
            pd.testing.assert_frame_equal(frame[cols].sort_values(sort).reset_index(drop=True),prior.sort_values(sort).reset_index(drop=True),check_exact=True)
            exact_rows+=len(frame)
            assert (frame.expected_alpha==0).all()
            continue
        for day,g in frame.groupby('trade_date'):
            row=dec.loc[(day,arm)];acc=accounts.loc[(day,arm)]
            assert row.execution_mode=='optimized' and g.execution_mode.eq('optimized').all()
            assert row.model_fit_date==day[:4]+'-01-01' and row.model_fit_date<day
            assert g.model_fit_date.eq(row.model_fit_date).all() and g.signal_date.eq(row.signal_date).all()
            assert g.risk_date.eq(row.risk_date).all() and row.risk_multiplier==1
            quote=market[day].reindex(g.security_id)
            near(g.overnight_factor,quote.over.fillna(1),'frozen quote overnight factor',1e-14)
            assert np.all(g.buy_cny.to_numpy()<=np.where(quote.buy.astype('boolean').fillna(False),quote.cap.fillna(0),0)+1e-6)
            assert np.all(g.sell_cny.to_numpy()<=np.where(quote.sell.astype('boolean').fillna(False),quote.cap.fillna(0),0)+1e-6)
            X=scores.loc[day].reindex(g.security_id)
            assert np.array_equal(g.x_eligible,X.x_eligible.astype('boolean').fillna(False))
            assert np.array_equal(g.fallback_reason,X.fallback_reason.fillna('outside'))
            near(g.postfill_nav_cny,acc.post_trade_stock_cny+acc.post_trade_cash_cny,'postfill NAV',.0001)
            near(g.prior_cash_cny,acc.prior_cash_cny,'prior cash',.0001);near(g.postfill_cash_cny,acc.post_trade_cash_cny,'postfill cash',.0001)
            plan,actual,report=holdings(g,acc,row,risk[day],signal[arm],1.)
            for v,col in [(plan['base'],'planned_base_forecast_te'),(plan['used'],'planned_forecast_te_used'),
                          (actual['base'],'postfill_base_forecast_te'),(actual['used'],'postfill_forecast_te_used')]:
                near(row[col],v,col)
            flags={'used_risk_breach':actual['used']>.008+1e-6,'base_risk_breach':actual['base']>.008+1e-6,
                    'whole_share_breach':actual['share']>.05+1e-6,'whole_name_breach':actual['name']>.005+1e-6,
                    'whole_industry_breach':actual['industry']>.02+1e-6,'whole_beta_breach':abs(actual['beta_style'])>.05+1e-6}
            for col,v in flags.items():assert bool(row[col])==bool(v)
            stale=risk[day]['stale'][risk[day]['ids'].get_indexer(g.security_id)]
            assert np.array_equal(stale,g.risk_stale)
            near(g.loc[stale,'postfill_weight'].sum(),row.postfill_stale_risk_weight,'stale risk coverage')
            results.append(dict(**report,outer_breach=any(flags.values()),post_te=actual['used']))
    facts=pd.DataFrame(results)
    assert len(facts)==1028 and facts.groupby('strategy').size().eq(257).all() and len(summary['private_parts_sha256'])==30
    stats={a:dict(rows=int(g.rows.sum()),decisions=len(g),statuses=g.status.value_counts().to_dict(),
             retained=int(g.blocked.sum()),postfill_outer_union=int(g.outer_breach.sum()),max_postfill_forecast_te=float(g.post_te.max()))
          for a,g in facts.groupby('strategy')}
    put(OUT/'accounts.json',dict(passed=True,optimized_decisions=1028,optimized_security_rows=int(facts.rows.sum()),
        exact_archived_control_stock_rows=exact_rows,exact_original_control_ledger_cells=2*1212*20,
        max_stock_accounting_error_cny=float(facts.cny_max_error.max()),by_strategy=stats,
        study_manifest_sha256=digest(pub/'manifest.json'),study_summary_sha256=digest(pub/'summary.json'),private_partition_hashes=summary['private_parts_sha256'],
        source_models_receipt_sha256=digest(OUT/'models.json'),holdout_accessed=False))


def missing_label_audit():
    basket=DATA/'csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
    assert digest(basket)=='76f19ec7d0cc099e0ac05b50afa923913e328c0dfdaeaa30e24a5d8260de4f6a'
    keys=['trade_date','security_id']
    members=pd.read_parquet(basket,columns=keys).set_index(keys).index
    mf=read_json(ANALYSIS/FEATURE/'manifest.json')
    assert digest(ANALYSIS/FEATURE/'manifest.json')==FEATURE_HASH
    records=[]
    for year in range(2016,2025):
        name=f'year={year}/part.parquet';path=DATA/FEATURE/name
        assert digest(path)==mf['private_files_sha256'][name]
        f=pd.read_parquet(path,columns=keys+['x_eligible','open5d','label_reason','is_prediction_decision'])
        eligible=f.loc[f.x_eligible]
        for universe,block in [('all_source_X_eligible',eligible),('forecast_basket_X_eligible',
                eligible.loc[eligible.is_prediction_decision & pd.MultiIndex.from_frame(eligible[keys]).isin(members)])]:
            if block.empty:continue
            reasons=block.label_reason.value_counts()
            missing=int(block.open5d.isna().sum())
            assert int(reasons.get('complete',0))+missing==len(block)
            records.append(dict(year=year,universe=universe,eligible=len(block),observed=len(block)-missing,
                missing=missing,missing_fraction=missing/len(block),**{key:int(reasons.get(key,0)) for key in
                    ['entry_unavailable','exit_unavailable','segment_break','right_censored']}))
    frame=pd.DataFrame(records)
    assert frame.loc[frame.universe.eq('all_source_X_eligible'),'missing'].sum()==41804
    frame.to_csv(OUT/'missing_labels.csv',index=False,mode='x')


def finalize():
    assert read_json(OUT/'models.json')['passed'] and read_json(OUT/'accounts.json')['passed']
    day=pd.read_csv(ANALYSIS/STUDY/'daily.csv')
    decisions=pd.read_csv(ANALYSIS/STUDY/'decisions.csv')
    quality=day.groupby('strategy').agg(max_reported_daily_missing_held_weight=('missing_held_return_weight','max'),
        days_with_reported_missing_held_weight=('missing_held_return_weight',lambda x:int((x>0).sum())),
        max_reported_daily_outside_weight=('outside_weight','max')).join(decisions.groupby('strategy').agg(
        max_postfill_outside_weight=('outside_weight','max'),max_postfill_stale_risk_weight=('postfill_stale_risk_weight','max')))
    quality.to_csv(OUT/'coverage.csv',mode='x')
    upstream=read_json(ANALYSIS/MODEL/'manifest.json')
    assert digest(ANALYSIS/MODEL/'manifest.json')==read_json(OUT/'models.json')['source_model_manifest']
    assert upstream['code_sha256']==digest(Path(__file__).with_name('build_final_quote_models.py'))
    scripts=[Path(__file__),Path(__file__).with_name('audit_oldsignal_refinement.py'),
             Path(__file__).with_name('audit_weekly_subsets_independent.py'),Path(__file__).with_name('build_final_quote_models.py'),
             Path(__file__).with_name('study_supervised_enhancement.py')]
    put(OUT/'manifest.json',dict(passed=True,holdout_accessed=False,
        files_sha256={n:digest(OUT/n) for n in ['protocol.json','models.json','accounts.json','missing_labels.csv','coverage.csv']},
        code_sha256={p.name:digest(p) for p in scripts}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['models','accounts','missing','finalize','check'])
    mode=p.parse_args().mode
    if mode=='models':model_audit()
    elif mode=='accounts':accounts_audit()
    elif mode=='missing':missing_label_audit()
    elif mode=='finalize':finalize()
    else:
        m=read_json(OUT/'manifest.json')
        for name,h in m['files_sha256'].items():assert digest(OUT/name)==h
        for name,h in m['code_sha256'].items():assert digest(Path(__file__).with_name(name))==h
        print('PASS public independent supervised-model and account receipts')
