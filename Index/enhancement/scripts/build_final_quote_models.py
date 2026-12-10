"""Prespecified annual price-only supervised models, development 2016–2024 only.

--prepare writes the protocol before fitting. --check uses public aggregates only.
No strategy simulation or reserved-year input is loaded by this program.
"""
import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
NAME='csi1000-final-quote-models-20261210-v1'
PUBLIC=ROOT/'analysis'/NAME
PRIVATE=ROOT/'data'/NAME
FEATURE_PUBLIC=ROOT/'analysis/final-quote-supervised-features-20261210-v1'
FEATURE_PRIVATE=ROOT/'data/final-quote-supervised-features-20261210-v1'
FEATURE_PIN='f64bc92b77cc84ed68283850e4523be0fb86cbede4857aeadbba3ca34816ced1'
BASKET_PUBLIC=ROOT/'analysis/csi1000-adjusted-baseline-20261210-v7'
BASKET=ROOT/'data/csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
OLD_PUBLIC=ROOT/'analysis/csi1000-causal-alpha-20261210-v1'
OLD=ROOT/'data/csi1000-causal-alpha-20261210-v1/scores.parquet'
COLS=[f'x{i:02d}' for i in range(1,19)]
ARMS=['ridge_rank','hgb_rank','ridge_old_blend','hgb_old_blend']
HGB=dict(loss='squared_error',learning_rate=.05,max_iter=100,max_leaf_nodes=15,
         min_samples_leaf=200,l2_regularization=10,max_bins=63,early_stopping=False,random_state=42)
PROTOCOL=dict(protocol='csi1000_final_quote_models_v1',scope='Retrospective conditional CSI1000 development research, not a live point-in-time trading claim',
    feature_release='final-quote-supervised-features-20261210-v1',feature_manifest_sha256=FEATURE_PIN,
    feature_columns=COLS,feature_transform='Use frozen full-A-share centered ranks as supplied. No new fit-dependent imputation or reranking of input features.',
    fit_years=list(range(2020,2025)),fit_clock='Fit on January 1; preceding four complete trade-date years, e.g. 2020 uses 2016–2019. Require training anchor AND x_eligible AND finite target AND nonmissing label_known < fit_date. feature_date < trade_date < fit_date. Unknown Y is excluded, never zero-filled.',
    sample_weights='For n training rows across T dates, w_i=n/(T*n_date); weights have mean 1 and each date total n/T. Same weights for both models.',
    ridge=dict(fit_intercept=True,objective='weighted MSE + .001*sum(coef^2), intercept unpenalized',alpha='n_training_rows*.001',solver='cholesky'),
    hgb=HGB,random_split=False,hyperparameter_search=False,threads=2,
    inference='All 257 frozen 2020–2024 benchmark decisions, exactly 1000 current members each. No label fields are read for inference and no signal warmup.',
    prediction_rank='Rank finite model predictions among eligible current members, average ties: 2*(rank-1)/(n-1)-1. Center eligible ranks; singleton/constant ranks neutral 0.',
    fallback='Ineligible/missing feature rows use legacy_blend. If eligible coverage < .80 all 1000 use legacy_blend. Fallback does not depend on future labels. Unexpected nonfinite eligible model prediction fails instead of silently falling back.',
    scale='Center full-1000 candidate score and scale to that date legacy_blend population SD (ddof=0). If candidate is constant while legacy SD positive, use centered legacy; record degeneracy. If legacy SD zero all scores zero.',
    blend='After model rank/fallback and first scale, take .5*model_score + .5*legacy_blend; recenter and rescale to same legacy population SD.',
    already_scaled_alpha_columns=ARMS,unscaled_score_columns=['score_'+a for a in ARMS],alpha_multiplier=.0025,
    alpha_aliases=['alpha_'+a for a in ARMS],alpha_units='Already scaled heuristic alpha inputs: .0025 times normalized scores; not calibrated model expected 5-day return.',
    raw_prediction_units='Model conditional prediction of clipped, cross-sectionally centered five-open simple return target; retained separately from normalized heuristic alpha.',
    feature_importance='Ridge signed coefficients and intercept; HGB training-only sum of positive split gains and split counts from fitted trees. No future permutation importance.',
    diagnostics='After all fits and scores are frozen, evaluate all prespecified signals against available raw open5d labels on current benchmark members; report every development year and pooled window. Missing Y is excluded. Diagnostic results never choose hyperparameters or candidates.',
    availability_limitation='Features use prior close with source available_date <= next exchange session, but no evidence of receipt by 09:15 exists. Later disclosed benchmark baskets and reconstructed valuation proxies make this retrospective conditional research.',
    holdout_accessed=False,reserved_partitions_opened=0,financial_features_used=False,models_per_year=2,signal_warmup_decisions=0)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')


def training_mask(frame,fit_date):
    known=frame.label_known.fillna('')
    year=int(fit_date[:4])
    return (frame.trade_date.ge(f'{year-4}-01-01') & frame.trade_date.lt(fit_date) &
            frame.feature_date.lt(frame.trade_date) & frame.is_train_anchor & frame.x_eligible &
            np.isfinite(frame.target) & known.ne('') & known.lt(fit_date))


def date_weights(dates):
    s=pd.Series(np.asarray(dates),copy=False);counts=s.groupby(s,sort=False).transform('size')
    return (len(s)/(s.nunique()*counts)).to_numpy(dtype=float)


def centered_rank(values):
    s=pd.Series(np.asarray(values,dtype=float))
    if len(s)<2 or s.nunique()<=1:return np.zeros(len(s))
    ranks=(2*(s.rank(method='average')-1)/(len(s)-1)-1).to_numpy()
    return ranks-ranks.mean()


def center_scale(values,old):
    old=np.asarray(old,dtype=float);z=np.asarray(values,dtype=float)
    if not np.isfinite(z).all() or not np.isfinite(old).all():raise ValueError('Nonfinite score')
    oldsd=old.std(ddof=0);center=z-z.mean();sd=center.std(ddof=0)
    if oldsd==0:return np.zeros(len(z)),False
    if sd==0:return old-old.mean(),True
    return center*(oldsd/sd),False


def transform_predictions(prediction,eligible,old):
    prediction=np.asarray(prediction,dtype=float);eligible=np.asarray(eligible,dtype=bool);old=np.asarray(old,dtype=float)
    if not np.isfinite(prediction[eligible]).all():raise ValueError('Nonfinite eligible model output')
    coverage=float(eligible.mean());all_fallback=coverage<.8
    raw=old.copy()
    if not all_fallback:raw[eligible]=centered_rank(prediction[eligible])
    score,degenerate=center_scale(raw,old)
    blend,blend_degenerate=center_scale(.5*score+.5*old,old)
    return score,blend,dict(coverage=coverage,date_fallback=all_fallback,rank_degenerate=degenerate,blend_degenerate=blend_degenerate)


def rank_ic(x,y):
    good=np.isfinite(x)&np.isfinite(y)
    if good.sum()<2:return np.nan,int(good.sum())
    a=pd.Series(np.asarray(x)[good]).rank().to_numpy();b=pd.Series(np.asarray(y)[good]).rank().to_numpy()
    if np.std(a)==0 or np.std(b)==0:return np.nan,int(good.sum())
    return float(np.corrcoef(a,b)[0,1]),int(good.sum())


def aggregate_ic(diagnostics):
    blocks=[]
    for period,q in [(str(y),diagnostics.loc[diagnostics.trade_date.str.startswith(str(y))]) for y in range(2020,2025)]+[('2020-2024',diagnostics)]:
        for signal,g in q.groupby('signal',sort=True):
            v=g.rank_ic.dropna();blocks.append(dict(period=period,signal=signal,decisions=len(g),informative_decisions=len(v),mean_rank_ic=float(v.mean()) if len(v) else None,rank_ic_std=float(v.std(ddof=1)) if len(v)>1 else None,positive_ic_share=float(v.gt(0).mean()) if len(v) else None,mean_pairs=float(g.pairs.mean()),label_pairs=int(g.pairs.sum())))
    return pd.DataFrame(blocks)


def prepare():
    if PUBLIC.exists() or PRIVATE.exists():raise FileExistsError('Use a fresh package; existing artifacts cannot be overwritten')
    PUBLIC.mkdir(parents=True);PRIVATE.mkdir(parents=True)
    write(PUBLIC/'protocol.json',PROTOCOL)
    print('Protocol frozen',digest(PUBLIC/'protocol.json'),flush=True)


def input_pins():
    assert digest(FEATURE_PUBLIC/'manifest.json')==FEATURE_PIN
    fm=json.loads((FEATURE_PUBLIC/'manifest.json').read_text())
    assert fm['passed'] and not fm['holdout_accessed'] and fm['feature_columns']==COLS
    assert set(fm['private_files_sha256'])=={f'year={y}/part.parquet' for y in range(2016,2025)}
    for name,sha in fm['files_sha256'].items():assert digest(FEATURE_PUBLIC/name)==sha
    for name,sha in fm['private_files_sha256'].items():assert digest(FEATURE_PRIVATE/name)==sha
    om=json.loads((OLD_PUBLIC/'manifest.json').read_text());bm=json.loads((BASKET_PUBLIC/'manifest.json').read_text())
    assert digest(OLD)==om['scores_sha256']
    assert digest(BASKET)==bm['private_interfaces']['weekly_benchmark']['sha256']==om['basket_source_sha256']
    assert bm['last_close']<='2024-12-31' and not bm['holdout_accessed']
    pins=dict(feature_manifest=FEATURE_PIN,feature_partitions=fm['private_files_sha256'],old_manifest=digest(OLD_PUBLIC/'manifest.json'),old_scores=digest(OLD),basket_manifest=digest(BASKET_PUBLIC/'manifest.json'),basket=digest(BASKET))
    return fm,pins


def build():
    assert json.loads((PUBLIC/'protocol.json').read_text())==PROTOCOL
    assert not list(PRIVATE.iterdir()) and sorted(p.name for p in PUBLIC.iterdir())==['protocol.json']
    start=time.time();fm,pins=input_pins()
    for source,name in [(FEATURE_PUBLIC,'feature'),(OLD_PUBLIC,'old_alpha'),(BASKET_PUBLIC,'basket')]:shutil.copyfile(source/'manifest.json',PUBLIC/f'upstream_{name}_manifest.json')
    basket=pd.read_parquet(BASKET,columns=['trade_date','security_id'])
    old=pd.read_parquet(OLD,columns=['trade_date','security_id','legacy_blend'])
    requested=basket.merge(old,on=['trade_date','security_id'],how='left',validate='one_to_one')
    assert len(requested)==257000 and requested.groupby('trade_date').size().eq(1000).all()
    assert requested.trade_date.between('2020-01-01','2024-12-31').all() and np.isfinite(requested.legacy_blend).all()
    (PRIVATE/'models').mkdir();(PRIVATE/'scores_by_year').mkdir()
    fit_audit=[];purge_audit=[];date_audit=[];importance=[];coverage=[];parts=[]
    traincols=['trade_date','feature_date','security_id','is_train_anchor','x_eligible','label_known','label_exit','target',*COLS]
    for year in range(2020,2025):
        cutoff=f'{year}-01-01';frames=[]
        for y in range(year-4,year):frames.append(pd.read_parquet(FEATURE_PRIVATE/f'year={y}/part.parquet',columns=traincols))
        q=pd.concat(frames,ignore_index=True);del frames
        assert q.feature_date.lt(q.trade_date).all()
        mask=training_mask(q,cutoff)
        anchor=q.is_train_anchor;eligible=anchor&q.x_eligible;finite=eligible&np.isfinite(q.target);known=q.label_known.fillna('')
        purge_audit.append(dict(fit_date=cutoff,train_start=f'{year-4}-01-01',train_end=f'{year-1}-12-31',source_rows=len(q),non_anchor=int((~anchor).sum()),anchor_ineligible=int((anchor&~q.x_eligible).sum()),eligible_missing_target=int((eligible&~np.isfinite(q.target)).sum()),finite_target_unknown_label=int((finite&known.eq('')).sum()),finite_target_unmatured_label=int((finite&known.ne('')&known.ge(cutoff)).sum()),retained_rows=int(mask.sum())))
        sample=q.loc[mask].reset_index(drop=True);del q;gc.collect()
        assert len(sample)>0 and np.isfinite(sample[COLS]).all(axis=None) and sample[COLS].abs().max().max()<=1
        assert sample.label_known.lt(cutoff).all() and sample.label_exit.lt(sample.label_known).all()
        x=sample[COLS].to_numpy(dtype=float);y=sample.target.to_numpy(dtype=float);weights=date_weights(sample.trade_date)
        assert np.isclose(weights.mean(),1) and len(x)==len(y)==len(weights)
        train_date=sample[['trade_date','feature_date','label_known']].copy();train_date['sample_weight']=weights
        for day,g in train_date.groupby('trade_date',sort=True):date_audit.append(dict(fit_date=cutoff,trade_date=day,feature_date_max=g.feature_date.max(),label_known_max=g.label_known.max(),rows=len(g),weight_sum=float(g.sample_weight.sum())))
        modelset={'ridge':Ridge(alpha=len(sample)*.001,fit_intercept=True,solver='cholesky'),'hgb':HistGradientBoostingRegressor(**HGB)}
        for name,model in modelset.items():
            tick=time.time()
            with threadpool_limits(limits=2):model.fit(x,y,sample_weight=weights)
            modelpath=PRIVATE/'models'/f'{name}-{year}.joblib';joblib.dump(model,modelpath,compress=3)
            fit_audit.append(dict(model=name,fit_year=year,fit_date=cutoff,training_first_trade_date=sample.trade_date.min(),training_last_trade_date=sample.trade_date.max(),feature_date_max=sample.feature_date.max(),label_known_max=sample.label_known.max(),label_exit_max=sample.label_exit.max(),rows=len(sample),dates=int(sample.trade_date.nunique()),securities=int(sample.security_id.nunique()),weight_mean=float(weights.mean()),weight_sum=float(weights.sum()),ridge_alpha=float(len(sample)*.001) if name=='ridge' else np.nan,fit_seconds=time.time()-tick,model_sha256=digest(modelpath),intercept=float(model.intercept_) if name=='ridge' else np.nan))
            if name=='ridge':
                for col,coef in zip(COLS,model.coef_):importance.append(dict(fit_year=year,model=name,feature=col,coefficient=float(coef),split_gain=np.nan,normalized_split_gain=np.nan,split_count=np.nan))
            else:
                gain=np.zeros(18);count=np.zeros(18,dtype=int)
                for iteration in model._predictors:
                    for tree in iteration:
                        nodes=tree.nodes;valid=~nodes['is_leaf'].astype(bool)
                        for f,g in zip(nodes['feature_idx'][valid],nodes['gain'][valid]):gain[f]+=max(0.,float(g));count[f]+=1
                for i,col in enumerate(COLS):importance.append(dict(fit_year=year,model=name,feature=col,coefficient=np.nan,split_gain=float(gain[i]),normalized_split_gain=float(gain[i]/gain.sum()) if gain.sum()>0 else 0.,split_count=int(count[i])))
            print(f'FIT {year} {name} rows={len(sample):,} dates={sample.trade_date.nunique()} last_known={sample.label_known.max()} seconds={time.time()-tick:.1f}',flush=True)
        del x,y,weights,sample,train_date;gc.collect()
        infercols=['trade_date','feature_date','security_id','is_prediction_decision','x_eligible','x_reason','feature_valid_mask',*COLS]
        f=pd.read_parquet(FEATURE_PRIVATE/f'year={year}/part.parquet',columns=infercols,filters=[('is_prediction_decision','=',True)])
        f=f.rename(columns={'feature_date':'signal_date'})
        wanted=requested.loc[requested.trade_date.str.startswith(str(year))].sort_values(['trade_date','security_id'])
        f['feature_row_present']=True
        p=wanted.merge(f,on=['trade_date','security_id'],how='left',validate='one_to_one')
        p['feature_row_present']=p.feature_row_present.fillna(False).astype(bool);p['x_eligible']=p.x_eligible.fillna(False).astype(bool)
        p['x_reason']=p.x_reason.fillna('missing_feature_row');p['model_fit_date']=cutoff
        assert p.loc[p.x_eligible,'signal_date'].lt(p.loc[p.x_eligible,'trade_date']).all()
        assert np.isfinite(p.loc[p.x_eligible,COLS]).all(axis=None)
        # signal_date is known per decision even for a member without a feature row.
        signal_by_day=f.groupby('trade_date').signal_date.agg(lambda z:z.unique()[0] if z.nunique()==1 else None)
        p['signal_date']=p.signal_date.fillna(p.trade_date.map(signal_by_day));assert p.signal_date.notna().all()
        p['fallback_reason']=np.where(p.x_eligible,'none',p.x_reason)
        p['date_coverage']=p.groupby('trade_date').x_eligible.transform('mean');p['date_fallback']=p.date_coverage.lt(.8)
        p.loc[p.date_fallback,'fallback_reason']='date_coverage_below_80pct'
        for name,model in modelset.items():
            raw=np.full(len(p),np.nan);good=p.x_eligible.to_numpy()
            with threadpool_limits(limits=2):raw[good]=model.predict(p.loc[good,COLS].to_numpy(dtype=float))
            p[f'raw_pred_{name}']=raw
            for day,indices in p.groupby('trade_date',sort=True).groups.items():
                g=p.loc[indices];score,blend,meta=transform_predictions(g[f'raw_pred_{name}'],g.x_eligible,g.legacy_blend)
                for arm,values in [(name+'_rank',score),(name+'_old_blend',blend)]:
                    p.loc[indices,'score_'+arm]=values;p.loc[indices,arm]=.0025*values;p.loc[indices,'alpha_'+arm]=.0025*values
                coverage.append(dict(trade_date=day,signal_date=g.signal_date.iat[0],model=name,model_fit_date=cutoff,members=len(g),eligible=int(g.x_eligible.sum()),feature_rows=int(g.feature_row_present.sum()),coverage=meta['coverage'],date_fallback=meta['date_fallback'],rank_degenerate=meta['rank_degenerate'],blend_degenerate=meta['blend_degenerate'],legacy_sd=float(g.legacy_blend.std(ddof=0)),rank_sd=float(score.std(ddof=0)),blend_sd=float(blend.std(ddof=0)),rank_mean=float(score.mean()),blend_mean=float(blend.mean()),raw_pred_mean=float(g[f'raw_pred_{name}'].mean()),raw_pred_sd=float(g[f'raw_pred_{name}'].std(ddof=0))))
        # Features remain private upstream; output holds predictions and auditable scaling metadata only.
        p=p.drop(columns=COLS+['is_prediction_decision'])
        path=PRIVATE/'scores_by_year'/f'{year}.parquet';p.to_parquet(path,index=False,compression='zstd');parts.append(p)
        print(f'PREDICT {year} rows={len(p)} date_fallbacks={p.loc[p.date_fallback,"trade_date"].nunique()}',flush=True)
        del f,p,modelset;gc.collect()
    scores=pd.concat(parts,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True);del parts
    assert len(scores)==257000 and not scores.duplicated(['trade_date','security_id']).any()
    assert np.isfinite(scores[ARMS]).all(axis=None)
    scorepath=PRIVATE/'scores.parquet';scores.to_parquet(scorepath,index=False,compression='zstd');frozen_score=digest(scorepath)
    # Forward labels are opened only after every fit and the full alpha payload is frozen.
    diagnostic=[]
    for year in range(2020,2025):
        labels=pd.read_parquet(FEATURE_PRIVATE/f'year={year}/part.parquet',columns=['trade_date','security_id','open5d','label_exit','label_known'],filters=[('is_prediction_decision','=',True)])
        p=scores.loc[scores.trade_date.str.startswith(str(year))].merge(labels,on=['trade_date','security_id'],how='left',validate='one_to_one')
        for day,g in p.groupby('trade_date',sort=True):
            valid=np.isfinite(g.open5d.to_numpy());ends=g.loc[valid,'label_exit'];known=g.loc[valid,'label_known']
            for signal in ['legacy_blend']+ARMS+['raw_pred_ridge','raw_pred_hgb']:
                ic,pairs=rank_ic(g[signal].to_numpy(),g.open5d.to_numpy())
                diagnostic.append(dict(trade_date=day,year=year,signal=signal,universe=1000,pairs=pairs,label_end_max=ends.max() if len(ends) else '',label_known_max=known.max() if len(known) else '',rank_ic=ic))
    assert digest(scorepath)==frozen_score
    pd.DataFrame(fit_audit).to_csv(PUBLIC/'annual_fit_audit.csv',index=False)
    pd.DataFrame(purge_audit).to_csv(PUBLIC/'purge_audit.csv',index=False)
    pd.DataFrame(date_audit).to_csv(PUBLIC/'training_date_weights.csv',index=False)
    pd.DataFrame(importance).to_csv(PUBLIC/'feature_importance.csv',index=False)
    cover=pd.DataFrame(coverage);cover.to_csv(PUBLIC/'prediction_coverage.csv',index=False)
    diag=pd.DataFrame(diagnostic);diag.to_csv(PUBLIC/'decision_ic.csv',index=False);ic=aggregate_ic(diag);ic.to_csv(PUBLIC/'annual_ic.csv',index=False)
    write(PUBLIC/'summary.json',dict(holdout_accessed=False,models=10,decisions=257,rows=len(scores),first_decision=scores.trade_date.min(),last_decision=scores.trade_date.max(),minimum_coverage=float(cover.coverage.min()),mean_coverage=float(cover.coverage.mean()),date_fallbacks=int(cover.loc[cover.date_fallback,'trade_date'].nunique()),signal_warmup_decisions=0,alpha_multiplier=.0025,already_scaled_alpha_columns=ARMS,diagnostics_selected_models=False,strategy_replayed=False,total_seconds=time.time()-start))
    privatepins={str(p.relative_to(PRIVATE)):digest(p) for p in sorted(PRIVATE.rglob('*')) if p.is_file()}
    write(PUBLIC/'manifest.json',dict(protocol=PROTOCOL['protocol'],holdout_accessed=False,formal_trading_admission=False,feature_manifest_sha256=FEATURE_PIN,source_pins=pins,basket_source_sha256=pins['basket'],code_sha256=digest(Path(__file__)),test_source_sha256=digest(ROOT/'tests/test_final_quote_models.py'),python=platform.python_version(),packages={k:v for k,v in [('numpy',np.__version__),('pandas',pd.__version__),('sklearn',sklearn.__version__),('joblib',joblib.__version__)]},already_scaled_alpha_columns=ARMS,alpha_multiplier=.0025,scores_sha256=frozen_score,private_files_sha256=privatepins,files_sha256={p.name:digest(p) for p in sorted(PUBLIC.iterdir()) if p.is_file()}))
    check(PUBLIC)
    print('READY manifest_sha256='+digest(PUBLIC/'manifest.json')+' scores_sha256='+frozen_score,flush=True)


def check(public):
    m=json.loads((public/'manifest.json').read_text());p=json.loads((public/'protocol.json').read_text())
    assert p==PROTOCOL and m['code_sha256']==digest(Path(__file__))
    for n,h in m['files_sha256'].items():assert digest(public/n)==h,n
    assert not m['holdout_accessed'] and m['feature_manifest_sha256']==FEATURE_PIN
    fit=pd.read_csv(public/'annual_fit_audit.csv');purge=pd.read_csv(public/'purge_audit.csv');train=pd.read_csv(public/'training_date_weights.csv');cover=pd.read_csv(public/'prediction_coverage.csv');diag=pd.read_csv(public/'decision_ic.csv');ic=pd.read_csv(public/'annual_ic.csv');summary=json.loads((public/'summary.json').read_text())
    assert len(fit)==10 and set(fit.model)=={'ridge','hgb'} and set(fit.fit_year)==set(range(2020,2025))
    for row in fit.itertuples():
        assert row.training_first_trade_date>=f'{row.fit_year-4}-01-01' and row.training_last_trade_date<row.fit_date
        assert row.feature_date_max<row.fit_date and row.label_known_max<row.fit_date and row.label_exit_max<row.label_known_max
        assert np.isclose(row.rows,row.weight_sum,rtol=1e-14) and abs(row.weight_mean-1)<1e-12
        if row.model=='ridge':assert np.isclose(row.ridge_alpha,.001*row.rows,rtol=1e-14)
        g=train.loc[train.fit_date.eq(row.fit_date)];assert len(g)==row.dates and g.rows.sum()==row.rows
        assert g.feature_date_max.lt(g.trade_date).all() and g.label_known_max.lt(row.fit_date).all()
        np.testing.assert_allclose(g.weight_sum,row.rows/row.dates,rtol=1e-12,atol=1e-10)
    for row in purge.itertuples():assert row.source_rows==row.non_anchor+row.anchor_ineligible+row.eligible_missing_target+row.finite_target_unknown_label+row.finite_target_unmatured_label+row.retained_rows
    assert len(cover)==514 and cover.groupby(['trade_date','model']).size().eq(1).all() and cover.members.eq(1000).all()
    assert cover.date_fallback.eq(cover.coverage.lt(.8)).all() and cover.signal_date.lt(cover.trade_date).all()
    np.testing.assert_allclose(cover.coverage,cover.eligible/1000,rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(cover.rank_sd,cover.legacy_sd,rtol=1e-12,atol=1e-15);np.testing.assert_allclose(cover.blend_sd,cover.legacy_sd,rtol=1e-12,atol=1e-15)
    assert cover.rank_mean.abs().max()<1e-12 and cover.blend_mean.abs().max()<1e-12
    recomputed=aggregate_ic(diag)
    pd.testing.assert_frame_equal(ic,recomputed,check_exact=False,rtol=1e-12,atol=1e-14)
    assert summary['rows']==257000 and summary['decisions']==257 and summary['date_fallbacks']==cover.loc[cover.date_fallback,'trade_date'].nunique()
    assert summary['minimum_coverage']==cover.coverage.min() and np.isclose(summary['mean_coverage'],cover.coverage.mean())
    assert m['scores_sha256']==m['private_files_sha256']['scores.parquet']
    print(json.dumps(dict(passed=True,mode='public aggregate timing/weights/coverage/IC summary verification',private_inputs_opened=0,models_refitted=False,raw_ranks_or_predictions_reproduced=False,strategy_replayed=False,holdout_accessed=False),indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--check',action='store_true');parser.add_argument('--output',type=Path,default=PUBLIC);args=parser.parse_args()
    if args.prepare:prepare()
    elif args.run:build()
    else:check(args.output)
