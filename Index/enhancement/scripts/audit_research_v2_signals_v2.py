"""Independent development signal clock/context/target/OOF audit; no retraining."""
import argparse
import hashlib
import json
from pathlib import Path
import traceback

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-research-v2-signals-20261211-v1'
PUB=ROOT/'analysis'/NAME;DATA=ROOT/'data'/NAME
OUT=ROOT/'analysis/csi1000-research-v2-signals-audit-20261211-v2'
FEATURE=ROOT/'data/csi1000-research-v2-features-20261211-v1'
QUOTES=ROOT/'data/causal-adjusted-quotes-20261210-v1'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())


def put(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def near(a,b,where,tol=1e-11):
    if not np.allclose(a,b,atol=tol,rtol=1e-10,equal_nan=True):raise AssertionError(where)


def public_check():
    mf=read(PUB/'manifest.json');assert mf['passed']
    for f,h in mf['files_sha256'].items():assert digest(PUB/f)==h,f
    p=read(PUB/'protocol.json');assert mf['registry_sha256']==p['registry_sha256']
    assert p['registry']['scope_last']=='2024-12-31' and p['registry']['scope_first']=='2016-01-01'
    for path,h in p['source_pins'].items():
        rel=str(path).split('/Index/enhancement/',1)[-1]
        assert digest(ROOT/rel)==h,path
    clock=pd.read_csv(PUB/'fit_clock.csv')
    assert len(clock)==29 and clock.candidate.eq('N5').sum()==7
    assert clock.label_known_max.lt(clock.fit_date).all() and clock.training_last.lt(clock.fit_date).all()
    assert not clock.candidate.isin(['N1','N6']).any()
    for year in range(2020,2025):
        g=clock.loc[clock.fit_date.eq(f'{year}-01-01')].set_index('candidate')
        assert set(g.index)=={'N0','N2','N3','N4','N5'}
        assert g.loc['N0','rows']==g.loc['N2','rows']==g.loc['N3','rows']
        assert g.loc['N4','rows']==g.loc['N5','rows']
    return mf,p


def context_audit(f,c,year):
    chunks=[]
    for y in [year-1,year]:
        q=pd.read_parquet(QUOTES/f'year={y}/data.parquet',columns=['trade_date','available_date','security_id','reference_proxy_return','adjustment_segment'])
        q.trade_date=q.trade_date.astype(str);q.available_date=q.available_date.astype(str);chunks.append(q)
    q=pd.concat(chunks,ignore_index=True);cal=pd.Index(sorted(q.trade_date.unique()));after=dict(zip(cal[:-1],cal[1:]))
    timely=q.available_date.le(q.trade_date.map(after).fillna(''))
    valid=timely&np.isfinite(q.reference_proxy_return)
    # Sum/count over every historical source security, not the later feature ID set.
    sums=q.loc[valid].groupby('trade_date').reference_proxy_return.agg(['sum','count'])
    market=(sums['sum']/sums['count']).reindex(cal)
    ids=pd.Index(sorted(f.security_id.unique()));lost=int((~q.security_id.isin(ids)&valid).sum())
    sub=q.loc[q.security_id.isin(ids)]
    def grid(key):
        return sub.assign(v=sub[key].where((valid if key=='reference_proxy_return' else timely).loc[sub.index])).pivot(index='trade_date',columns='security_id',values='v').reindex(index=cal,columns=ids)
    r=grid('reference_proxy_return');seg=grid('adjustment_segment');same=seg.eq(seg.shift(60))
    vol=r.rolling(60,min_periods=60).std().where(same)
    mean=r.rolling(60,min_periods=60).mean();mmean=market.rolling(60,min_periods=60).mean()
    covariance=(r.mul(market,axis=0).rolling(60,min_periods=60).mean()-mean.mul(mmean,axis=0))*60/59
    variance=market.rolling(60,min_periods=60).var()
    beta=covariance.div(variance.where(variance>1e-12),axis=0).where(same)
    di=cal.get_indexer(f.feature_date);si=ids.get_indexer(f.security_id);assert (di>=0).all() and (si>=0).all()
    std=vol.to_numpy()[di,si];br=beta.to_numpy()[di,si]
    near(c.lag_volatility_60d,std,'independent sigma60',1e-12);near(c.beta_raw_60d,br,'independent full-market beta60',1e-9)
    expected=np.isfinite(br)&np.isfinite(std)&(std>0)
    np.testing.assert_array_equal(c.price_context_eligible,expected)
    assert c.price_context_date.eq(f.feature_date).all()
    eligible=f.x_eligible&c.price_context_eligible
    # Ranks are checked on the archived numeric beta itself, avoiding a false
    # failure when independently summed near-ULP beta ties change ordering.
    b=c.loc[eligible,'beta_raw_60d'];group=b.groupby(f.loc[eligible,'trade_date'])
    ranks=(2*(group.rank(method='average')-1)/(group.transform('count')-1)-1).fillna(0)
    np.testing.assert_array_equal(c.loc[eligible,'beta_rank'],ranks)
    assert c.loc[~eligible,'beta_rank'].isna().all()
    return dict(year=year,rows=len(f),market_source_rows_outside_feature_year_ids=lost,
      max_beta_formula_error=float(np.nanmax(np.abs(c.beta_raw_60d-br))),
      max_sigma_error=float(np.nanmax(np.abs(c.lag_volatility_60d-std))))


def mature(frame,year):
    cutoff=f'{year}-01-01';first=max(2016,year-4)
    mask=frame.trade_date.ge(f'{first}-01-01')&frame.trade_date.lt(cutoff)&frame.is_train_anchor&frame.x_eligible
    mask&=frame.label_known.fillna('').ne('')&frame.label_known.fillna('').lt(cutoff)&np.isfinite(frame.target)
    mask&=frame.price_context_eligible&np.isfinite(frame.beta_rank)&np.isfinite(frame.x07)&np.isfinite(frame.x14)
    return frame.loc[mask].copy()


def residual_target(q):
    out=pd.Series(np.nan,index=q.index);orth=0.
    for _,g in q.groupby('trade_date',sort=True):
        z=np.column_stack([np.ones(len(g)),g.beta_rank,g.x07,g.x14]);y=g.target.to_numpy()
        u,s,_=np.linalg.svd(z,full_matrices=False);rank=int((s>s.max()*max(z.shape)*np.finfo(float).eps).sum())
        basis=u[:,:rank];e=y-basis@(basis.T@y);out.loc[g.index]=e
        orth=max(orth,float(np.max(np.abs(z.T@e))/len(g)))
    assert orth<1e-12
    return out,orth


def run():
    mf,proto=public_check()
    diagnostic=ROOT/'analysis/csi1000-research-v2-context-audit-diagnostic-20261211-v1/receipt.json'
    gate=read(diagnostic)
    assert gate['passed'] and gate['affected_Xeligible_rows']==0 and not gate['producer_model_or_registry_changed']
    for rel,h in mf['private_files_sha256'].items():assert digest(DATA/rel)==h,rel
    inp=read(PUB/'inputs.json')
    for path,h in inp['source_pins'].items():assert digest(path)==h,path
    registry=proto['registry'];contexts=[];frames=[]
    for year in range(2016,2025):
        f=pd.read_parquet(FEATURE/f'year={year}/part.parquet');c=pd.read_parquet(DATA/'contexts'/f'{year}.parquet')
        pd.testing.assert_frame_equal(c[['trade_date','feature_date','security_id']],f[['trade_date','feature_date','security_id']],check_exact=True)
        assert f.trade_date.str.startswith(str(year)).all() and f.feature_date.lt(f.trade_date).all()
        contexts.append(context_audit(f,c,year))
        frames.append(f.merge(c.drop(columns='feature_date'),on=['trade_date','security_id'],validate='one_to_one'))
        print('CONTEXT_AUDIT',year,flush=True)
    frame=pd.concat(frames,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True)
    annual={year:pd.read_parquet(DATA/'annual_predictions'/f'{year}.parquet') for year in range(2018,2025)}
    checks=[]
    for year in range(2018,2025):
        sample=mature(frame,year);residual,orth=residual_target(sample)
        current=frame.loc[frame.trade_date.str.startswith(str(year))]
        names=['N4','N5'] if year<2020 else ['N0','N2','N3','N4','N5']
        for candidate in names:
            fitted=joblib.load(DATA/'models'/f'{candidate}-{year}.joblib');target=sample.target.copy() if candidate=='N0' else residual.copy()
            if candidate=='N3':target/=np.sqrt(5.)*sample.lag_volatility_60d
            cols=registry['feature_sets']['base' if candidate in ['N0','N2','N3'] else 'rich']
            good=np.isfinite(target)&np.isfinite(sample[cols]).all(axis=1);q=sample.loc[good];y=target.loc[good].to_numpy()
            assert len(q)==fitted.training_rows and fitted.fit_date==f'{year}-01-01'
            assert fitted.training_first==q.trade_date.min() and fitted.training_last==q.trade_date.max()
            assert fitted.last_label_known==q.label_known.max()<fitted.fit_date
            assert fitted.columns==cols
            wt=1/q.groupby('trade_date').trade_date.transform('size').to_numpy(float)
            wt*=len(q)/q.trade_date.nunique()
            x=q[cols].to_numpy(float);m=fitted.model;normal=0.
            if candidate=='N5':
                assert m.alpha==len(q)*.001 and m.fit_intercept and m.solver=='cholesky'
                e=x@m.coef_+m.intercept_-y
                normal=float(max(np.abs(x.T@(wt*e)/len(q)+.001*m.coef_).max(),abs(wt@e/len(q))))
                assert normal<1e-7
            else:
                for key,value in registry['hgb_parameters'].items():assert m.get_params()[key]==value
                near(float(np.ravel(m._baseline_prediction)[0]),np.average(y,weights=wt),'HGB target baseline',1e-10)
                assert len(m._predictors)==100
            ok=current.x_eligible.to_numpy(bool)&current.price_context_eligible.to_numpy(bool)&np.isfinite(current[cols]).all(axis=1).to_numpy()
            p=np.full(len(current),np.nan)
            if ok.any():p[ok]=m.predict(current.loc[ok,cols].to_numpy(float))
            if candidate=='N3':p*=np.sqrt(5.)*current.lag_volatility_60d.to_numpy()
            near(annual[year]['p_'+candidate],p,'saved model forward prediction',1e-12)
            np.testing.assert_array_equal(annual[year]['eligible_'+candidate],ok)
            checks.append(dict(candidate=candidate,year=year,rows=len(q),normal_equation_residual=normal,projection_orthogonality=orth))
        print('MODEL_AUDIT',year,flush=True)
    scores=pd.read_parquet(DATA/'scores.parquet').set_index(['trade_date','security_id'],verify_integrity=True)
    old=pd.read_parquet(ROOT/'data/csi1000-final-quote-models-20261210-v1/scores.parquet').set_index(['trade_date','security_id'])
    assert len(scores)==257000
    expected=np.where(old.x_eligible,old.raw_pred_hgb,0.)
    np.testing.assert_array_equal(scores.reindex(old.index).alpha_N1,expected)
    oof=pd.read_parquet(DATA/'rich_forward_oof.parquet')
    assert oof.training_label_known_max.lt(oof.model_fit_date).all() and oof.model_fit_date.eq(oof.trade_date.str[:4]+'-01-01').all()
    blends=pd.read_csv(PUB/'blend_clock.csv').set_index('fit_date');blend_checks=[]
    for year in range(2020,2025):
        sample=mature(frame,year);e,_=residual_target(sample)
        sample=sample.assign(e=e)
        past=oof.loc[oof.trade_date.ge(f'{max(2018,year-4)}-01-01')&oof.trade_date.lt(f'{year}-01-01')]
        q=past.merge(sample[['trade_date','security_id','e','label_known']],on=['trade_date','security_id'],validate='one_to_one')
        q=q.loc[np.isfinite(q[['p_hgb','p_ridge','e']]).all(axis=1)]
        v=1/q.groupby('trade_date').trade_date.transform('size').to_numpy(float);d=(q.p_hgb-q.p_ridge).to_numpy();b=(q.e-q.p_ridge).to_numpy()
        den=float(v@(d*d));w=float(np.clip((v@(d*b))/den,0,1)) if den>0 else .5
        declared=blends.loc[f'{year}-01-01'];near(w,declared.hgb_weight,'strict OOF simplex',1e-10)
        assert len(q)==declared.rows and q.label_known.max()==declared.label_known_max<f'{year}-01-01'
        p=annual[year].copy();p['p_N6']=w*p.p_N4+(1-w)*p.p_N5
        for candidate in ['N0','N2','N3','N4','N5','N6']:
            source=p.set_index(['trade_date','security_id']).reindex(scores.loc[str(year)+'-01-01':str(year)+'-12-31'].index)
            expected=np.nan_to_num(source['p_'+candidate].to_numpy(),nan=0.)
            actual=scores.loc[source.index,'alpha_'+candidate]
            near(actual,expected,'native return alpha/zero fallback',1e-12)
            assert np.isfinite(actual).all()
            fallback=~np.isfinite(source['p_'+candidate].to_numpy())
            np.testing.assert_array_equal(scores.loc[source.index,'fallback_'+candidate],fallback)
        blend_checks.append(dict(year=year,rows=len(q),weight_error=abs(w-declared.hgb_weight)))
    pd.DataFrame(contexts).to_csv(OUT/'contexts.csv',index=False,mode='x')
    pd.DataFrame(checks).to_csv(OUT/'models.csv',index=False,mode='x')
    pd.DataFrame(blend_checks).to_csv(OUT/'blends.csv',index=False,mode='x')
    put(OUT/'receipt.json',dict(passed=True,source_sha256=digest(Path(__file__)),study_manifest_sha256=digest(PUB/'manifest.json'),
      audit_correction='Segment identity uses declared availability, without requiring that anchor-day return be finite; return/market use timely finite observations. No producer/model/registry/tolerance change.',
      previous_audit_source_sha256=gate['audit_v1_source_sha256'],previous_audit_failure_sha256=gate['old_audit_failure_sha256'],context_diagnostic_sha256=digest(diagnostic),
      registry_sha256=mf['registry_sha256'],annual_models=len(checks),hgb_models=22,ridge_models=7,n1_rows_exact=257000,
      contexts=sum(x['rows'] for x in contexts),economic_backtests=0,IC_or_return_selection=False,
      method='Independent full-source market sum/count, covariance moment identity, SVD date projections, Ridge normal equations, saved-model forward prediction, prior-year OOF simplex; no HGB retraining',
      limitation='HGB fixed parameters/baseline and forward predictions audited; its greedy tree fitting algorithm is not independently rerun. Development is previously exposed research, not a new untouched holdout.'))
    put(OUT/'manifest.json',dict(passed=True,source_sha256=digest(Path(__file__)),study_manifest_sha256=digest(PUB/'manifest.json'),files_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');p.add_argument('--public-only',action='store_true');a=p.parse_args()
    if a.check:
        m=read(OUT/'manifest.json');assert m['passed'] and m['source_sha256']==digest(Path(__file__))
        for f,h in m['files_sha256'].items():assert digest(OUT/f)==h
        assert m['study_manifest_sha256']==digest(PUB/'manifest.json');print('PASS signal audit receipts')
    elif a.public_only:public_check();print('PASS public signal manifests and clocks')
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        try:
            with threadpool_limits(limits=2):run()
        except BaseException:
            with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
