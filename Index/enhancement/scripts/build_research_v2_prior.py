"""Fixed analytic prior and matched strictly forward-OOF NNLS, development only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-research-v2-prior-signals-20261211-v1'
PUB=ROOT/'analysis'/NAME;PRIVATE=ROOT/'data'/NAME
BASE='csi1000-research-v2-signals-20261211-v1'
FEATURE='final-quote-supervised-features-20261210-v1'
BASKET=ROOT/'data/csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
BASE_PIN='08ef42e3c3d61f383c1c137c2652632a12109559d4d7d697bd17ca9a2e4e9db3'
REG_PIN='aa4ace494a868844e66aeec23c29b3ccf1ae18174446c1fe433ec769a1e3b1d0'
SIGNALS=['N9','N10','N11']


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())


def put(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def prior_value(frame):return (frame.x04.to_numpy(float)+frame.x01.to_numpy(float)-frame.x07.to_numpy(float))/3


def equal_date_weights(dates):
    dates=pd.Series(np.asarray(dates));count=dates.groupby(dates,sort=False).transform('size')
    return (len(dates)/(dates.nunique()*count)).to_numpy(float)


def fit_positive_slope(p,y,w):
    p,y,w=map(lambda x:np.asarray(x,float),(p,y,w))
    if not (p.shape==y.shape==w.shape) or not np.isfinite(np.r_[p,y,w]).all() or (w<=0).any():raise ValueError('Finite matched slope observations')
    denominator=float(w@(p*p));numerator=float(w@(p*y))
    coefficient=max(0.,numerator/denominator) if denominator>0 else 0.
    return dict(coefficients=[coefficient],denominator=denominator,numerator=numerator,column_norms=[np.sqrt(denominator)])


def fit_nonnegative(x,y,w):
    x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float)
    if x.ndim!=2 or x.shape[0]!=len(y) or y.shape!=w.shape or not np.isfinite(np.r_[x.ravel(),y,w]).all() or (w<=0).any():raise ValueError('Finite matched NNLS observations')
    weighted=x*np.sqrt(w)[:,None];b=y*np.sqrt(w);norms=np.sqrt(np.square(weighted).sum(axis=0))
    keep=norms>0;a=np.zeros_like(weighted);a[:,keep]=weighted[:,keep]/norms[keep]
    z=np.zeros(x.shape[1])
    if keep.any():z[keep],_=nnls(a[:,keep],b,maxiter=1000)
    coefficients=np.divide(z,norms,out=np.zeros_like(z),where=keep)
    gradient=a.T@(a@z-b);positive=z>0
    violation=max(float(np.max(np.maximum(-gradient,0),initial=0)),float(np.max(np.abs(gradient[positive]),initial=0)),float(np.max(np.maximum(-z,0),initial=0)))
    tolerance=1e-8*(1+float(np.linalg.norm(b)))
    if violation>tolerance or not np.isfinite(coefficients).all():raise ArithmeticError('Nonnegative KKT certificate failed')
    return dict(coefficients=coefficients.tolist(),column_norms=norms.tolist(),normalized_gradient=gradient.tolist(),
      normalized_kkt_violation=violation,kkt_tolerance=tolerance,zero_norm_columns=int((~keep).sum()))


def clock_mask(frame,year):
    if not frame.trade_date.between('2016-01-01','2024-12-31').all():raise ValueError('Development scope only')
    fit=f'{year}-01-01';known=frame.label_known.fillna('')
    return (frame.trade_date.ge(f'{year-4}-01-01')&frame.trade_date.lt(fit)&frame.feature_date.lt(frame.trade_date)&
      frame.is_train_anchor&frame.x_eligible&frame.price_context_eligible&np.isfinite(frame.target)&known.ne('')&known.lt(fit)&
      np.isfinite(frame[['x01','x04','x07']]).all(axis=1))


def validate_oof(frame):
    if frame.duplicated(['trade_date','security_id']).any():raise ValueError('Duplicate OOF keys')
    if not frame.trade_date.between('2018-01-01','2024-12-31').all():raise ValueError('OOF scope')
    if not frame.model_fit_date.eq(frame.trade_date.str[:4]+'-01-01').all():raise ValueError('Not annual forward OOF')
    if not frame.model_fit_date.lt(frame.trade_date).all():raise ValueError('OOF model is not strictly earlier than execution')
    if not frame.training_label_known_max.lt(frame.model_fit_date).all():raise ValueError('In-sample/leaked prediction source')


def gate(path,expected):
    if not expected or digest(path)!=expected:raise PermissionError('Root-locked prior addendum SHA required')
    p=read(path)
    if p['registry_sha256']!=REG_PIN or p['signal_package']!=NAME or p['signals']!=SIGNALS or p['post2024_access'] is not False:
        raise ValueError('Fixed prior mechanism scope mismatch')
    if p['extra_hgb_or_ridge_fits']!=0:raise ValueError('No new tree/linear source model training allowed')
    return p


def prepare(path,sha):
    add=gate(path,sha)
    if PUB.exists() or PRIVATE.exists():raise FileExistsError('Fresh prior package required')
    PUB.mkdir(parents=True);PRIVATE.mkdir(parents=True)
    sources=[Path(__file__),ROOT/'tests/test_research_v2_prior.py',Path(path)]
    put(PUB/'protocol.json',dict(addendum_sha256=sha,addendum=add,source_pins={str(p):digest(p) for p in sources},
      source_parent_manifest_sha256=BASE_PIN,formula='P=(x04+x01-x07)/3; native rank-X values, no window/sign/exponent selection',
      N9='Prior4year mature raw target, same causal price context; nonnegative single slope; no intercept',
      matched_N10_N11='One shared prior4year strictly forward OOF sample/raw target/date weights; N10 adds P to [HGB,Ridge]',
      numerical='Weighted training-only column L2 normalization and inverse scaling, zero-norm0; scipy.nnls maxiter1000 and KKT1e-8*(1+norm(weightedY)); no regularizer or multiplier',
      alpha_units='Estimated clipped/date-centered five-open simple-return target decimals, not certified actual net expected returns',
      fallback='Ex-ante unavailable X/context/prediction ->0. Unexpected nonfinite eligible input/model output hardfails.',economic_runs=0,reserved_access=False))


def build(path,sha):
    gate(path,sha);protocol=read(PUB/'protocol.json');assert protocol['addendum_sha256']==sha
    for p,h in protocol['source_pins'].items():assert digest(p)==h,p
    if list(PRIVATE.iterdir()):raise FileExistsError('Refuse to overwrite an attempt')
    parent=ROOT/'analysis'/BASE/'manifest.json';assert digest(parent)==BASE_PIN
    mf=read(parent);assert mf['passed'];fm=read(ROOT/'analysis'/FEATURE/'manifest.json')
    inputs={str(parent):BASE_PIN,str(BASKET):digest(BASKET)};parts=[]
    for year in range(2016,2025):
        f=ROOT/'data'/FEATURE/f'year={year}/part.parquet';c=ROOT/'data'/BASE/'contexts'/f'{year}.parquet'
        assert digest(f)==fm['private_files_sha256'][f'year={year}/part.parquet']
        assert digest(c)==mf['private_files_sha256'][f'contexts/{year}.parquet']
        inputs[str(f)]=digest(f);inputs[str(c)]=digest(c)
    op=ROOT/'data'/BASE/'rich_forward_oof.parquet';assert digest(op)==mf['private_files_sha256']['rich_forward_oof.parquet'];inputs[str(op)]=digest(op)
    put(PUB/'inputs.json',dict(source_pins=inputs,addendum_sha256=sha))
    for year in range(2016,2025):
        f=pd.read_parquet(ROOT/'data'/FEATURE/f'year={year}/part.parquet',columns=['trade_date','feature_date','security_id','is_train_anchor','x_eligible','target','label_known','x01','x04','x07'])
        c=pd.read_parquet(ROOT/'data'/BASE/'contexts'/f'{year}.parquet',columns=['trade_date','security_id','price_context_eligible'])
        parts.append(f.merge(c,on=['trade_date','security_id'],validate='one_to_one'))
    frame=pd.concat(parts,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True);frame['prior_P']=prior_value(frame)
    oof=pd.read_parquet(op);validate_oof(oof)
    benchmark=pd.read_parquet(BASKET,columns=['trade_date','security_id']);audits=[];scores=[]
    for year in range(2020,2025):
        fit=f'{year}-01-01';q=frame.loc[clock_mask(frame,year)].copy();w=equal_date_weights(q.trade_date)
        n9=fit_positive_slope(q.prior_P,q.target,w)
        shared=q.merge(oof[['trade_date','security_id','p_hgb','p_ridge']],on=['trade_date','security_id'],how='inner',validate='one_to_one')
        if not np.isfinite(shared[['p_hgb','p_ridge']]).all(axis=None):raise FloatingPointError('Unexpected nonfinite eligible forward source')
        if shared.empty:raise ValueError('No prior mature forward OOF; no in-sample substitute')
        shared=shared.sort_values(['trade_date','security_id']).reset_index(drop=True);v=equal_date_weights(shared.trade_date)
        x=shared[['p_hgb','p_ridge']].to_numpy(float);y=shared.target.to_numpy(float)
        n11=fit_nonnegative(x,y,v);n10=fit_nonnegative(np.column_stack([x,shared.prior_P]),y,v)
        keyhash=hashlib.sha256(pd.util.hash_pandas_object(shared[['trade_date','security_id']],index=False).to_numpy().tobytes()).hexdigest()
        targethash=hashlib.sha256(y.tobytes()).hexdigest();weighthash=hashlib.sha256(v.tobytes()).hexdigest()
        for candidate,result,sample in [('N9',n9,q),('N10',n10,shared),('N11',n11,shared)]:
            audits.append(dict(candidate=candidate,fit_date=fit,rows=len(sample),dates=sample.trade_date.nunique(),
              first_trade=sample.trade_date.min(),last_trade=sample.trade_date.max(),label_known_max=sample.label_known.max(),
              shared_sample_keys_sha256=keyhash if candidate!='N9' else '',shared_target_sha256=targethash if candidate!='N9' else '',shared_weights_sha256=weighthash if candidate!='N9' else '',**result))
            assert sample.label_known.lt(fit).all()
        current=benchmark.loc[benchmark.trade_date.str.startswith(str(year))].merge(frame,on=['trade_date','security_id'],how='left',validate='one_to_one')
        current=current.merge(oof[['trade_date','security_id','p_hgb','p_ridge']],on=['trade_date','security_id'],how='left',validate='one_to_one')
        available=current.x_eligible.fillna(False).to_numpy(bool)&current.price_context_eligible.fillna(False).to_numpy(bool)&np.isfinite(current.prior_P)
        if not np.isfinite(current.loc[available,['p_hgb','p_ridge']]).all(axis=None):raise FloatingPointError('Unexpected missing eligible current forward source')
        p=current[['trade_date','feature_date','security_id','prior_P','p_hgb','p_ridge']].copy()
        # The feature close is supplied by its complete date even for a missing member row.
        signal_by_day=frame.groupby('trade_date').feature_date.first();p.feature_date=p.feature_date.fillna(p.trade_date.map(signal_by_day))
        p['model_fit_date']=fit
        matrices={'N9':current.prior_P.to_numpy()[:,None], 'N10':current[['p_hgb','p_ridge','prior_P']].to_numpy(), 'N11':current[['p_hgb','p_ridge']].to_numpy()}
        for candidate,result in [('N9',n9),('N10',n10),('N11',n11)]:
            prediction=np.zeros(len(p));prediction[available]=matrices[candidate][available]@np.asarray(result['coefficients'])
            if not np.isfinite(prediction).all():raise FloatingPointError('Nonfinite eligible return forecast')
            p['alpha_'+candidate]=prediction;p['fallback_'+candidate]=~available
            p['training_label_known_max_'+candidate]=q.label_known.max() if candidate=='N9' else shared.label_known.max()
        p['training_label_known_max']=p[[f'training_label_known_max_{c}' for c in SIGNALS]].max(axis=1)
        assert p.training_label_known_max.lt(fit).all();scores.append(p)
        print('PRIOR_FIT',year,'N9_rows',len(q),'matched_N10_N11_rows',len(shared),flush=True)
    output=pd.concat(scores,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True)
    assert len(output)==257000 and not output.duplicated(['trade_date','security_id']).any()
    output.to_parquet(PRIVATE/'scores.parquet',index=False,compression='zstd')
    put(PRIVATE/'coefficients.json',audits)
    public=[{k:v for k,v in a.items() if k!='normalized_gradient'} for a in audits]
    pd.DataFrame(public).to_csv(PUB/'fit_clock.csv',index=False)
    put(PUB/'receipt.json',dict(passed=True,addendum_sha256=sha,parent_manifest_sha256=BASE_PIN,signals=SIGNALS,
      rows=257000,fit_groups=15,extra_hgb_or_ridge_fits=0,raw_target_units='clipped_centered_open5d_simple_return',
      matched_N10_N11_same_rows_targets_weights=True,economic_runs=0,reserved_access=False))
    put(PUB/'manifest.json',dict(passed=True,source_sha256=digest(Path(__file__)),addendum_sha256=sha,parent_manifest_sha256=BASE_PIN,
      scores_sha256=digest(PRIVATE/'scores.parquet'),private_files_sha256={p.name:digest(p) for p in PRIVATE.iterdir() if p.is_file()},
      files_sha256={p.name:digest(p) for p in PUB.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--build',action='store_true')
    p.add_argument('--addendum',type=Path,required=True);p.add_argument('--addendum-sha256',required=True);a=p.parse_args()
    if a.prepare:prepare(a.addendum,a.addendum_sha256)
    else:
        try:build(a.addendum,a.addendum_sha256)
        except BaseException:
            import traceback
            with (PUB/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
