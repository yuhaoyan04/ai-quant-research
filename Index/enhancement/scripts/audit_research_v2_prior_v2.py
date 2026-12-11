"""Independent input/clock/KKT/alpha audit; no strategy outcomes or model refit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-research-v2-prior-signals-20261211-v1'
SOURCE=ROOT/'analysis'/NAME;DATA=ROOT/'data'/NAME
OUT=ROOT/'analysis/csi1000-research-v2-prior-audit-20261211-v2'
BASE=ROOT/'data/csi1000-research-v2-signals-20261211-v1'
FEATURE=ROOT/'data/final-quote-supervised-features-20261210-v1'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def put(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def run():
    if OUT.exists():raise FileExistsError('Audit destination must be new')
    OUT.mkdir(parents=True)
    predecessor=ROOT/'scripts/audit_research_v2_prior.py'
    assert digest(predecessor)=='af468375ebaca1ef04c6066fb8321b1c3ae54bbf8fa127a988603f96e2135183'
    old_failure=ROOT/'analysis/csi1000-research-v2-prior-audit-20261211-v1/failure.log'
    assert digest(old_failure)=='d79aae24d73fe7aded6c98d29a274fa3d66506e7eea2c2cae079fa018635e9d6'
    mf=read(SOURCE/'manifest.json');assert mf['passed']
    assert digest(ROOT/'scripts/build_research_v2_prior.py')==mf['source_sha256']
    for p,h in mf['files_sha256'].items():assert digest(SOURCE/p)==h,p
    for p,h in mf['private_files_sha256'].items():assert digest(DATA/p)==h,p
    protocol=read(SOURCE/'protocol.json')
    for p,h in protocol['source_pins'].items():assert digest(p)==h,p
    inputs=read(SOURCE/'inputs.json')
    for p,h in inputs['source_pins'].items():assert digest(p)==h,p
    scores=pd.read_parquet(DATA/'scores.parquet')
    assert len(scores)==257000 and not scores.duplicated(['trade_date','security_id']).any()
    assert scores.trade_date.between('2020-01-01','2024-12-31').all()
    assert scores.feature_date.lt(scores.trade_date).all()
    assert scores.model_fit_date.eq(scores.trade_date.str[:4]+'-01-01').all()
    assert scores.model_fit_date.lt(scores.trade_date).all()
    parts=[]
    for year in range(2016,2025):
        f=pd.read_parquet(FEATURE/f'year={year}/part.parquet',columns=['trade_date','feature_date','security_id','is_train_anchor','x_eligible','target','label_known','x01','x04','x07'])
        c=pd.read_parquet(BASE/'contexts'/f'{year}.parquet',columns=['trade_date','security_id','price_context_eligible'])
        parts.append(f.merge(c,on=['trade_date','security_id'],validate='one_to_one'))
    frame=pd.concat(parts,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True)
    frame['P']=(frame.x04+frame.x01-frame.x07)/3
    oof=pd.read_parquet(BASE/'rich_forward_oof.parquet')
    assert not oof.duplicated(['trade_date','security_id']).any()
    assert oof.trade_date.between('2018-01-01','2024-12-31').all()
    assert oof.model_fit_date.eq(oof.trade_date.str[:4]+'-01-01').all()
    assert oof.model_fit_date.lt(oof.trade_date).all()
    assert oof.training_label_known_max.lt(oof.model_fit_date).all()
    coefficients={(c['candidate'],c['fit_date']):c for c in read(DATA/'coefficients.json')}
    checks=[];max_alpha_error=0.;max_kkt=0.
    for year in range(2020,2025):
        fit=f'{year}-01-01';known=frame.label_known.fillna('')
        mask=(frame.trade_date.ge(f'{year-4}-01-01')&frame.trade_date.lt(fit)&frame.feature_date.lt(frame.trade_date)&
          frame.is_train_anchor&frame.x_eligible&frame.price_context_eligible&known.ne('')&known.lt(fit)&
          np.isfinite(frame[['target','x01','x04','x07']]).all(axis=1))
        q=frame.loc[mask].copy();assert len(q)>0
        shared=q.merge(oof[['trade_date','security_id','p_hgb','p_ridge']],on=['trade_date','security_id'],validate='one_to_one')
        shared=shared.sort_values(['trade_date','security_id']).reset_index(drop=True)
        assert len(shared)>0 and np.isfinite(shared[['p_hgb','p_ridge']]).all(axis=None)
        for candidate,sample,columns in [('N9',q,['P']),('N10',shared,['p_hgb','p_ridge','P']),('N11',shared,['p_hgb','p_ridge'])]:
            info=coefficients[candidate,fit];counts=sample.groupby('trade_date').trade_date.transform('size')
            weights=(len(sample)/(sample.trade_date.nunique()*counts)).to_numpy(float)
            x=sample[columns].to_numpy(float);y=sample.target.to_numpy(float);coef=np.array(info['coefficients'])
            assert len(sample)==info['rows'] and sample.trade_date.nunique()==info['dates']
            assert sample.label_known.max()==info['label_known_max']<fit
            assert (coef>=0).all() and np.isfinite(coef).all()
            a=x*np.sqrt(weights)[:,None];b=y*np.sqrt(weights);norm=np.sqrt((a*a).sum(axis=0))
            normalized=np.divide(a,norm,out=np.zeros_like(a),where=norm>0)
            z=coef*norm;gradient=normalized.T@(normalized@z-b)
            violation=max(np.max(np.maximum(-gradient,0),initial=0),np.max(np.abs(gradient[z>0]),initial=0))
            assert violation<=1e-8*(1+np.linalg.norm(b)),(candidate,year,violation)
            assert (coef[norm==0]==0).all();max_kkt=max(max_kkt,float(violation))
            if candidate=='N9':
                denominator=np.sum(weights*x[:,0]**2);expected=max(0.,np.sum(weights*x[:,0]*y)/denominator) if denominator else 0.
                assert abs(coef[0]-expected)<=1e-12
            else:
                keyhash=hashlib.sha256(pd.util.hash_pandas_object(sample[['trade_date','security_id']],index=False).to_numpy().tobytes()).hexdigest()
                assert keyhash==info['shared_sample_keys_sha256']
                assert hashlib.sha256(y.tobytes()).hexdigest()==info['shared_target_sha256']
                assert hashlib.sha256(weights.tobytes()).hexdigest()==info['shared_weights_sha256']
            current=scores.loc[scores.model_fit_date.eq(fit)].merge(frame,on=['trade_date','security_id'],how='left',validate='one_to_one',suffixes=('','_feature'))
            current=current.merge(oof[['trade_date','security_id','p_hgb','p_ridge']],on=['trade_date','security_id'],how='left',validate='one_to_one',suffixes=('','_source'))
            available=current.x_eligible.fillna(False).to_numpy(bool)&current.price_context_eligible.fillna(False).to_numpy(bool)&np.isfinite(current.P)
            assert np.array_equal(current['fallback_'+candidate].to_numpy(bool),~available)
            assert current['training_label_known_max_'+candidate].eq(sample.label_known.max()).all()
            assert np.isfinite(current.loc[available,['p_hgb_source','p_ridge_source']]).all(axis=None)
            inference={'P':current.P.to_numpy(),'p_hgb':current.p_hgb_source.to_numpy(),'p_ridge':current.p_ridge_source.to_numpy()}
            expected=np.zeros(len(current));design=np.column_stack([inference[c] for c in columns])
            expected[available]=design[available]@coef
            error=float(np.max(np.abs(expected-current['alpha_'+candidate].to_numpy(float)),initial=0));assert error<=1e-14
            max_alpha_error=max(max_alpha_error,error)
            np.testing.assert_array_equal(current.prior_P,current.P)
            np.testing.assert_array_equal(current.p_hgb,current.p_hgb_source)
            np.testing.assert_array_equal(current.p_ridge,current.p_ridge_source)
            checks.append(dict(candidate=candidate,year=year,training_rows=len(sample),inference_rows=len(current),fallback_rows=int((~available).sum()),alpha_max_error=error,normalized_kkt_violation=float(violation)))
    pd.DataFrame(checks).to_csv(OUT/'checks.csv',index=False)
    put(OUT/'receipt.json',dict(passed=True,source_manifest_sha256=digest(SOURCE/'manifest.json'),audit_source_sha256=digest(Path(__file__)),
      predecessor_source_sha256=digest(predecessor),predecessor_failure_sha256=digest(old_failure),regression_test_sha256=digest(ROOT/'tests/test_research_v2_prior_audit.py'),
      technical_change='Only Series-to-ndarray conversion before numpy.max(initial=0); all mathematical definitions and tolerances unchanged',
      verified_annual_fits=15,verified_score_rows=257000,extra_source_model_refits=0,strict_forward_OOF=True,matched_N10_N11=True,
      maximum_alpha_error=max_alpha_error,maximum_normalized_KKT_violation=max_kkt,post2024_accessed=False,economic_outcomes_accessed=False,
      limitation='Checks frozen inputs, clocks, nonnegative least-squares optimality and alpha arithmetic; does not establish true net-return forecast calibration.'))
    put(OUT/'manifest.json',dict(passed=True,source_manifest_sha256=digest(SOURCE/'manifest.json'),audit_source_sha256=digest(Path(__file__)),files_sha256={p.name:digest(p) for p in OUT.iterdir()}))
    print('PASS independent prior audit')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:
        mf=read(OUT/'manifest.json');assert mf['passed'] and digest(Path(__file__))==mf['audit_source_sha256']
        assert digest(SOURCE/'manifest.json')==mf['source_manifest_sha256']
        for path,h in mf['files_sha256'].items():assert digest(OUT/path)==h
        print('PASS prior audit receipts')
    else:
        try:run()
        except BaseException:
            import traceback
            if OUT.exists():
                with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
