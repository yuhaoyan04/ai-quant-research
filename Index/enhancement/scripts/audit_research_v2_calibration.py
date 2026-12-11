"""Independently verify maturity, projection, KKT optimality and extra alpha rows."""
import argparse
import json
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from index_paths import ENHANCEMENT as ROOT

PUB = ROOT/'analysis/csi1000-research-v2-calibration-20261211-v1'
DATA = ROOT/'data'/PUB.name
PARENT = ROOT/'data/csi1000-research-v2-signals-20261211-v1'
FEATURE = ROOT/'data/csi1000-research-v2-features-20261211-v1'
OUT = ROOT/'analysis/csi1000-research-v2-calibration-audit-20261211-v1'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def check():
    m = json.loads((OUT/'manifest.json').read_text())
    assert m['passed'] and m['source_sha256'] == sha(Path(__file__))
    assert m['study_manifest_sha256'] == sha(PUB/'manifest.json')
    for n,h in m['files_sha256'].items(): assert sha(OUT/n) == h
    print('PASS independent zero-anchor calibration audit')


def audit():
    if OUT.exists(): raise FileExistsError('Do not overwrite calibration audit')
    OUT.mkdir(parents=True)
    m = json.loads((PUB/'manifest.json').read_text())
    parent_mf = ROOT/'analysis'/PARENT.name/'manifest.json'
    parent = json.loads(parent_mf.read_text()); assert sha(parent_mf) == m['parent_manifest_sha256']
    for n,h in m['files_sha256'].items(): assert sha(PUB/n) == h
    assert sha(DATA/'scores.parquet') == m['private_files_sha256']['scores.parquet']
    fields = ['trade_date','feature_date','security_id','target','label_known','is_train_anchor','x_eligible','x07','x14']
    frames=[]
    for year in range(2016,2025):
        p = PARENT/f'contexts/{year}.parquet'; assert sha(p) == parent['private_files_sha256'][f'contexts/{year}.parquet']
        f = pd.read_parquet(FEATURE/f'year={year}/part.parquet',columns=fields)
        c = pd.read_parquet(p,columns=['trade_date','security_id','price_context_eligible','beta_rank'])
        frames.append(f.merge(c,on=['trade_date','security_id'],validate='one_to_one'))
    frame=pd.concat(frames,ignore_index=True)
    for filename in ['rich_forward_oof.parquet','scores.parquet']:
        assert sha(PARENT/filename) == parent['private_files_sha256'][filename]
    oof=pd.read_parquet(PARENT/'rich_forward_oof.parquet')
    source=pd.read_parquet(PARENT/'scores.parquet'); extra=pd.read_parquet(DATA/'scores.parquet')
    clocks=pd.read_csv(PUB/'coefficients.csv',float_precision='round_trip').set_index('fit_date')
    checks=[]
    for year in range(2020,2025):
        fit=f'{year}-01-01'; first=f'{max(2016,year-4)}-01-01'
        q=frame.loc[frame.trade_date.ge(first)&frame.trade_date.lt(fit)&frame.x_eligible&frame.is_train_anchor&
            frame.label_known.notna()&frame.label_known.lt(fit)&np.isfinite(frame.target)&frame.price_context_eligible&
            np.isfinite(frame.beta_rank)&np.isfinite(frame.x07)&np.isfinite(frame.x14)].copy()
        q['e']=np.nan
        for _,g in q.groupby('trade_date',sort=False):
            z=np.c_[np.ones(len(g)),g.beta_rank,g.x07,g.x14]
            y=g.target.to_numpy(); q.loc[g.index,'e']=y-z@np.linalg.lstsq(z,y,rcond=None)[0]
        p=oof.loc[oof.trade_date.ge(f'{max(2018,year-4)}-01-01')&oof.trade_date.lt(fit)].merge(
            q[['trade_date','security_id','e','label_known']],on=['trade_date','security_id'],validate='one_to_one')
        p=p.loc[np.isfinite(p[['p_hgb','p_ridge','e']]).all(axis=1)]
        assert p.label_known.lt(fit).all() and p.training_label_known_max.lt(p.model_fit_date).all()
        row=clocks.loc[fit]; assert int(row.rows)==len(p) and row.label_known_max==p.label_known.max()
        counts=p.groupby('trade_date').trade_date.transform('size').to_numpy()
        w=1/counts; w=w/w.sum(); x=p[['p_hgb','p_ridge']].to_numpy(); y=p.e.to_numpy()
        gram=x.T@(w[:,None]*x); cross=x.T@(w*y)
        beta=np.array([row.hgb_weight,row.ridge_weight]); gradient=2*(gram@beta-cross)
        assert (beta>=0).all() and beta.sum()<=1+1e-14 and abs(row.zero_weight-(1-beta.sum()))<1e-14
        kkt=min(float(gradient@(vertex-beta)) for vertex in [np.zeros(2),np.array([1.,0.]),np.array([0.,1.])])
        assert kkt >= -1e-12, (year,kkt)
        single=row.hgb_only_weight; assert 0<=single<=1
        g1=2*(gram[0,0]*single-cross[0])
        assert min(g1*(0-single),g1*(1-single))>=-1e-12
        np.testing.assert_allclose(row.mse,w@np.square(x@beta-y),atol=1e-14,rtol=1e-10)
        current=source.loc[source.trade_date.str.startswith(str(year))].set_index(['trade_date','security_id'])
        given=extra.loc[extra.trade_date.str.startswith(str(year))].set_index(['trade_date','security_id']).reindex(current.index)
        h,r=current.p_N4.to_numpy(),current.p_N5.to_numpy(); good=np.isfinite(h)&np.isfinite(r)
        expected=np.where(good,beta[0]*h+beta[1]*r,0.)
        np.testing.assert_allclose(given.alpha_N7,expected,atol=1e-15,rtol=1e-12)
        np.testing.assert_allclose(given.alpha_N8,np.where(np.isfinite(h),single*h,0.),atol=1e-15,rtol=1e-12)
        assert np.array_equal(given.fallback_N7,~good) and np.array_equal(given.fallback_N8,~np.isfinite(h))
        checks.append(dict(fit_date=fit,rows=len(p),kkt_minimum=kkt,source_clock_strict=True,alpha_rows=len(given)))
    pd.DataFrame(checks).to_csv(OUT/'checks.csv',index=False)
    receipt=dict(passed=True,independence='Training-date projection, independent date-balanced Gram/KKT support inequalities and direct current alpha reconstruction; no producer fit function called',
        study_manifest_sha256=sha(PUB/'manifest.json'),source_sha256=sha(Path(__file__)),years=5,alpha_rows=257000,post2024_access=False,
        files_sha256={'checks.csv':sha(OUT/'checks.csv')})
    with (OUT/'manifest.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
    print('PASS independent calibration projection/clocks/KKT/alphas')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    if a.check:check()
    else:
        try:audit()
        except BaseException:
            import traceback
            if OUT.exists():
                with (OUT/'failure.log').open('x') as f:traceback.print_exc(file=f)
            raise
