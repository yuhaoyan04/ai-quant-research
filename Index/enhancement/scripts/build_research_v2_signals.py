"""Registered development-only metadata, annual forecasts and strict OOF fusion.

--prepare freezes sources and the root registry; --build is disabled without its
exact SHA and authorization. No optimizer, economic replay or reserved data read.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing as mp
from pathlib import Path
import pickle

import joblib
import numpy as np
import pandas as pd
import research_v2_signals as s
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-research-v2-signals-20261211-v1'
PUB=ROOT/'analysis'/NAME;PRIVATE=ROOT/'data'/NAME
FEATURE=ROOT/'data/csi1000-research-v2-features-20261211-v1'
FEATURE_PUB=ROOT/'analysis/csi1000-research-v2-features-20261211-v1'
PANEL=ROOT/'data/causal-adjusted-quotes-20261210-v1'
N1=ROOT/'data/csi1000-final-quote-models-20261210-v1/scores.parquet'
BASKET=ROOT/'data/csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
FRAME=None;REGISTRY_PATH=None;REGISTRY_SHA=None


def put(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def prepare(path,sha):
    registry=s.registry_gate(path,sha)
    if PUB.exists() or PRIVATE.exists():raise FileExistsError('Fresh outputs required')
    PUB.mkdir(parents=True);PRIVATE.mkdir(parents=True)
    sources=[Path(__file__),Path(s.__file__),ROOT/'scripts/build_research_v2_features.py',ROOT/'tests/test_research_v2_signals.py']
    put(PUB/'protocol.json',dict(registry_sha256=sha,registry=registry,source_pins={str(p):s.digest(p) for p in sources},
      scope='2016–2024 development samples;2015 quote-only warmup',reserved_access=False,economic_backtests=False,
      context='Pure price-only beta60/vol60; market proxy mean uses full contemporaneous timely source before selecting feature IDs; beta rank uses all Xeligible causal-context names independently of Y',
      industry_or_size_read=False,
      label='Frozen target; mature-train-date OLS residual on [1,beta_rank,x07,x14]; matched N0 same price context; N3 risk norm sqrt(5)*lagged60day SD inverted at inference',
      output='Native five-open simple-return-target prediction, no additional rank/center/SD or .0025; unavailable prediction zero',
      oof='N4/N5 forecast2018(train2016–17),2019(train2016–18),then4yr annual; N6fit only prior4year already-forward OOF whose label_known<Jan1',
      n1='Reuse original raw_pred_hgb/eligibility, no refit/context eligibility changes',threads=2))


def context_for_year(feature,year):
    frames=[]
    for y in [year-1,year]:
        assert 2015<=y<=2024
        q=pd.read_parquet(PANEL/f'year={y}/data.parquet',columns=['trade_date','available_date','security_id','reference_proxy_return','adjustment_segment'])
        q.trade_date=q.trade_date.astype(str);q.available_date=q.available_date.astype(str);frames.append(q)
    return s.price_context(feature,pd.concat(frames,ignore_index=True))


def fit_year(year):
    current=FRAME.loc[FRAME.trade_date.str.startswith(str(year))]
    output=current[['trade_date','feature_date','security_id','x_eligible']].copy();audits=[]
    names=['N4','N5'] if year<2020 else ['N0','N2','N3','N4','N5']
    for candidate in names:
        model=s.fit_annual(FRAME,candidate,year,REGISTRY_PATH,REGISTRY_SHA)
        path=PRIVATE/'models'/f'{candidate}-{year}.joblib';joblib.dump(model,path,compress=3)
        prediction=s.predict_annual(model,current)
        output['p_'+candidate]=prediction.raw_prediction_return.to_numpy()
        output['eligible_'+candidate]=prediction.prediction_eligible.to_numpy()
        audits.append(dict(candidate=candidate,fit_date=model.fit_date,training_first=model.training_first,
          training_last=model.training_last,label_known_max=model.last_label_known,rows=model.training_rows,target_kind=model.target_kind,target_units=('clipped_centered_open5d_simple_return' if model.target_kind=='raw_matched_price' else 'price_style_residual_of_clipped_centered_open5d_simple_return'),model_sha256=s.digest(path)))
        print('FIT',year,candidate,model.training_rows,flush=True)
    output['model_fit_date']=f'{year}-01-01'
    output['training_label_known_max']=max(a['label_known_max'] for a in audits if a['candidate'] in ['N4','N5'])
    path=PRIVATE/'annual_predictions'/f'{year}.parquet';output.to_parquet(path,index=False,compression='zstd')
    return audits


def build(path,sha):
    global FRAME,REGISTRY_PATH,REGISTRY_SHA
    registry=s.registry_gate(path,sha);proto=json.loads((PUB/'protocol.json').read_text())
    assert proto['registry_sha256']==sha
    for name,h in proto['source_pins'].items():assert s.digest(name)==h
    if list(PRIVATE.iterdir()):raise FileExistsError('Refuse to overwrite an attempt')
    fm=json.loads((FEATURE_PUB/'manifest.json').read_text())
    assert fm['passed'] and s.digest(FEATURE_PUB/'manifest.json')==registry['feature_manifest_sha256']
    assert s.digest(PANEL/'manifest.json')=='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
    quote_pins={p['year']:p['sha256'] for p in json.loads((PANEL/'manifest.json').read_text())['years']}
    assert s.digest(N1)=='1e584a374df81a10683f99247fa0d8fdc4652ae5dcf56552dc928ede768954ad'
    assert s.digest(BASKET)=='76f19ec7d0cc099e0ac05b50afa923913e328c0dfdaeaa30e24a5d8260de4f6a'
    inputs={str(FEATURE_PUB/'manifest.json'):s.digest(FEATURE_PUB/'manifest.json'),str(N1):s.digest(N1),str(BASKET):s.digest(BASKET)}
    for rel,h in fm['private_files_sha256'].items():assert s.digest(FEATURE/rel)==h
    for year in range(2015,2025):
        assert s.digest(PANEL/f'year={year}/data.parquet')==quote_pins[year]
        p=PANEL/f'year={year}/data.parquet';inputs[str(p)]=s.digest(p)
    put(PUB/'inputs.json',dict(source_pins=inputs,registry_sha256=sha,economic_runs=0))
    (PRIVATE/'contexts').mkdir();(PRIVATE/'models').mkdir();(PRIVATE/'annual_predictions').mkdir()
    frames=[];quality=[]
    for year in range(2016,2025):
        f=pd.read_parquet(FEATURE/f'year={year}/part.parquet');s.development_only(f)
        c=context_for_year(f,year);c.to_parquet(PRIVATE/'contexts'/f'{year}.parquet',index=False,compression='zstd')
        quality.append(dict(year=year,rows=len(c),price_context_missing=int((~c.price_context_eligible).sum()),vol_missing=int((~np.isfinite(c.lag_volatility_60d)|(c.lag_volatility_60d<=0)).sum())))
        cols=['trade_date','security_id','price_context_date','price_context_eligible','beta_raw_60d','beta_rank','lag_volatility_60d']
        frames.append(f.merge(c[cols],on=['trade_date','security_id'],how='left',validate='one_to_one'))
        print('CONTEXT',year,len(c),flush=True)
    pd.DataFrame(quality).to_csv(PUB/'context_quality.csv',index=False)
    FRAME=pd.concat(frames,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True)
    del frames;REGISTRY_PATH=Path(path).resolve();REGISTRY_SHA=sha
    audits=[]
    with ProcessPoolExecutor(max_workers=int(registry.get('workers',4)),mp_context=mp.get_context('fork')) as pool:
        futures=[pool.submit(fit_year,y) for y in range(2018,2025)]
        for future in as_completed(futures):audits.extend(future.result())
    pd.DataFrame(audits).sort_values(['fit_date','candidate']).to_csv(PUB/'fit_clock.csv',index=False)
    annual={y:pd.read_parquet(PRIVATE/'annual_predictions'/f'{y}.parquet') for y in range(2018,2025)}
    oof=pd.concat([g[['trade_date','feature_date','security_id','model_fit_date','training_label_known_max','p_N4','p_N5']].rename(columns={'p_N4':'p_hgb','p_N5':'p_ridge'}) for g in annual.values()],ignore_index=True)
    oof.to_parquet(PRIVATE/'rich_forward_oof.parquet',index=False,compression='zstd')
    original=pd.read_parquet(N1,columns=['trade_date','security_id','raw_pred_hgb','x_eligible'])
    basket=pd.read_parquet(BASKET,columns=['trade_date','security_id']);parts=[];blend_audit=[]
    for year in range(2020,2025):
        coefficients=s.simplex_from_oof(oof,FRAME,f'{year}-01-01',path,sha);blend_audit.append(coefficients)
        p=annual[year].copy();p['p_N6']=coefficients['hgb_weight']*p.p_N4+coefficients['ridge_weight']*p.p_N5
        p['eligible_N6']=np.isfinite(p.p_N6)
        wanted=basket.loc[basket.trade_date.str.startswith(str(year))]
        p=wanted.merge(p,on=['trade_date','security_id'],how='left',validate='one_to_one')
        old=original.loc[original.trade_date.str.startswith(str(year))].rename(columns={'raw_pred_hgb':'p_N1','x_eligible':'eligible_N1'})
        p=p.merge(old,on=['trade_date','security_id'],how='left',validate='one_to_one')
        for candidate in s.CANDIDATES:
            alpha,fallback=s.basket_alpha(p['p_'+candidate],p['eligible_'+candidate].fillna(False).to_numpy(bool))
            p['alpha_'+candidate]=alpha;p['fallback_'+candidate]=fallback
        parts.append(p)
    scores=pd.concat(parts,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True)
    assert len(scores)==257000 and not scores.duplicated(['trade_date','security_id']).any()
    assert np.isfinite(scores[['alpha_'+c for c in s.CANDIDATES]]).all(axis=None)
    scores.to_parquet(PRIVATE/'scores.parquet',index=False,compression='zstd')
    pd.DataFrame(blend_audit).to_csv(PUB/'blend_clock.csv',index=False)
    put(PUB/'receipt.json',dict(passed=True,registry_sha256=sha,years=list(range(2020,2025)),candidates=list(s.CANDIDATES),
      hgb_fits=sum(x['candidate']!='N5' for x in audits),ridge_fits=sum(x['candidate']=='N5' for x in audits),
      n1_refitted=False,production_math_arm=False,reserved_data_accessed=False,economic_runs=0))
    put(PUB/'manifest.json',dict(passed=True,registry_sha256=sha,scores_sha256=s.digest(PRIVATE/'scores.parquet'),
      source_sha256=s.digest(Path(__file__)),private_files_sha256={str(p.relative_to(PRIVATE)):s.digest(p) for p in PRIVATE.rglob('*') if p.is_file()},
      files_sha256={p.name:s.digest(p) for p in PUB.iterdir() if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--build',action='store_true')
    parser.add_argument('--registry',type=Path,required=True);parser.add_argument('--registry-sha256',required=True);a=parser.parse_args()
    if a.prepare:prepare(a.registry,a.registry_sha256)
    else:
        try:build(a.registry,a.registry_sha256)
        except BaseException:
            import traceback
            with (PUB/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
