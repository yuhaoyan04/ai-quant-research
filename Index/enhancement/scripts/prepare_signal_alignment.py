"""Test signal breadth, duplicated score content, and portfolio-aligned online fitting."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_build.signal_transforms import centered_ranks,weighted_industry_moments
from index_build.online_blend import open_horizon_return,matured_stack_weights
from enhancement_families import active_weights,exposures_capped
from study_frozen_scores import FIELDS,load_scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Use a new immutable cache directory')
    source=json.loads((a.inputs/'manifest.json').read_text())
    if source['holdout_accessed'] or source['last']>'2024-12-31':raise ValueError('Development data only')
    a.output.mkdir(parents=True)
    for name,expected in source['files'].items():
        if digest(a.inputs/name)!=expected:raise ValueError(f'Changed cache {name}')
        if name!='contexts.parquet':copy2(a.inputs/name,a.output/name)
    context=pd.read_parquet(a.inputs/'contexts.parquet');blocks=dict(iter(context.groupby('trade_date',sort=True)))
    coverage=pd.read_csv(a.inputs/'coverage.csv');days=pd.Index(pd.read_csv(a.inputs/'official.csv').trade_date)
    scores,_=load_scores('2019-12-20','2024-12-31',verify_digest=True)
    market=pd.read_parquet(a.inputs/'market.parquet')
    wide={c:market.pivot(index='trade_date',columns='security_id',values=c).reindex(days)
          for c in ['qfq_return_1d','qfq_status','trade_status','observed_trade','open','pre_close']}
    stopped=wide['qfq_status'].eq('no_trade')&wide['trade_status'].eq(0)
    valid=(wide['qfq_status'].eq('linked')&np.isfinite(wide['qfq_return_1d']))|stopped
    matrices=[(1+wide['qfq_return_1d']).where(~stopped,1.),wide['open']/wide['pre_close'],valid,wide['observed_trade'].eq(True)]
    history,prepared,observations,breadth={},{},[],[]
    for row in coverage.itertuples(index=False):
        day=row.trade_date;f=blocks[day];ids=pd.Index(f.security_id)
        frame=scores.get(row.signal_date,pd.DataFrame(columns=[*FIELDS,'available_date'])).reindex(ids)
        frame=frame[list(FIELDS)].where(frame.available_date.lt(day),axis=0)
        q=np.column_stack([centered_ranks(frame[c]) for c in FIELDS])
        risk_component=centered_ranks((frame.xgboost_defensive_score-frame.xgboost_plain_score)/.65)
        orthogonal=q.copy();orthogonal[:,1]=risk_component
        all_valid=frame.notna().all(axis=1).to_numpy()
        week=pd.Timestamp(day).to_period('W-SUN');past=[w for w in history if w<week]
        earlier=history[max(past)] if past else None
        old_q=earlier[0].reindex(ids).fillna(0).to_numpy() if earlier else q
        old_o=earlier[1].reindex(ids).fillna(0).to_numpy() if earlier else orthogonal
        smooth=(q+old_q)/2;smooth_o=(orthogonal+old_o)/2
        history.setdefault(week,(pd.DataFrame(q,index=ids),pd.DataFrame(orthogonal,index=ids)))
        prepared[day]=(smooth,smooth_o,all_valid)
        start=days.get_loc(day);window=days[start:start+6]
        if len(window)==6 and start+6<len(days):
            label=open_horizon_return(*[x.reindex(index=window,columns=ids).to_numpy() for x in matrices])
            good=np.isfinite(label)&all_valid
            if good.sum()>=500:
                target=centered_ranks(label[good]);b=f.benchmark_weight.to_numpy()[good]
                gram,cross=weighted_industry_moments(q[good],target,b,f.industry.to_numpy()[good])
                observations.append(dict(trade_date=day,label_end=window[-1],available_date=days[start+6],
                    stocks=int(good.sum()),gram=gram,cross=cross))
    requests=coverage[['trade_date','risk_date']].rename(columns={'risk_date':'label_cutoff'})
    weights=matured_stack_weights(observations,requests,FIELDS)
    weights.to_csv(a.output/'industry_blend_weights.csv',index=False);by_day=weights.set_index('trade_date')
    serial=[{**o,'gram':o['gram'].tolist(),'cross':o['cross'].tolist()} for o in observations]
    (a.output/'industry_blend_observations.json').write_text(json.dumps(serial,indent=2,allow_nan=False)+'\n')
    panels=[]
    for day,f in blocks.items():
        f=f.copy();q,o,eligible=prepared[day];b=f.benchmark_weight.to_numpy();group=f.industry.to_numpy()
        h=group[:,None]==np.unique(group);beta=f.raw_beta.to_numpy()
        raw=q.mean(axis=1)
        candidates={'pooled_rerank':centered_ranks(raw,eligible=eligible),
            'industry_rerank':centered_ranks(raw,group,eligible),
            'risk_component':centered_ranks(o.mean(axis=1),eligible=eligible),
            'industry_stack':centered_ranks(q@by_day.loc[day,list(FIELDS)].to_numpy(dtype=float),group,eligible)}
        enough=coverage.loc[coverage.trade_date.eq(day),'minimum_score_coverage'].item()>=.8
        for name,score in {'equal_four_consensus':raw,**candidates}.items():
            tail=np.sign(score)*np.maximum(np.abs(score)-.6,0.)
            breadth.append(dict(trade_date=day,signal=name,eligible=int(eligible.sum()),
                positive_names=int((tail>0).sum()),negative_names=int((tail<0).sum()),
                score_std=float(np.std(score)),signal_date=coverage.loc[coverage.trade_date.eq(day),'signal_date'].item()))
            if name!='equal_four_consensus':
                aim=active_weights(tail,b,group) if enough else np.zeros(len(b))
                f[f'aim_{name}']=exposures_capped(aim,h,beta)
        panels.append(f)
    pd.concat(panels,ignore_index=True).to_parquet(a.output/'contexts.parquet',index=False)
    pd.DataFrame(breadth).to_csv(a.output/'signal_breadth.csv',index=False)
    manifest={**source,'scope':'development_only_signal_alignment',
        'parent_manifest_sha256':digest(a.inputs/'manifest.json'),'holdout_accessed':False,
        'new_source_sha256':{str(path):digest(path) for path in [Path(__file__),
            Path(__import__('index_build.signal_transforms',fromlist=['x']).__file__),
            Path(__import__('index_build.online_blend',fromlist=['x']).__file__)]},
        'files':{p.name:digest(p) for p in sorted(a.output.glob('*')) if p.is_file()}}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pd.DataFrame(breadth).groupby('signal')[['positive_names','negative_names','score_std']].mean().round(3).to_string(),flush=True)


if __name__=='__main__':main()
