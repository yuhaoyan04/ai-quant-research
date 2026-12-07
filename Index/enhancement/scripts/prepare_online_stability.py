"""Add causally fitted rank blends to an immutable, bounded research input cache."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.online_blend import open_horizon_return, matured_stack_weights
from index_build.sources import digest
from enhancement_families import active_weights, exposures_capped
from research_csi1000_optimizer import ranked
from study_frozen_scores import FIELDS, load_scores


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new immutable input directory')
    source=json.loads((args.inputs/'manifest.json').read_text())
    if source['holdout_accessed'] or source['last']>'2024-12-31':
        raise ValueError('Inputs cross the declared research boundary')
    args.output.mkdir(parents=True)
    for name,expected in source['files'].items():
        if digest(args.inputs/name)!=expected:raise ValueError(f'Changed input {name}')
        if name!='contexts.parquet':copy2(args.inputs/name,args.output/name)
    context=pd.read_parquet(args.inputs/'contexts.parquet')
    coverage=pd.read_csv(args.inputs/'coverage.csv')
    scores,score_manifest=load_scores('2019-12-20','2024-12-31',verify_digest=True)
    market=pd.read_parquet(args.inputs/'market.parquet')
    days=pd.Index(pd.read_csv(args.inputs/'official.csv').trade_date)
    wide={c:market.pivot(index='trade_date',columns='security_id',values=c).reindex(days)
          for c in ['qfq_return_1d','qfq_status','trade_status','observed_trade','open','pre_close']}
    valid=wide['qfq_status'].eq('linked') & np.isfinite(wide['qfq_return_1d'])
    stopped=wide['qfq_status'].eq('no_trade') & wide['trade_status'].eq(0)
    valid |= stopped
    gross=(1+wide['qfq_return_1d']).where(~stopped,1.)
    overnight=wide['open']/wide['pre_close']
    observed=wide['observed_trade'].eq(True)
    blocks=dict(iter(context.groupby('trade_date',sort=True)))
    ranks,smoothed,history,observations,excluded={}, {}, {}, [], []
    for row in coverage.itertuples(index=False):
        day=row.trade_date;f=blocks[day];ids=pd.Index(f.security_id)
        frame=scores.get(row.signal_date,pd.DataFrame(columns=[*FIELDS,'available_date'])).reindex(ids)
        frame=frame[list(FIELDS)].where(frame.available_date.lt(day),axis=0)
        q=np.column_stack([ranked(frame[field]) for field in FIELDS])
        ranks[day]=pd.DataFrame(q,index=ids,columns=FIELDS)
        week=pd.Timestamp(day).to_period('W-SUN');earlier=[w for w in history if w<week]
        previous=history[max(earlier)].reindex(ids).fillna(0).to_numpy() if earlier else q
        smoothed[day]=(q+previous)/2
        history.setdefault(week,ranks[day])
        start=days.get_loc(day);window=days[start:start+6]
        if len(window)!=6 or start+6>=len(days):
            excluded.append(dict(trade_date=day,reason='incomplete_open5_label_or_availability'));continue
        matrices=[x.reindex(index=window,columns=ids).to_numpy() for x in [gross,overnight,valid,observed]]
        label=open_horizon_return(*matrices)
        good=np.isfinite(label)&frame.notna().all(axis=1).to_numpy()
        if good.sum()<500:
            excluded.append(dict(trade_date=day,reason='insufficient_audited_paired_labels'));continue
        x=q[good];y=ranked(pd.Series(label[good]))
        observations.append(dict(trade_date=day,label_end=window[-1],available_date=days[start+6],
                                 stocks=int(good.sum()),gram=x.T@x/len(x),cross=x.T@y/len(x)))
    requests=coverage[['trade_date','risk_date']].rename(columns={'risk_date':'label_cutoff'})
    weights=matured_stack_weights(observations,requests,FIELDS)
    weights.to_csv(args.output/'blend_weights.csv',index=False)
    pd.DataFrame(excluded).to_csv(args.output/'blend_excluded.csv',index=False)
    serial=[{**o,'gram':o['gram'].tolist(),'cross':o['cross'].tolist()} for o in observations]
    (args.output/'blend_observations.json').write_text(json.dumps(serial,indent=2,allow_nan=False)+'\n')
    by_day=weights.set_index('trade_date')
    result=[]
    for day,f in blocks.items():
        f=f.copy();b=f.benchmark_weight.to_numpy()
        group=f.industry.to_numpy();industry=group[:,None]==np.unique(group)
        beta=f.raw_beta.to_numpy()
        enough=coverage.loc[coverage.trade_date.eq(day),'minimum_score_coverage'].item()>=.8
        for name,weight in [('equal_four',np.ones(4)/4),
                            ('online_four',by_day.loc[day,list(FIELDS)].to_numpy(dtype=float)),
                            ('equal_three',np.array([1.,0.,1.,1.])/3),
                            ('defensive',np.array([0.,1.,0.,0.]))]:
            score=smoothed[day]@weight
            tail=np.sign(score)*np.maximum(np.abs(score)-.6,0.)
            aim=active_weights(tail,b,group) if enough else np.zeros(len(b))
            f[f'aim_{name}']=exposures_capped(aim,industry,beta)
        result.append(f)
    pd.concat(result,ignore_index=True).to_parquet(args.output/'contexts.parquet',index=False)
    manifest={**source,'scope':'conditional_inputs_with_matured_online_rank_stacking',
        'parent_manifest_sha256':digest(args.inputs/'manifest.json'),
        'score_manifest_sha256':digest(Path(__import__('study_frozen_scores').SOURCE)/'manifest.json'),
        'online_source_code_sha256':digest(Path(__file__)),
        'label_horizon_sessions':5,'label_available_lag_sessions':1,
        'label_cutoff':'strictly before risk_date','online_cross_sections':len(observations),
        'files':{p.name:digest(p) for p in sorted(args.output.glob('*')) if p.is_file()}}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Prepared {len(observations)} audited open5 cross sections, {len(weights)} causal blend decisions',flush=True)


if __name__=='__main__':main()
