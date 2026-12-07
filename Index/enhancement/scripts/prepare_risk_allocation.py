"""Reallocate verified archived preferences using equal, diagonal and full factor risk."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_build.training_clock import verified_price_history
from index_build.risk_direction import inverse_risk_direction
from enhancement_families import active_weights,exposures_capped
from sweep_index_enhancement import clip_active


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--verified-training',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Use a new immutable cache directory')
    m=json.loads((a.inputs/'manifest.json').read_text())
    if m['holdout_accessed'] or m['last']>'2024-12-31':raise ValueError('Development inputs only')
    a.output.mkdir(parents=True)
    for name,expected in m['files'].items():
        if digest(a.inputs/name)!=expected:raise ValueError(f'Changed cache {name}')
        if name!='contexts.parquet':copy2(a.inputs/name,a.output/name)
    quality=json.loads((a.verified_training/'manifest.json').read_text())
    for name in ['price_link_events.csv','price_calendar.csv']:
        if digest(a.verified_training/name)!=quality['files'][name]:raise ValueError('Changed price-quality evidence')
    events=pd.read_csv(a.verified_training/'price_link_events.csv')
    calendar=pd.read_csv(a.verified_training/'price_calendar.csv').trade_date.to_numpy()
    coverage=pd.read_csv(a.inputs/'coverage.csv').set_index('trade_date')
    panels,audit,history=[],[],{}
    for day,f in pd.read_parquet(a.inputs/'contexts.parquet').groupby('trade_date',sort=True):
        f=f.copy();stamp=coverage.at[day,'signal_date'];week=pd.Timestamp(day).to_period('W-SUN')
        past=[w for w in history if w<week];previous=history[max(past)] if past else stamp
        history.setdefault(week,stamp)
        ids=f.security_id.to_numpy();b=f.benchmark_weight.to_numpy();g=f.industry.to_numpy();h=g[:,None]==np.unique(g)
        valid=(verified_price_history(ids,np.repeat(stamp,len(ids)),events,calendar,252)
               &verified_price_history(ids,np.repeat(previous,len(ids)),events,calendar,252))
        q=np.where(valid,f.aim_equal_four.to_numpy()/b,0.)
        ready=coverage.at[day,'minimum_score_coverage']>=.8 and valid.mean()>=.8
        root=f[[c for c in f if c.startswith('slow_root_')]].to_numpy().T
        d=f.specific_variance.to_numpy();beta=f.raw_beta.to_numpy()
        base=active_weights(q,b,g)
        equal=active_weights(q,b,g,intensity=np.ones(len(b)))
        diagonal=inverse_risk_direction(q,h,d)
        full=inverse_risk_direction(q,h,d,root)
        for name,vector in [('verified_preference',base),('equal_active',equal),
                            ('diagonal_allocation',diagonal),('factor_allocation',full)]:
            if name in {'diagonal_allocation','factor_allocation'}:
                magnitude=np.abs(vector).sum()
                vector=vector*(.1/magnitude) if magnitude>1e-12 else np.zeros(len(b))
            vector=clip_active(vector,b,g)
            f[f'aim_{name}']=exposures_capped(vector,h,beta) if ready else np.zeros(len(b))
        audit.append(dict(trade_date=day,current_feature=stamp,previous_feature=previous,
                          verified_fraction=float(valid.mean()),ready=ready))
        panels.append(f)
    pd.concat(panels,ignore_index=True).to_parquet(a.output/'contexts.parquet',index=False)
    pd.DataFrame(audit).to_csv(a.output/'risk_allocation_coverage.csv',index=False)
    manifest={**m,'scope':'verified_preference_risk_allocation','holdout_accessed':False,
        'parent_manifest_sha256':digest(a.inputs/'manifest.json'),'verified_training_sha256':digest(a.verified_training/'manifest.json'),
        'allocation_code_sha256':digest(Path(__file__)),
        'files':{p.name:digest(p) for p in sorted(a.output.glob('*')) if p.is_file()}}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':main()
