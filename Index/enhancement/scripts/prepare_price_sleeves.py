"""Price-only sleeves and fixed equal allocations; all observations precede the signal date."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd

from index_build.signal_transforms import centered_ranks
from index_build.sources import digest
from enhancement_families import active_weights,exposures_capped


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
    raw=pd.read_parquet(a.inputs/'market.parquet')
    if raw.trade_date.max()>'2024-12-31':raise ValueError('Test outcomes are forbidden')
    stopped=raw.qfq_status.eq('no_trade')&raw.trade_status.eq(0)
    good=raw.qfq_status.eq('linked')&np.isfinite(raw.qfq_return_1d)
    raw['audited_return']=raw.qfq_return_1d.where(good).mask(stopped,0.)
    returns=raw.pivot(index='trade_date',columns='security_id',values='audited_return')
    coverage=pd.read_csv(a.inputs/'coverage.csv').set_index('trade_date')
    panels,proof=[],[]
    for day,f in pd.read_parquet(a.inputs/'contexts.parquet').groupby('trade_date',sort=True):
        f=f.copy();stamp=coverage.at[day,'signal_date']
        if not stamp<coverage.at[day,'risk_date']<day:raise ValueError('Unlagged price signal')
        stop=returns.index.get_loc(stamp)+1
        ids=pd.Index(f.security_id);b=f.benchmark_weight.to_numpy();group=f.industry.to_numpy()
        h=group[:,None]==np.unique(group);beta=f.raw_beta.to_numpy()
        enough=coverage.at[day,'minimum_score_coverage']>=.8
        for name,length,sign in [('momentum20',20,1.),('reversal5',5,-1.)]:
            history=returns.iloc[max(0,stop-length):stop].reindex(columns=ids)
            valid=history.notna().all(axis=0).to_numpy()&(len(history)==length)
            value=sign*(np.prod(1+history.to_numpy(),axis=0)-1)
            score=centered_ranks(value,eligible=valid)
            tail=np.sign(score)*np.maximum(np.abs(score)-.6,0.)
            own_ready=enough and valid.mean()>=.8
            sleeve=exposures_capped(active_weights(tail,b,group),h,beta) if own_ready else np.zeros(len(b))
            f[f'aim_{name}']=sleeve
            f[f'aim_ensemble_{name}']=exposures_capped((f.aim_equal_four.to_numpy()+sleeve)/2,h,beta)
            proof.append(dict(trade_date=day,signal=name,signal_date=stamp,
                first_observation=history.index[0],last_observation=history.index[-1],
                observations=len(history),coverage=float(valid.mean()),ready=own_ready))
        panels.append(f)
    pd.concat(panels,ignore_index=True).to_parquet(a.output/'contexts.parquet',index=False)
    pd.DataFrame(proof).to_csv(a.output/'price_signal_coverage.csv',index=False)
    manifest={**source,'scope':'development_only_price_sleeves',
        'parent_manifest_sha256':digest(a.inputs/'manifest.json'),'holdout_accessed':False,
        'price_sleeve_code_sha256':digest(Path(__file__)),
        'files':{p.name:digest(p) for p in sorted(a.output.glob('*')) if p.is_file()}}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pd.DataFrame(proof).groupby('signal')[['coverage','ready']].mean().to_string(),flush=True)


if __name__=='__main__':main()
