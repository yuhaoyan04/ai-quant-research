"""Independent N1 own-risk development attempt with the original N1 forecast and costs."""
import argparse
import multiprocessing as mp
import shutil
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import study_development_v2_portfolios as parent
from development_v2_execution import attribution
from final_reserved_inputs import ANALYSIS, DATA, digest

NAME=parent.package('ownrisk-portfolios')
OUT, PRIVATE=ANALYSIS/NAME,DATA/NAME
AUTH=parent.CONFIG/'ownrisk-execution.json'
ADD=parent.CONFIG/'risk-addendum.json'
ORIGINAL=parent.OUT/'inputs.json'
PARENT_MF=parent.OUT/'manifest.json'
ORIGINAL_SHA='7b486fa0d6f7b29deb5b95ef43b5660efa53699a0b0c10d193893d3862e6fadc'
PARENT_PIN='aaf3c2a5520a61b1c56087720008c7b60608aa55e1a4b662acce76c819797a0a'
PARENT_SOURCE_SHA='142289a499e8c089020ae83b0b0e06f9d6025a453b46a74531f4e339e3496e17'
SCALE=ANALYSIS/parent.package('ownrisk')
OWN='N1_ownrisk20'
ARMS=[parent.PASSIVE,parent.MEAN,OWN]


def protocol():
    return dict(arms=ARMS,workers=3,first='2020-01-02',last='2024-12-31',capital_cny=10**9,
        original_inputs_sha256=ORIGINAL_SHA,parent_manifest_sha256=PARENT_PIN,parent_source_sha256=PARENT_SOURCE_SHA,
        post2024_access=False,alpha_source='Frozen N1 return-scale forecast and original fallback bit, no recalibration',
        mechanism='Only replace N1 daily covariance scalar with max(common_k,slow_own,fast_own20).',
        old_slow_te_diagnostic='Previous common slow multiplier remains the diagnostic comparator; actual optimization and used TE use effective_k.',
        hard_budget='Annual .64% planned TE unchanged; five-session covariance in objective and unscaled quote vol in impact.')


def source_lock():
    spec=protocol();auth=parent.read(AUTH)
    assert parent.read(OUT/'protocol.json')==spec
    for key in ['arms','workers','original_inputs_sha256','parent_manifest_sha256']:
        assert auth[key]==spec[key]
    assert auth['authorized'] is True and auth['economic_attempts']==1 and auth['post2024_access'] is False
    assert auth['source_sha256']==digest(Path(__file__))
    assert digest(ORIGINAL)==ORIGINAL_SHA and digest(Path(parent.__file__))==PARENT_SOURCE_SHA and digest(PARENT_MF)==PARENT_PIN
    inherited=parent.read(ORIGINAL)
    for path,pin in inherited['files_sha256'].items():
        if digest(Path(path))!=pin:raise ValueError(f'Parent source changed: {path}')
    mf=SCALE/'manifest.json';desc=parent.read(mf)
    assert digest(mf)==auth['scale_manifest_sha256'] and desc['passed'] and desc['parent_manifest_sha256']==PARENT_PIN
    assert desc['addendum_sha256']==digest(ADD)==auth['risk_addendum_sha256']
    scales=SCALE/'scales.csv'
    assert digest(scales)==desc['scales_sha256']==desc['files_sha256']['scales.csv']
    pins={str(p):digest(p) for p in [Path(__file__),Path(parent.__file__),ORIGINAL,PARENT_MF,ADD,AUTH,
        mf,scales,OUT/'protocol.json']}
    return dict(development_only=True,execution_sha256=digest(AUTH),economic_attempts_permitted=1,
                original_inputs_sha256=ORIGINAL_SHA,source_scale_manifest_sha256=digest(mf),
                files_sha256=pins,inherited_files_sha256=inherited['files_sha256'])


def install_scales(frame,contexts):
    if len(frame)!=len(contexts) or set(frame.trade_date)!=set(contexts) or frame.trade_date.duplicated().any():
        raise ValueError('Missing or duplicate scale decisions')
    for row in frame.itertuples(index=False):
        day=row.trade_date
        stamp,ctx,scores,flags=contexts[day]
        if row.source_arm!='N1' or row.variant!=OWN or row.risk_date!=stamp or not stamp<day:
            raise ValueError('Unexpected source or risk date')
        if row.common_k!=ctx.k:
            raise ValueError('Common scale differs from archived mean control')
        ks=np.asarray([row.common_k,row.slow_own,row.fast_own20],float)
        if not np.isfinite(ks).all() or (ks<=0).any() or row.effective_k!=max(ks):
            raise ValueError('Invalid absolute covariance multiplier')
        for name,cutoff in [('slow_last_label_end',stamp),('fast_last_label_day',stamp),('slow_last_known',day),('fast_last_known',day)]:
            value=getattr(row,name)
            if pd.notna(value) and value and not value<cutoff:raise ValueError('Unmature scale label')
        contexts[day]=(stamp,replace(ctx,k=row.effective_k),
            {parent.HORIZON:scores[parent.HORIZON],OWN:scores['N1']},{OWN:flags['N1']})


def configure():
    if parent.PRIVATE==PRIVATE or parent.STATE:raise RuntimeError('Fresh process required')
    parent.contexts()
    parent.PRIVATE=PRIVATE
    scales=pd.read_csv(SCALE/'scales.csv',float_precision='round_trip')
    install_scales(scales,parent.STATE['decisions'])
    days=parent.STATE['calendar']
    parent.STATE['year_ends']={y:max(d for d in days if d.startswith(y)) for y in sorted(set(d[:4] for d in days))}


def run():
    inputs=source_lock()
    assert inputs==parent.read(OUT/'inputs.json')
    parent.write(OUT/'attempt.json',dict(attempt=1,inputs_sha256=digest(OUT/'inputs.json'),execution_sha256=digest(AUTH)))
    try:
        PRIVATE.mkdir(exist_ok=False)
        configure()
        with threadpool_limits(limits=1),mp.get_context('fork').Pool(3) as pool:
            assert pool.map(parent.account,ARMS,chunksize=1)==ARMS
        def collect(label):
            return pd.concat([pd.read_parquet(PRIVATE/'workers'/(arm+'_'+label+'.parquet')) for arm in ARMS],ignore_index=True)
        daily=collect('daily');decisions=collect('decisions')
        frames=[];risk=[];passive=daily[daily.strategy.eq(parent.PASSIVE)]
        for arm in ARMS:
            g=daily[daily.strategy.eq(arm)].copy()
            active=attribution(g,passive)
            rr=active[['net_active']].copy()
            for n in [20,252]:
                rr[f'trailing{n}_tracking_error']=rr.net_active.rolling(n).std(ddof=1)*np.sqrt(252)
            rr['strategy']=arm;risk.append(rr.reset_index())
            frames.append(g.merge(active.reset_index(),on='trade_date',validate='one_to_one'))
        pd.concat(frames).sort_values(['trade_date','strategy']).to_csv(OUT/'daily.csv',index=False)
        decisions.sort_values(['trade_date','strategy']).to_csv(OUT/'decisions.csv',index=False)
        pd.concat(risk).to_csv(OUT/'realized_rolling_risk.csv',index=False)
        parts={str(p.relative_to(PRIVATE)):digest(p) for p in sorted((PRIVATE/'plans').rglob('*.parquet'))}
        assert len(parts)==15 and source_lock()==inputs
        shutil.copyfile(SCALE/'scales.csv',OUT/'risk_scales.csv')
        assert digest(OUT/'risk_scales.csv')==digest(SCALE/'scales.csv')
        parent.write(OUT/'summary.json',dict(passed=True,development_only=True,days=1212,decisions_per_account=257,arms=ARMS,
            optimized_decisions=257,controls_exact_numeric_cells=1212*2*18,private_parts_sha256=parts,
            status_counts=decisions.groupby(['strategy','status']).size().unstack(fill_value=0).to_dict('index')))
        parent.write(OUT/'manifest.json',dict(passed=True,development_only=True,inputs_sha256=digest(OUT/'inputs.json'),
            files_sha256={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()}))
    except BaseException:
        with (OUT/'failure.log').open('x') as f:traceback.print_exc(file=f)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','lock','run']:group.add_argument('--'+mode,action='store_true')
    args=parser.parse_args()
    if args.prepare:parent.write(OUT/'protocol.json',protocol())
    elif args.lock:parent.write(OUT/'inputs.json',source_lock())
    else:run()
