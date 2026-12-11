"""Separate development-only prior supplement; reuses the frozen account worker in this process."""
import argparse
import multiprocessing as mp
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import study_development_v2_portfolios as parent
from development_v2_execution import attribution
from final_reserved_inputs import ANALYSIS, DATA, digest

NAME=parent.package('prior-portfolios')
OUT, PRIVATE=ANALYSIS/NAME,DATA/NAME
CONFIG=parent.CONFIG
AUTH=CONFIG/'prior-execution.json'
ORIGINAL=ANALYSIS/parent.package('portfolios')/'inputs.json'
ORIGINAL_SHA='7b486fa0d6f7b29deb5b95ef43b5660efa53699a0b0c10d193893d3862e6fadc'
PARENT_SOURCE_SHA='142289a499e8c089020ae83b0b0e06f9d6025a453b46a74531f4e339e3496e17'
NEW=['N9','N10','N11']
ARMS=[parent.PASSIVE,parent.MEAN,*NEW]


def protocol():
    return dict(arms=ARMS,workers=3,first='2020-01-02',last='2024-12-31',capital_cny=10**9,
                original_inputs_sha256=ORIGINAL_SHA,source_parent_sha256=PARENT_SOURCE_SHA,
                post2024_access=False,reference='Both archived d270 controls replayed independently from cash.',
                mechanism='Same five-session objective, single trading cost, original hard annual TE, inherited common historical mean20 multiplier.',
                isolation='Separate output, authorization, economic attempt, positions, and process from the original twelve accounts.')


def source_lock():
    spec=protocol()
    assert parent.read(OUT/'protocol.json')==spec
    auth=parent.read(AUTH)
    for k in ['arms','workers','original_inputs_sha256']:
        assert auth[k]==spec[k]
    assert auth['authorized'] is True and auth['economic_attempts']==1
    assert auth['source_sha256']==digest(Path(__file__))
    assert digest(ORIGINAL)==ORIGINAL_SHA and digest(Path(parent.__file__))==PARENT_SOURCE_SHA
    inherited=parent.read(ORIGINAL)
    for p,h in inherited['files_sha256'].items():
        if digest(Path(p))!=h:raise ValueError(f'Parent source changed: {p}')
    pins={str(p):digest(p) for p in [Path(__file__),Path(parent.__file__),AUTH,ORIGINAL,OUT/'protocol.json']}
    def bind_public(filename,pin):
        if Path(filename).name!=filename or not filename.endswith('.json'):raise ValueError('Unexpected protocol filename')
        f=CONFIG/filename
        assert digest(f)==pin
        pins[str(f)]=pin
    bind_public(auth['prior_addendum_name'],auth['prior_addendum_sha256'])
    pkg=auth['prior_signal_package']
    if not pkg.startswith('csi1000-research-v2-') or Path(pkg).name!=pkg or 'prior' not in pkg:
        raise ValueError('Unexpected prior signal package')
    add=parent.read(CONFIG/auth['prior_addendum_name'])
    assert add['signal_package']==pkg and add['signals']==NEW and add['registry_sha256']==parent.REG_PIN
    mf=ANALYSIS/pkg/'manifest.json'
    assert digest(mf)==auth['prior_signal_manifest_sha256']
    desc=parent.read(mf);assert desc['passed'] and desc['addendum_sha256']==auth['prior_addendum_sha256']
    assert desc['parent_manifest_sha256']==digest(ANALYSIS/parent.MF['signals']/'manifest.json')
    path=DATA/pkg/'scores.parquet';assert digest(path)==desc['private_files_sha256']['scores.parquet']
    pins.update({str(mf):digest(mf),str(path):digest(path)})
    return dict(development_only=True,execution_sha256=digest(AUTH),economic_attempts_permitted=1,
                original_inputs_sha256=ORIGINAL_SHA,prior_signal_package=pkg,files_sha256=pins,
                inherited_files_sha256=inherited['files_sha256'])


def install_scores(frame,contexts):
    if len(frame)!=257000 or frame.duplicated(['trade_date','security_id']).any():
        raise ValueError('Expected unique 257x1000 signed prior score rows')
    if not frame.model_fit_date.eq(frame.trade_date.str[:4]+'-01-01').all() or not frame.model_fit_date.lt(frame.trade_date).all():
        raise ValueError('Invalid annual fit clock')
    for col in ['training_label_known_max']+['training_label_known_max_'+a for a in NEW]:
        if not frame[col].notna().all() or not frame[col].lt(frame.model_fit_date).all():
            raise ValueError('Unmature training target in prior score package')
    if set(frame.trade_date)!=set(contexts):
        raise ValueError('Unmatched historical decision dates')
    for day,g in frame.groupby('trade_date'):
        stamp,ctx,existing,_=contexts[day]
        g=g.set_index('security_id',verify_integrity=True)
        if not g.index.sort_values().equals(ctx.basket.index) or not g.feature_date.eq(stamp).all():
            raise ValueError('Prior cutoff or benchmark mismatch')
        g=g.reindex(ctx.basket.index)
        signals={parent.HORIZON:existing[parent.HORIZON]}
        fallbacks={}
        for arm in NEW:
            alpha=g['alpha_'+arm];fallback=g['fallback_'+arm]
            if not np.isfinite(alpha).all() or fallback.isna().any() or not pd.api.types.is_bool_dtype(fallback):
                raise ValueError('Invalid source alpha or fallback metadata')
            if (alpha[fallback]!=0).any():raise ValueError('Missing forecast must use neutral return')
            signals[arm]=alpha;fallbacks[arm]=fallback
        contexts[day]=(stamp,ctx,signals,fallbacks)


def configure(inputs):
    if parent.PRIVATE==PRIVATE or parent.STATE:raise RuntimeError('Run in a fresh process only')
    # Parent market preflight is read-only. Its worker resolves this new directory
    # only in this interpreter and its fork children.
    parent.contexts()
    parent.PRIVATE=PRIVATE
    path=DATA/inputs['prior_signal_package']/'scores.parquet'
    fields=['trade_date','security_id','feature_date','model_fit_date','training_label_known_max']+[s+a for a in NEW for s in ['alpha_','fallback_','training_label_known_max_']]
    install_scores(pd.read_parquet(path,columns=fields),parent.STATE['decisions'])
    days=parent.STATE['calendar']
    parent.STATE['year_ends']={y:max(d for d in days if d.startswith(y)) for y in sorted(set(d[:4] for d in days))}


def run():
    inputs=source_lock()
    assert inputs==parent.read(OUT/'inputs.json')
    parent.write(OUT/'attempt.json',dict(attempt=1,inputs_sha256=digest(OUT/'inputs.json'),execution_sha256=digest(AUTH)))
    try:
        PRIVATE.mkdir(exist_ok=False)
        configure(inputs)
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
        assert len(parts)==25 and source_lock()==inputs
        parent.write(OUT/'summary.json',dict(passed=True,development_only=True,days=1212,decisions_per_account=257,arms=ARMS,
            optimized_decisions=771,controls_exact_numeric_cells=1212*2*18,private_parts_sha256=parts,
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
