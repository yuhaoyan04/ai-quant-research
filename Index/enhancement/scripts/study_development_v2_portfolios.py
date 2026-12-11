"""Registered 2020–2024 funded multi-account research, with a single economic attempt."""
import argparse
import json
import multiprocessing as mp
import pickle
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from development_v2_execution import Decision, attribution, target
from final_reserved_account import Account, step
from final_reserved_inputs import ANALYSIS, DATA, Market, digest
import index_build.execution_costs as costs
import research_csi1000_optimizer as limits

SCRIPT=Path(__file__).resolve().parent
PREFIX='csi1000-research-v2-'
SUFFIX='-20261211-v1'
def package(part):
    return PREFIX+part+SUFFIX

OUT=ANALYSIS/package('portfolios')
PRIVATE=DATA/OUT.name
CONFIG=ANALYSIS/package('protocol')
REGISTRY=CONFIG/'registry.json'
ADDENDUM=CONFIG/'calibration-addendum.json'
AUTH=CONFIG/'execution.json'
REG_PIN='aa4ace494a868844e66aeec23c29b3ccf1ae18174446c1fe433ec769a1e3b1d0'
ADD_PIN='9b3e294055a11b5e273a4e1dbec31af331d48cb91a46dafa274abd7a435e81e6'
OLD='csi1000-consensus-portfolios-20261211-v1'
MEAN='hgb_mean_fast20'
PASSIVE='passive_weekly'
HORIZON='old_mean_horizon5'
MF={'signals':package('signals'),'calibration':package('calibration'),'signal_audit':package('signals-audit'),
    'old':OLD,'quote':'causal-adjusted-quotes-20261210-v1','basket':'csi1000-adjusted-baseline-20261210-v7',
    'risk':'fresh-adjusted-risk-20261210-v5','shape':'csi1000-alpha-shapes-20261211-v1'}
STATE={}


def read(path):
    return json.loads(path.read_text())


def write(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.write('\n')


def design():
    assert digest(REGISTRY)==REG_PIN and digest(ADDENDUM)==ADD_PIN
    econ=read(REGISTRY)['economic_replay']
    arms=econ['controls']+econ['new_accounts']+read(ADDENDUM)['extra_signals']
    assert len(set(arms))==len(arms)==12 and econ['controls']==[PASSIVE,MEAN]
    return dict(arms=arms,registry_sha256=REG_PIN,addendum_sha256=ADD_PIN,
        first=econ['first'],last=econ['last'],capital_cny=econ['capital_cny'],workers=4,
        signed_alpha_source='Old C1 retains heuristic units. Native forecasts target clipped/date-centered or residual five-session decimal returns.',
        risk='Common frozen mean20 k on each date, one-time cost, five-session soft covariance for new arms and original annual hard TE budget.',
        post2024_access=False)


def lock():
    spec=design();auth=read(AUTH)
    assert read(OUT/'protocol.json')==spec
    assert auth['authorized'] is True and auth['economic_attempts']==1
    for key in ['arms','workers','registry_sha256','addendum_sha256']:
        assert auth[key]==spec[key]
    src=[Path(__file__).resolve(),SCRIPT/'development_v2_execution.py']
    assert auth['source_pins']=={p.name:digest(p) for p in src}
    src+= [SCRIPT/(s+'.py') for s in ['guarded_impact_optimizer','final_reserved_inputs','final_reserved_account','study_adjusted_weekly','consensus_impact_optimizer']]
    src += [Path(costs.__file__),Path(limits.__file__)]
    paths=[*src,REGISTRY,ADDENDUM,AUTH,OUT/'protocol.json']
    m={key:ANALYSIS/pkg/'manifest.json' for key,pkg in MF.items()}
    # The original independent checker failure is preserved if superseded by a
    # separately named, explicitly authorized technical audit.
    audit_package=auth.get('signal_audit_package',MF['signal_audit'])
    if not audit_package.startswith('csi1000-research-v2-signals-audit-20261211-v') or not audit_package.split('-v')[-1].isdigit():
        raise ValueError('Unexpected signal audit package')
    m['signal_audit']=ANALYSIS/audit_package/'manifest.json'
    for key in ['signals','calibration','signal_audit']:
        assert digest(m[key])==auth['manifest_pins'][key]
    assert digest(m['old'])=='d270a748f0b0f078e086b2581fb4b0b3a2032c26b6054251e063c6cc0dcfb53a'
    audit=read(m['signal_audit'])
    assert audit['passed'] and audit['study_manifest_sha256']==digest(m['signals'])
    assert read(m['signals'])['registry_sha256']==REG_PIN and read(m['signals'])['passed']
    assert read(m['calibration'])['passed'] and read(m['calibration'])['addendum_sha256']==ADD_PIN
    assert read(m['calibration'])['parent_manifest_sha256']==digest(m['signals'])
    paths.extend(m.values())
    old=ANALYSIS/OLD;meta=read(old/'summary.json')
    def bound(path,pin):
        if digest(path)!=pin:raise ValueError(f'Unbound {path}')
        paths.append(path)
    for name in ['summary.json','daily.csv','decisions.csv']:
        bound(old/name,read(m['old'])['files_sha256'][name])
    for name,pin in meta['private_parts_sha256'].items():
        if name.split('/')[1] in [PASSIVE,MEAN]:bound(DATA/OLD/name,pin)
    for key in ['signals','calibration']:
        bound(DATA/MF[key]/'scores.parquet',read(m[key])['private_files_sha256']['scores.parquet'])
    payloads=[DATA/MF['quote']/'manifest.json',DATA/MF['shape']/'scores.parquet',
              DATA/MF['risk']/'risk_contexts.pkl',DATA/MF['basket']/'weekly_benchmark.parquet']
    payloads.extend(DATA/MF['quote']/f'year={year}/data.parquet' for year in range(2019,2025))
    for path in payloads:
        bound(path,meta['input_sha256'][str(path.resolve())])
    return dict(source_pins={p.name:digest(p) for p in src},files_sha256={str(p):digest(p) for p in paths},
                economic_attempts_permitted=1,execution_sha256=digest(AUTH),development_only=True)


def contexts():
    basket=pd.read_parquet(DATA/MF['basket']/'weekly_benchmark.parquet')
    ids=pd.Index(sorted(basket.security_id.unique()))
    baskets={day:g.set_index('security_id',verify_integrity=True).benchmark_weight.sort_index() for day,g in basket.groupby('trade_date')}
    market=Market(DATA/MF['quote'],ids,range(2019,2025))
    calendar=market.calendar[market.calendar>='2020-01-02']
    assert len(calendar)==1212 and calendar[-1]=='2024-12-31' and len(baskets)==257 and calendar[0] in baskets
    with (DATA/MF['risk']/'risk_contexts.pkl').open('rb') as f:risk=pickle.load(f)
    dec=pd.read_csv(ANALYSIS/OLD/'decisions.csv',float_precision='round_trip').set_index(['trade_date','strategy'],verify_integrity=True)
    controls={}
    for arm in [MEAN,PASSIVE]:
        parts=[pd.read_parquet(DATA/OLD/f'plans/{arm}/{y}/data.parquet',columns=['trade_date','security_id','target_weight']) for y in range(2020,2025)]
        controls[arm]={day:g.set_index('security_id',verify_integrity=True).target_weight.reindex(ids,fill_value=0).to_numpy() for day,g in pd.concat(parts).groupby('trade_date')}
        assert set(controls[arm])==set(baskets)
    cols=['trade_date','security_id']
    shape=pd.read_parquet(DATA/MF['shape']/'scores.parquet',columns=cols+['signal_date','alpha_hgb_cardinal','alpha_hgb_blend_cubic'])
    shape[HORIZON]=(shape.alpha_hgb_cardinal+shape.alpha_hgb_blend_cubic)*.5
    native=list(read(REGISTRY)['candidates'])
    extra=read(ADDENDUM)['extra_signals']
    def signals(key,arms):
        return pd.read_parquet(DATA/MF[key]/'scores.parquet',columns=cols+['feature_date','model_fit_date']+
            [prefix+a for a in arms for prefix in ['alpha_','fallback_']]+(['training_label_known_max'] if key=='signals' else []))
    scores=signals('signals',native)
    assert scores.training_label_known_max.lt(scores.model_fit_date).all()
    scores=scores.merge(signals('calibration',extra),on=cols+['feature_date','model_fit_date'],validate='one_to_one')
    scores=scores.merge(shape[cols+['signal_date',HORIZON]],on=cols,validate='one_to_one')
    assert len(scores)==257000 and scores.model_fit_date.eq(scores.trade_date.str[:4]+'-01-01').all() and scores.model_fit_date.lt(scores.trade_date).all()
    projected={day:g.set_index('security_id',verify_integrity=True) for day,g in scores.groupby('trade_date')}
    decisions={};opens={}
    for day in calendar:
        op=market.opening(day);opens[day]=op
        if day not in baskets:continue
        b=baskets[day];g=projected[day].reindex(b.index);stamp=market.calendar[market.calendar.get_loc(day)-1]
        assert len(b)==1000 and g.feature_date.eq(stamp).all() and g.signal_date.eq(stamp).all()
        assert str(risk[day]['risk_date'])[:10]==stamp and str(risk[day]['signal_date'])[:10]<stamp
        src=dec.loc[(day,MEAN)];k=src.effective_k
        assert k==max(src.cardinal_effective_k,src.blend_effective_k) and k>0
        adv,vol,cap,locked=market.execution(stamp,op[4])
        decision=Decision(b,risk[day],adv,vol,cap,locked,k)
        ss={HORIZON:g[HORIZON]}
        for arm in [*native,*extra]:
            a=g['alpha_'+arm];fallback=g['fallback_'+arm]
            assert fallback.notna().all() and np.isfinite(a).all() and (a.loc[fallback.astype(bool)]==0).all()
            ss[arm]=a
        assert np.isfinite(ss[HORIZON]).all()
        decisions[day]=(stamp,decision,ss,{arm:g['fallback_'+arm] for arm in [*native,*extra]})
    STATE.update(ids=ids,calendar=calendar,opens=opens,decisions=decisions,controls=controls,source=dec)


def account(arm):
    ids=STATE['ids'];a=Account(arm,np.zeros(len(ids)),1e9)
    ledger=[];decisions=[];parts=[];new=arm not in (MEAN,PASSIVE)
    for day in STATE['calendar']:
        inputs=None
        if day in STATE['decisions']:
            stamp,ctx,scores,fallbacks=STATE['decisions'][day];basket=ctx.basket
            ex=ctx.adv,ctx.volatility,ctx.capacity,ctx.locked
            source=STATE['source'].loc[(day,MEAN if new else arm)]
            if new:
                w,status,proof,alpha,k=target(a,ids,ctx,day,scores[arm],'D' if arm==HORIZON else 'B')
            else:
                w=STATE['controls'][arm][day]
                status='archived_'+str(source.status)
                proof={'expected_cost':source.guarded_expected_cost}
                k=float(source.effective_k)
                alpha=(scores[HORIZON].reindex(ids,fill_value=0).to_numpy() if arm==MEAN else np.zeros(len(ids)))
            inputs=(w,status,proof,alpha,ex,ctx.risk,k,float(source.slow_k),stamp)
        row,decision,plan,_=step(a,ids,day,STATE['opens'][day],basket,inputs)
        ledger.append(row)
        if decision is not None:
            decision['execution_mode']='optimized' if new else 'archived_target_replay'
            decision['target_alpha']=float(plan.expected_alpha@(plan.target_weight-plan.benchmark_weight))
            decision['postfill_alpha']=float(plan.expected_alpha@(plan.postfill_weight-plan.benchmark_open_weight))
            decision['expected_trade_cost_fraction']=decision['guarded_expected_cost']
            decision['filled_cost_fraction']=row['cost_fraction']
            decision['score_units']='expected_simple_return_5_sessions' if arm in fallbacks else ('legacy_scaled_score' if arm!=PASSIVE else 'none')
            decision['fallback_members']=int(fallbacks[arm].sum()) if arm in fallbacks else 0
            decision['objective_covariance_sessions']=5 if new else 1
            decisions.append(decision)
            if arm in fallbacks:
                plan['fallback']=fallbacks[arm].reindex(plan.security_id,fill_value=False).to_numpy()
            else:plan['fallback']=False
            parts.append(plan)
        if day==STATE['year_ends'][day[:4]]:
            path=PRIVATE/'plans'/arm/day[:4]/'data.parquet';path.parent.mkdir(parents=True,exist_ok=True)
            pd.concat(parts,ignore_index=True).to_parquet(path,index=False,compression='zstd')
            parts=[]
    d=pd.DataFrame(ledger);q=pd.DataFrame(decisions)
    assert len(d)==1212 and len(q)==257 and not parts
    if not new:
        parent=pd.read_csv(ANALYSIS/OLD/'daily.csv',float_precision='round_trip')
        parent=parent[parent.strategy.eq(arm)].reset_index(drop=True)
        pd.testing.assert_frame_equal(d[parent.columns],parent,check_exact=True)
    work=PRIVATE/'workers';work.mkdir(exist_ok=True)
    d.to_parquet(work/(arm+'_daily.parquet'),index=False)
    q.to_parquet(work/(arm+'_decisions.parquet'),index=False)
    return arm


def run():
    inputs=lock();assert inputs==read(OUT/'inputs.json')
    write(OUT/'attempt.json',dict(inputs_sha256=digest(OUT/'inputs.json'),execution_sha256=digest(AUTH),attempt=1))
    try:
        PRIVATE.mkdir(exist_ok=False)
        contexts()
        days=STATE['calendar']
        STATE['year_ends']={year:max(d for d in days if d.startswith(year)) for year in sorted(set(d[:4] for d in days))}
        arms=design()['arms']
        with threadpool_limits(limits=1),mp.get_context('fork').Pool(processes=4) as pool:
            completed=pool.map(account,arms,chunksize=1)
        assert completed==arms
        def collect(suffix):
            return pd.concat([pd.read_parquet(PRIVATE/'workers'/(arm+'_'+suffix+'.parquet')) for arm in arms],ignore_index=True)
        daily=collect('daily');decs=collect('decisions')
        frames=[];rolling=[];passive=daily[daily.strategy.eq(PASSIVE)]
        for arm in arms:
            g=daily[daily.strategy.eq(arm)].copy()
            active=attribution(g,passive)
            rr=active[['net_active']].copy()
            for span in (20,252):
                rr[f'trailing{span}_tracking_error']=rr.net_active.rolling(span).std(ddof=1)*np.sqrt(252)
            rr['strategy']=arm;rolling.append(rr.reset_index())
            frames.append(g.merge(active.reset_index(),on='trade_date',validate='one_to_one'))
        pd.concat(frames,ignore_index=True).sort_values(['trade_date','strategy']).to_csv(OUT/'daily.csv',index=False)
        decs.sort_values(['trade_date','strategy']).to_csv(OUT/'decisions.csv',index=False)
        pd.concat(rolling,ignore_index=True).to_csv(OUT/'realized_rolling_risk.csv',index=False)
        parts={str(p.relative_to(PRIVATE)):digest(p) for p in sorted((PRIVATE/'plans').rglob('*.parquet'))}
        assert len(parts)==len(arms)*5 and lock()==inputs
        write(OUT/'summary.json',dict(development_only=True,passed=True,days=1212,decisions_per_account=257,arms=arms,
            optimized_decisions=int(len(decs)-514),controls_exact_numeric_cells=1212*2*18,
            private_parts_sha256=parts,status_counts=decs.groupby(['strategy','status']).size().unstack(fill_value=0).to_dict('index')))
        write(OUT/'manifest.json',dict(passed=True,development_only=True,inputs_sha256=digest(OUT/'inputs.json'),
            files_sha256={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file()}))
    except BaseException:
        with (OUT/'failure.log').open('x') as f:traceback.print_exc(file=f)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    for command in ['prepare','lock','run']:group.add_argument('--'+command,action='store_true')
    args=parser.parse_args()
    if args.prepare:write(OUT/'protocol.json',design())
    elif args.lock:write(OUT/'inputs.json',lock())
    else:run()
