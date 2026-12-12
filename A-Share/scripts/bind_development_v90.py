"""V90 binding: frozen prices/forecasts plus appended actual payment calendars.

Setup copied from the audited V88 binding with an explicit development scope,
read-only source S and a separate destination B. Execution engine is unchanged.
"""
import json,re,shutil
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.portfolio_development_v89 import development_scope
from quant_research.close1d_baselines import daily_slices
from quant_research.listing_status import read_listing_notices,restrictions_at
from build_entitlement_registry_v56 import load_registry
from build_rights_registry_v56 import load_rights
from authorized_share_exchanges_v66 import load_exchanges
from quant_research.short_entitlements import BorrowableExchange
import replay_final_evaluation_engine_v88 as physical
import strategy_signals_v63 as risk
B=ROOT/'data/processed/a_share_development_v90'
S=ROOT/'data/processed/a_share_final_evaluation_v88'
OLD=ROOT/'data/processed/a_share_final_holdout_v66'
CONFIG=ROOT/'config/development_v89.yaml'
C={};PRED={}

def setup():
    development_scope(CONFIG,'2025-01-02','2026-11-25');m=json.loads((S/'inputs/manifest.json').read_text());keys=pd.read_parquet(S/'inputs/keys.parquet')
    rank=np.load(S/'inputs/rank.npy',mmap_mode='r');C.update(keys=keys,names=m['risk_columns'],x=dict(raw=np.load(S/'inputs/raw61.npy',mmap_mode='r'),rank=rank[:,:61]))
    for label in ['close5d','open5d']:PRED[label]=np.load(S/f'predictions/{label}.npy',mmap_mode='r')
    frame=pd.read_parquet(S/'market.parquet')
    for col in ['trade_date','first_trade_date','available_date']:frame[col]=pd.to_datetime(frame[col]).dt.date
    fields=['security_id','instrument_id','trade_date','pre_close','open','close','is_st','first_trade_date','qfq_status','qfq_history_multiplier',
        'decision_quote','low','high','shares','amount','quote_valid','trades_valid','prefix_zero','sigma','adv']
    markets={clock:{d:{r.security_id:r for r in g[fields].itertuples(index=False)} for d,g in f.groupby('trade_date',sort=True)} for clock,f in frame.groupby('clock')}
    days=sorted(markets['close']);require(str(days[0])=='2025-01-02' and str(days[-1])=='2026-11-25' and len(days)==459,'Unexpected data extent')
    calendar=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet');cal=sorted(pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq('1'),'cal_date']).dt.date)
    require(days==[d for d in cal if days[0]<=d<=days[-1]],'Missing evaluation session')
    notices=read_listing_notices(OLD/'sources/notices/listing_notices.csv',days[-1])
    close=frame.loc[frame.clock.eq('close')];approved={d:set(g.security_id) for d,g in close.loc[close.qfq_status.eq('linked')&close.qfq_history_multiplier.sub(1).abs().gt(1e-10)].groupby('trade_date')}
    slices={pd.Timestamp(keys.trade_date.iloc[s.start]).date():s for s in daily_slices(keys.trade_date.to_numpy())}
    physical.CTX.clear();physical.CTX.update(markets=markets,days=days,restrictions={d:restrictions_at(notices,d) for d in days},approved=approved,
        official_open={(r.trade_date,r.security_id):float(r.open) for r in close.itertuples() if np.isfinite(r.open) and r.open>0},
        ordinals={d:i for i,d in enumerate(cal)},slices=slices,previous=dict(zip(days[1:],days[:-1])))
    dest=B/'physical';inputs=dest/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    old_snapshot=Path(json.loads((OLD/'active_snapshot.json').read_text())['path'])
    old_contract=json.loads((OLD/'delivery_release.json').read_text())['files']
    for name in ['distributions_working.parquet','rights_working.parquet','restructuring_reviews.parquet','calendar_review_queue.csv','share_exchanges.json','closure_notices.csv']:
        source=old_snapshot/'inputs'/name;target=inputs/name
        expected=old_contract[str(source.relative_to(ROOT))]
        if name in ['distributions_working.parquet','calendar_review_queue.csv']:
            source=ROOT/'data/processed/a_share_development_v89/calendar_inputs'/name
            manifest=json.loads((source.parent/'manifest.json').read_text())
            expected=manifest['new_registry_sha256' if name.startswith('distributions') else 'pending_sha256']
        require(sha256(source)==expected,'Calendar source contract changed')
        if not target.exists():shutil.copyfile(source,target)
        require(sha256(source)==sha256(target),'Registry copy differs')
    distributions=load_registry(inputs/'distributions_working.parquet');rights=load_rights(inputs/'rights_working.parquet');by_ex=defaultdict(list)
    for e in distributions:by_ex[e.ex_date].append(e)
    exchanges=tuple(BorrowableExchange(**e.__dict__) for e in load_exchanges(inputs/'share_exchanges.json'))
    zero=pd.read_parquet(inputs/'restructuring_reviews.parquet');zero_keys=set(zip(pd.to_datetime(zero.ex_date).dt.date,zero.security_id))
    pending_R=defaultdict(set)
    for r in pd.read_csv(inputs/'calendar_review_queue.csv').itertuples():
        if r.reason=='restructuring_requires_actual_original_holder_allocation' and r.cash_component_present==False and ((zero.instrument_id.eq(r.code))&(zero.ex_date.eq(r.ex_date))).any():continue
        for d in re.findall(r'\d{4}-\d{2}-\d{2}',str(r.record_dates)):pending_R[pd.Timestamp(d).date()].add(r.code)
    expected={}
    for r in pd.read_parquet(OLD/'daily_final/dated_action_proofs.parquet').itertuples():expected[pd.Timestamp(r.trade_date).date(),r.instrument_id]={pd.Timestamp(x).date() for x in r.effective_dates.split(',')}
    physical.CTX.update(physical_distributions=distributions,physical_rights=rights,physical_by_ex=by_ex,physical_zero=zero_keys,physical_pending_R=pending_R,
        physical_expected_dates=expected,physical_proved_dates={(e.ex_date,e.security_id) for e in distributions}|{(e.ex_date,e.security_id) for e in rights}|zero_keys,
        rights_ex_references={(e.ex_date,e.security_id):float(markets['close'][e.ex_date][e.security_id].pre_close) for e in rights},
        share_exchanges=exchanges,exchange_references={(e.ex_date,e.target_id):float(markets['close'][e.ex_date][e.target_id].pre_close) for e in exchanges})
    risk.context=lambda:C;risk.DAY_CACHE.clear()
    bm=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',filters=[('instrument_id','=','sh.000300'),('trade_date','>=','2024-01-01'),('trade_date','<=','2026-11-25')]).sort_values('trade_date')
    sigma=(bm.close/bm.pre_close-1).rolling(60,min_periods=60).std();risk.MARKET_SIGMA={pd.Timestamp(d).date():float(v) for d,v in zip(bm.trade_date,sigma) if np.isfinite(v)}
    from replay_strategy_v63 import observed_bar,band
    physical.observed_bar=observed_bar;physical.band=band;physical.predictions_for=None;physical.portfolio_weights=None;physical.P=dest;physical.BASE=B
    paths=[*inputs.iterdir(),S/'market.parquet',S/'inputs/manifest.json',S/'inputs/keys.parquet',S/'inputs/raw61.npy',S/'inputs/rank.npy',
        CONFIG,ROOT/'config/final_evaluation_fees_v88.yaml',S/'preregistration.json',S/'execution_adaptation.json']
    paths += [ROOT/'data/processed/a_share_development_v89/calendar_inputs/manifest.json']
    paths += [B/'plan.json',B/'calibration.json',B/'returns.npy',B/'return_index.json',B/'market_returns.npy',B/'preparation_acceptance.json']
    paths += list((S/'predictions').iterdir())+[S/'fits'/l/'receipt.json' for l in ['close5d','open5d']]
    paths += [OLD/'daily_final/dated_action_proofs.parquet',OLD/'daily_final/manifest.json',OLD/'windows/manifest.json',
        OLD/'sources/notices/listing_notices.csv',OLD/'delivery_release.json',old_snapshot/'snapshot.json',
        ROOT/'data/a_share_full/calendar.parquet',ROOT/'data/a_share_full/benchmark_indices.parquet']
    freeze_plan(dest/'snapshot.json',dict(inputs={str(p.relative_to(ROOT)):sha256(p) for p in paths if p.is_file()},
        implementation={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),Path(physical.__file__),ROOT/'scripts/contract_short_account_v63.py',ROOT/'src/quant_research/convex_risk_weights.py']},
        protocol_sha256=sha256(CONFIG),holdout_accessed=True,model_selection_enabled=True,pristine_independent_validation=False))
    print('Authorized current-strategy ledger ready',len(days),'sessions',flush=True)
