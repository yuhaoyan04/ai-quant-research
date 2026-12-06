"""Bind authorized heldout inputs to frozen risk, matching and financing rules."""
from collections import defaultdict
from datetime import date
import json,re,shutil
from pathlib import Path
import numpy as np,pandas as pd
import replay_final_holdout_engine_v66 as physical
import strategy_signals_v63 as risk_signals
import borrow_capacity_v64 as capacity
from long_leg_risk_v65 import portfolio_weights
from build_entitlement_registry_v56 import load_registry
from build_rights_registry_v56 import load_rights
from authorized_share_exchanges_v66 import load_exchanges
from quant_research.short_entitlements import BorrowableExchange
from quant_research.ingest import ROOT
from quant_research.listing_status import read_listing_notices,restrictions_at
from quant_research.research_review import digest,freeze_plan
from quant_research.holdout_authorization import evaluation_scope
from fit_rich_factor_study import write_json

P=ROOT/'data/processed/a_share_final_holdout_v66'
CONFIG=ROOT/'config/final_holdout_v66.yaml'
CONTEXT={};FORECASTS={}


def heldout_context():return CONTEXT


def predictions_for(spec):
    capacity.set_spec(spec)
    label=spec['label'];out={};keys=CONTEXT['keys']
    if label not in FORECASTS:FORECASTS[label]=np.load(P/'final_evaluation/predictions'/f'{label}__forest_rank.npy',mmap_mode='r')
    for day,sl in physical.CTX['slices'].items():
        score=np.asarray(FORECASTS[label][sl],float);names=keys.security_id.iloc[sl].to_numpy()
        if spec['direction']=='long':
            f=risk_signals.features(day);col=lambda n:f['rank'][:,f['names'].index(n)]
            q=np.mean([col(n) for n in ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']],axis=0)
            v=np.mean([col(n) for n in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']],axis=0)
            score=.2*score+.25*q-.25*v-.30*col('market_beta_60d')
        assert np.isfinite(score).all();order=np.lexsort((names,-score));out[day]=[(names[i],float(score[i])) for i in order]
    return out


def setup(snapshot=None):
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25')
    if snapshot is None:snapshot=Path(json.loads((P/'active_snapshot.json').read_text())['path'])
    physical.P=Path(snapshot);physical.BASE=P
    s=json.loads((physical.P/'snapshot.json').read_text())
    for name,sha in s['implementation_sha256'].items():assert digest(ROOT/name)==sha,name
    for name,sha in s['input_files'].items():assert digest(ROOT/name)==sha,name
    m=json.loads((P/'final_evaluation/inputs/manifest.json').read_text());keys=pd.read_parquet(P/'final_evaluation/inputs/keys.parquet')
    CONTEXT.update(keys=keys,names=m['factor_columns'],x={kind:np.load(P/'final_evaluation/inputs'/f'{kind}.npy',mmap_mode='r') for kind in ['rank','raw']})
    frame=pd.read_parquet(P/'final_evaluation/market.parquet')
    frame.trade_date=pd.to_datetime(frame.trade_date).dt.date;frame.first_trade_date=pd.to_datetime(frame.first_trade_date).dt.date
    frame.available_date=pd.to_datetime(frame.available_date).dt.date
    fields=['security_id','instrument_id','trade_date','pre_close','open','close','is_st','first_trade_date','qfq_status','qfq_history_multiplier',
        'decision_quote','low','high','shares','amount','quote_valid','trades_valid','prefix_zero','sigma','adv']
    markets={clock:{d:{r.security_id:r for r in group[fields].itertuples(index=False)} for d,group in f.groupby('trade_date',sort=True)}
             for clock,f in frame.groupby('clock',sort=True)}
    days=sorted(markets['close']);assert days[0]==date(2025,1,2) and days[-1]==date(2026,11,25) and len(days)==459
    cal=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    cal=sorted(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date']).dt.date)
    assert days==[d for d in cal if date(2025,1,1)<=d<=date(2026,11,25)]
    from quant_research.close1d_baselines import daily_slices
    slices={pd.Timestamp(keys.trade_date.iloc[sl.start]).date():sl for sl in daily_slices(keys.trade_date.to_numpy())}
    notices=read_listing_notices(P/'sources/notices/listing_notices.csv',days[-1])
    close=frame.loc[frame.clock.eq('close')]
    approved={d:set(g.security_id) for d,g in close.loc[close.qfq_status.eq('linked')&close.qfq_history_multiplier.sub(1).abs().gt(1e-10)].groupby('trade_date')}
    official={(r.trade_date,r.security_id):float(r.open) for r in close.itertuples() if np.isfinite(r.open) and r.open>0}
    physical.CTX.clear();physical.CTX.update(markets=markets,days=days,restrictions={d:restrictions_at(notices,d) for d in days},
        approved=approved,official_open=official,ordinals={d:i for i,d in enumerate(cal)},slices=slices,previous=dict(zip(days[1:],days[:-1])))
    distributions=load_registry(physical.P/'inputs/distributions_working.parquet');rights=load_rights(physical.P/'inputs/rights_working.parquet')
    by_ex=defaultdict(list)
    for e in distributions:by_ex[e.ex_date].append(e)
    exchanges=tuple(BorrowableExchange(**e.__dict__) for e in load_exchanges(physical.P/'inputs/share_exchanges.json'))
    refs={}
    for e in exchanges:
        row=markets['close'][e.ex_date].get(e.target_id);assert row is not None and row.pre_close>0
        refs[e.ex_date,e.target_id]=float(row.pre_close)
    rights_refs={}
    for e in rights:
        row=markets['close'][e.ex_date].get(e.security_id);assert row is not None and row.pre_close>0
        rights_refs[e.ex_date,e.security_id]=float(row.pre_close)
    zero=pd.read_parquet(physical.P/'inputs/restructuring_reviews.parquet')
    zero_keys=set(zip(pd.to_datetime(zero.ex_date).dt.date,zero.security_id))
    pending_R=defaultdict(set)
    pending=pd.read_csv(physical.P/'inputs/calendar_review_queue.csv')
    for r in pending.itertuples():
        if (r.reason=='restructuring_requires_actual_original_holder_allocation' and
            r.cash_component_present==False and
            ((zero.instrument_id.eq(r.code))&(zero.ex_date.eq(r.ex_date))).any()):continue
        for d in re.findall(r'\d{4}-\d{2}-\d{2}',str(r.record_dates)):pending_R[date.fromisoformat(d)].add(r.code)
    expected={}
    for r in pd.read_parquet(P/'daily_final/dated_action_proofs.parquet').itertuples():
        expected[pd.Timestamp(r.trade_date).date(),r.instrument_id]={date.fromisoformat(x) for x in r.effective_dates.split(',')}
    proved={(e.ex_date,e.security_id) for e in distributions}|{(e.ex_date,e.security_id) for e in rights}|zero_keys
    physical.CTX.update(physical_distributions=distributions,physical_rights=rights,physical_by_ex=by_ex,physical_zero=zero_keys,
        physical_pending_R=pending_R,physical_expected_dates=expected,physical_proved_dates=proved,
        rights_ex_references=rights_refs,share_exchanges=exchanges,exchange_references=refs)
    risk_signals.context=heldout_context;risk_signals.DAY_CACHE.clear()
    b=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','close','pre_close'],
        filters=[('instrument_id','=','sh.000300'),('trade_date','>=','2024-01-01'),('trade_date','<=','2026-11-25')]).sort_values('trade_date')
    sigma=(pd.to_numeric(b.close)/pd.to_numeric(b.pre_close)-1).rolling(60,min_periods=60).std()
    risk_signals.MARKET_SIGMA={pd.Timestamp(d).date():float(v) for d,v in zip(b.trade_date,sigma) if np.isfinite(v)}
    borrowing=pd.read_parquet(P/'borrow_market/stock_days.parquet',columns=['trade_date','instrument_id','borrow_shares'])
    capacity.MARKET.clear()
    for d,g in borrowing.groupby('trade_date',sort=True):capacity.MARKET[pd.Timestamp(d).date()]=dict(zip(g.instrument_id,g.borrow_shares.astype(int)))
    capacity.CAL[:]=cal;capacity.BONUS.clear();bonus=defaultdict(lambda:defaultdict(lambda:0))
    for e in distributions:
        if e.stock_per_share:bonus[e.security_id][e.ex_date]+=e.stock_per_share
    capacity.BONUS.update({sid:sorted(x.items()) for sid,x in bonus.items()});capacity.CACHE.clear()
    capacity.base_weights=portfolio_weights
    physical.predictions_for=predictions_for
    # Shared global context is required for terminal marks and risk extraction.
    import replay_end_to_end_v51 as clocks
    import replay_physical_v58 as terminal
    assert physical.CTX is clocks.CTX is risk_signals.CTX is capacity.CTX is terminal.physical.CTX
    print('Authorized fixed-recipe clocks ready',len(days),'sessions',flush=True)
