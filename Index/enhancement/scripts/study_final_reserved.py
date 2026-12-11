"""Run the single authorized funded final evaluation after exclusive external registration."""
import argparse
from contextlib import ExitStack
import json
import pickle
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from final_reserved_account import Account,target,step
from final_reserved_clock import Feedback,ReferenceBook
from final_reserved_inputs import (ANALYSIS,DATA,OUT,PRIVATE,PLAN,PLAN_PIN,MODEL,RISK,BASE,PANEL,FAST,SLOW,
    FIRST,LAST,DEV_END,MEAN,PASSIVE,SOURCES,AUX,ARMS,Market,prepare_state,build_lock,read_json,put,digest)


LOCK_NAME='inputs-v2.json'

def read_csv(path):
    return pd.read_csv(path,float_precision='round_trip',keep_default_na=False)


def initialize_clock(calendar,market):
    daily=read_csv(ANALYSIS/FAST/'source_daily_proxy.csv')
    historical=daily.loc[daily.label_day.between('2023-01-01','2024-12-30') & daily.source_arm.isin(SOURCES)].copy()
    for col in ['z_proxy','raw_forecast_variance']:
        historical[col]=historical[col].map(lambda x:float(x) if x!='' else np.nan)
    # Use original CSV floating-point representations, then let each coefficient
    # depend strictly on its past source rows and frozen daily/weekly clock.
    windows=read_csv(ANALYSIS/SLOW/'reference_windows.csv')
    windows=windows.loc[windows.source_arm.isin(SOURCES)&windows.source_decision_date.ge('2023-01-01')].copy()
    pending=windows.loc[windows.calendar_next_known.eq('')].copy()
    assert pending.groupby('source_arm').size().eq(4).all()
    fields=['forecast_variance','realized_variance_proxy','unknown_abs_weight_day_sum','unknown_leg_days']
    for col in fields:
        windows[col]=windows[col].map(lambda x:float(x) if x!='' else np.nan)
    existing=windows.loc[~windows.calendar_next_known.eq('')].to_dict('records')
    original=pq.ParquetFile(DATA/FAST/'reference_books.parquet').read(columns=['source_arm','source_decision_date','security_id','active_weight']).to_pandas()
    history={}
    for r in pending.itertuples(index=False):
        g=original.loc[original.source_arm.eq(r.source_arm)&original.source_decision_date.eq(r.source_decision_date)&original.active_weight.ne(0)]
        assert not g.empty and not g.security_id.duplicated().any()
        history.setdefault(r.source_decision_date,[]).append(ReferenceBook(r.source_decision_date,r.source_arm,pd.Index(g.security_id),g.active_weight.to_numpy(),float(r.forecast_variance),r.source_risk_date))
    feedback=Feedback(calendar,historical.to_dict('records'),existing,[],LAST)
    for day in calendar[(calendar>=min(history))&(calendar<=DEV_END)]:
        feedback.close(day,market.days[day],append_daily=day==DEV_END)
        for book in history.get(day,[]):feedback.add(book)
    assert len(feedback.books)==8
    baseline=daily.loc[daily.label_day.eq(DEV_END)].set_index('source_arm')
    for r in feedback.daily[-2:]:
        assert r['label_day']==DEV_END and r['label_known_date']>=FIRST
        assert abs(r['z_proxy']-float(baseline.loc[r['source_arm'],'z_proxy']))<1e-13
    return feedback,history


class PlanWriter:
    def __init__(self,stack):
        self.stack=stack;self.writers={}

    def append(self,frame,arm,year):
        key=(arm,year)
        table=pa.Table.from_pandas(frame,preserve_index=False)
        if key not in self.writers:
            f=PRIVATE/'plans'/arm/year/'data.parquet';f.parent.mkdir(parents=True,exist_ok=True)
            if f.exists():raise FileExistsError(f)
            self.writers[key]=self.stack.enter_context(pq.ParquetWriter(f,table.schema,compression='zstd'))
        self.writers[key].write_table(table)


def private_table(frame,name):
    p=PRIVATE/name
    if p.exists():raise FileExistsError(p)
    frame.to_parquet(p,index=False,compression='zstd')


def evaluate():
    open_state=pd.read_parquet(PRIVATE/'replayed_opening_state.parquet')
    bm=pd.read_parquet(DATA/BASE/'weekly_benchmark.parquet');bm.trade_date=bm.trade_date.astype(str)
    all_b={d:g.set_index('security_id',verify_integrity=True).benchmark_weight.sort_index() for d,g in bm.groupby('trade_date')}
    newdays=sorted(d for d in all_b if d>=FIRST)
    assert len(newdays)==98 and newdays[0]=='2025-01-06' and len(all_b)==355
    testdates=pd.Index(pd.read_csv(DATA/BASE/'test_calendar.csv',dtype=str).trade_date)
    calendar=pd.Index(pd.read_csv(DATA/BASE/'calendar.csv',dtype=str).trade_date)
    calendar=calendar[calendar<=LAST]
    assert calendar.is_monotonic_increasing and calendar.is_unique and list(calendar[calendar>=FIRST])==list(testdates)
    assert len(testdates)==459 and (testdates[0],testdates[-1])==(FIRST,LAST)
    s=pd.read_parquet(DATA/MODEL/'scores.parquet',columns=['trade_date','security_id','signal_date','alpha_hgb_cardinal','alpha_hgb_blend_cubic','source_model_fit_date_hgb_cardinal','source_model_fit_date_hgb_blend_cubic','fallback_reason_hgb_cardinal','fallback_reason_hgb_blend_cubic','x_eligible'])
    groups={str(d)[:10]:g.set_index('security_id',verify_integrity=True).sort_index() for d,g in s.groupby('trade_date')}
    assert set(groups)==set(all_b)
    with (DATA/RISK/'risk_contexts.pkl').open('rb') as stream:risks=pickle.load(stream)
    assert set(risks)==set(all_b)
    # The union indexes arrays only. Allocation on day t restricts risk and score
    # support to the contemporary basket and previously held securities.
    ids=pd.Index(sorted(set(bm.security_id)|set(open_state.security_id)))
    market=Market(DATA/PANEL,ids,range(2019,2027),keep_from='2024-12-01')
    assert market.calendar[-1]==LAST and market.calendar[market.calendar>=FIRST].equals(testdates)
    clock,oldbooks=initialize_clock(calendar,market)
    old_counts=[len(clock.daily),len(clock.windows)]
    accounts={}
    for arm in ARMS:
        g=open_state.loc[open_state.strategy.eq(arm)].set_index('security_id',verify_integrity=True)
        accounts[arm]=Account(arm,g.stock_cny.reindex(ids).fillna(0).to_numpy(),float(g.cash_cny.iat[0]))
    daily=[];decisions=[];scale_history=[];archives=[];quality=[];basket=all_b['2024-12-30']
    with ExitStack() as stack:
        writer=PlanWriter(stack)
        for day in testdates:
            quote=market.days[day];op=market.opening(day)
            # Unknown existing reference returns affecting held positions would otherwise
            # be silently zeroed by the historical vectorized marking helper.
            invalid=quote.index[~np.isfinite(quote.reference_proxy_return)|quote.reference_proxy_return.le(-1)]
            held_invalid=ids.isin(invalid)
            if any((ac.holdings[held_invalid]>0).any() for ac in accounts.values()):
                raise ValueError('Held existing row lacks a valid reference on '+day)
            is_decision=day in all_b;pending=[]
            if is_decision:
                basket=all_b[day];score=groups[day].reindex(basket.index);risk=risks[day]
                stamp=calendar[calendar.get_loc(day)-1]
                if not(score.signal_date.eq(stamp).all() and str(risk['risk_date'])[:10]==stamp and str(risk['signal_date'])[:10]<stamp):
                    raise ValueError('Decision timestamp conflict '+day)
                for source in SOURCES:
                    assert score['source_model_fit_date_'+source].eq(day[:4]+'-01-01').all() and score['fallback_reason_'+source].notna().all()
                assert len(basket)==1000 and abs(basket.sum()-1)<1e-8 and (basket>0).all()
                ex=market.execution(stamp,op[4])
                scales=clock.scales(day,stamp)
                assert set(scales)==set(SOURCES)
                k=max(x['effective_k'] for x in scales.values());sk=max(x['slow_k'] for x in scales.values())
                scale_history.extend(scales.values())
            for arm,ac in accounts.items():
                inputs=None
                if is_decision:
                    mult=k if arm==MEAN else 1.;slow=sk if arm==MEAN else 1.
                    w,status,proof,alpha=target(ac,ids,basket,risk,score,ex,day,mult)
                    inputs=(w,status,proof,alpha,ex,risk,mult,slow,stamp)
                row,decision,plan,book=step(ac,ids,day,op,basket,inputs)
                daily.append(row)
                if arm in (MEAN,PASSIVE):
                    live=quote.is_st.reindex(ids)
                    quality.append(dict(trade_date=day,strategy=arm,st_held_weight=ac.holdings[live.eq(1).fillna(False).to_numpy(bool)].sum()/row['nav'],
                        unknown_st_held_weight=ac.holdings[live.isna().to_numpy()].sum()/row['nav'],
                        missing_held_return_weight=row['missing_held_return_weight'],outside_weight=row['outside_weight']))
                if is_decision:
                    for src in SOURCES:
                        decision[src+'_slow_k']=scales[src]['slow_k'];decision[src+'_effective_k']=scales[src]['effective_k']
                        plan['alpha_'+src]=score['alpha_'+src].reindex(plan.security_id).fillna(0).to_numpy()
                        plan['fallback_reason_'+src]=score['fallback_reason_'+src].reindex(plan.security_id).fillna('outside').to_numpy()
                        plan['model_fit_date_'+src]=day[:4]+'-01-01'
                    plan['x_eligible']=score.x_eligible.reindex(plan.security_id).astype('boolean').fillna(False).to_numpy(bool)
                    decisions.append(decision)
                    writer.append(plan,arm,day[:4])
                    if book is not None:pending.append(book)
            # Today's quote labels always see yesterday's active source books.
            # A fresh target is eligible for days strictly after its estimation.
            clock.close(day,quote)
            for book in pending:
                clock.add(book)
                archives.append(pd.DataFrame(dict(source_arm=book.arm,source_decision_date=book.day,
                    source_risk_date=book.risk_date,security_id=book.ids,active_weight=book.active,raw_forecast_variance=book.vf)))
    day=pd.DataFrame(daily);dec=pd.DataFrame(decisions)
    assert len(day)==4*459 and len(dec)==4*98
    private_table(day,'daily_all.parquet');private_table(dec,'decisions_all.parquet')
    private_table(pd.concat(archives,ignore_index=True),'reference_books.parquet')
    f=pd.DataFrame(clock.daily).iloc[old_counts[0]-2:]
    w=pd.DataFrame(clock.windows).iloc[old_counts[1]:]
    # Include every remaining right-censored book as a row, keeping partial observation count.
    tail=pd.DataFrame([dict(source_arm=b.arm,source_decision_date=b.day,source_risk_date=b.risk_date,
        forecast_variance=b.vf,label_start=b.observations[0]['label_day'] if b.observations else '',
        label_end=b.observations[-1]['label_day'] if b.observations else '',available_sessions=len(b.observations),
        label_available_date='',proxy_available=False,strict_available=False,realized_variance_proxy=np.nan) for b in clock.books])
    w=w.assign(available_sessions=20)
    private_table(f,'daily_reference_labels.parquet');private_table(pd.concat([w,tail],ignore_index=True),'slow_reference_windows.parquet')
    pd.DataFrame(scale_history).to_csv(OUT/'reference_scales.csv',index=False,mode='x')
    pd.DataFrame(quality).to_csv(OUT/'quality.csv',index=False,mode='x')
    dec.to_csv(OUT/'decisions.csv',index=False,mode='x')
    day.loc[day.strategy.isin([MEAN,PASSIVE])].to_csv(OUT/'daily.csv',index=False,mode='x')
    files={str(p.relative_to(PRIVATE)):digest(p) for p in sorted(PRIVATE.rglob('*.parquet'))}
    put(OUT/'summary.json',dict(candidate=MEAN,comparison=PASSIVE,first=FIRST,last=LAST,days=459,decisions=98,
        auxiliary_reference_accounts=list(AUX),source_book_decisions=len(archives),source_fast_label_rows=len(f),
        cross_boundary_pending_windows=sum(map(len,oldbooks.values())),economic_attempts=1,private_files_sha256=files,
        protocol_sha256=PLAN_PIN,inputs_sha256=digest(OUT/LOCK_NAME),attempt_sha256=read_json(OUT/'consumed.json')['attempt_sha256'],
        formal_trading_admission=False,selection_from_test=False))
    put(OUT/'manifest.json',dict(protocol_sha256=PLAN_PIN,private_files_sha256=files,
        files_sha256={p.name:digest(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='manifest.json'}))


def run(attempt):
    if attempt is None:raise ValueError('Root-registered economic attempt required')
    canonical=PLAN.with_name('attempt-001.json').resolve()
    if Path(attempt).resolve()!=canonical:raise ValueError('Expected canonical final evaluation attempt-001.json')
    registration=read_json(canonical)
    stage=read_json(ANALYSIS.parent/'config/final-evaluation-stage.json')
    checks=dict(registered_attempt_sha256=digest(canonical),candidate=MEAN,protocol_sha256=PLAN_PIN,
                inputs_sha256=digest(OUT/LOCK_NAME),attempts_started=1)
    if any(stage.get(key)!=value for key,value in checks.items()):
        raise ValueError('Final stage has not registered this exact economic attempt')
    if not stage.get('selected_candidate_test_access_authorized') or stage.get('test_based_model_selection_allowed') is not False:
        raise ValueError('Invalid final evaluation authorization')
    locked=read_json(OUT/LOCK_NAME)
    if (registration['protocol_sha256']!=PLAN_PIN or registration['candidate']!=MEAN or
        registration['inputs_sha256']!=digest(OUT/LOCK_NAME)):raise ValueError('Attempt did not bind this exact lock')
    if build_lock()!=locked:raise ValueError('Input or code changed after lock')
    # No worker can acquire a second run, including after a crash. Any remedial
    # step requires a separately documented root decision preserving this evidence.
    put(OUT/'consumed.json',dict(attempt_sha256=digest(attempt),inputs_sha256=digest(OUT/LOCK_NAME),protocol_sha256=PLAN_PIN))
    try:evaluate()
    except BaseException:
        with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    for command in ['prepare-state','verify-development','lock-inputs','run']:group.add_argument('--'+command,action='store_true')
    p.add_argument('--attempt',type=Path)
    args=p.parse_args()
    if args.prepare_state:prepare_state()
    elif args.verify_development:
        from verify_final_reserved_development import verify
        verify()
    elif args.lock_inputs:put(OUT/LOCK_NAME,build_lock())
    else:run(args.attempt)


if __name__=='__main__':main()
