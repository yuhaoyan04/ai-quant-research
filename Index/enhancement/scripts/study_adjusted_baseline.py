"""Bounded CSI1000 reconstruction on frozen causal proxy quotes; no return fitting."""
import argparse
import csv
import hashlib
# Python 3.10 compatibility for archived verification helpers.
if not hasattr(hashlib, "file_digest"):
    def _file_digest(stream, algorithm):
        value = hashlib.new(algorithm)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
        return value
    hashlib.file_digest = _file_digest
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from index_paths import ENHANCEMENT as PROJECT, REPLICATION
from index_build.sources import digest
from index_build.csi1000_history import (required_prices, schedule, load_event_inputs, capital_values, open_target,
    delisting_loss, report_outputs, chart)
from index_build.early_membership import validated_reviews
from index_build.weekly_enhancement import rebalance_dates
from study_retrospective_index import corrected_reviews
from repair_csi1000_readiness import event_inventory, selected_snapshots
from check_historical_inputs import INCEPTION, DAILY_SOURCE
import replicate_index_nav as accounting

FIRST, LAST='2014-10-31','2024-12-31'
ALIASES={'sz.000043':'sz.001914','sz.000022':'sz.001872','sh.601313':'sh.601360'}
ALIAS_DATES={'sz.000043':'2019-12-16','sz.000022':'2018-12-26','sh.601313':'2018-02-28'}

def js(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def run(panel,output,private):
    if output.exists() or private.exists():raise ValueError('Immutable output already exists')
    output.mkdir(parents=True);private.mkdir(parents=True)
    with (INCEPTION/'index_daily.csv').open() as source:
        rows=[r for r in csv.DictReader(source) if r['index_code']=='000852' and FIRST<=r['trade_date']<=LAST]
    official=pd.DataFrame(rows)
    for field in ['price_daily_return','total_return_daily_return']:
        official[field]=pd.to_numeric(official[field],errors='coerce')
    dates=official.trade_date.tolist()
    # The initial official close is the common NAV anchor, with no preceding held portfolio.
    official.loc[official.trade_date.eq(dates[0]), ['price_daily_return','total_return_daily_return']]=np.nan
    sessions=pd.Index(pd.read_csv(INCEPTION/'calendar.csv',dtype=str).trade_date)
    weights=pd.read_parquet(INCEPTION/'complete_weight_snapshots.parquet',filters=[('index_code','=','000852')])
    reviews,coverage,temporary=load_event_inputs(INCEPTION,REPLICATION/'data/benchmark_v1/csi1000_temporary_events.csv')
    events,checks=event_inventory(INCEPTION,sessions,selected_snapshots(weights),REPLICATION/'data/official-csi-announcements-20261207')
    corrected=corrected_reviews(events,coverage,selected_snapshots(weights))
    early,early_checks=validated_reviews(INCEPTION,weights,REPLICATION/'data/early-provider-membership-v2',
        REPLICATION/'data/official-csi-announcements-20261207/2998.json',allow_exclusion_inference=True)
    temporary=temporary.loc[temporary.effective_date.le(LAST)].copy()
    weights=weights.loc[weights.weight_as_of.le(LAST)]
    rules={'corrected_events':corrected,'early_rule_assisted':{**corrected,**early},
           'review_all_share_proxy':{**corrected,**early},'reference_proxy':{**corrected,**early},'snapshot_only':{}}
    schedules={name:schedule(dates,weights,review,temporary) for name,review in rules.items()}
    union=sorted(set().union(*(set(u.members) for seq in schedules.values() for u in seq)))
    files=[panel/f'year={y}/data.parquet' for y in range(2014,2025)]
    js(output/'protocol.json',dict(scope='retrospective_reconstructed',first=FIRST,last=LAST,
       holdout_accessed=False,formal_trading_admission=False,official_returns_used_to_fit_weights=False,
       future_close_weights_backfilled=False,annualization=252,variants=list(rules),
       fixed_reference_proxy_is_not_total_shareholder_return=True,
       early_rule_inferred_security_dates=int(early_checks.rule_inferred_date.sum()),
       early_original_official_annex_recovered=False,
       public_official_reference_decoded_in_prior_failed_runs=True,
       source_sha256={str(p):digest(p) for p in [*files,panel/'manifest.json',Path(__file__),
          INCEPTION/'complete_weight_snapshots.parquet',INCEPTION/'index_daily.csv']}))
    fields=['trade_date','instrument_id','security_id','mark_close','pre_close','reference_proxy_return','price_treatment']
    panels=[]
    for path in files:
        f=pd.read_parquet(path,columns=fields,filters=[('instrument_id','in',union+list(ALIASES.values()))])
        f.trade_date=f.trade_date.astype(str);f=f.loc[f.trade_date.between(FIRST,LAST)]
        f['reference_alias_only']=False
        for old,new in ALIASES.items():
            # Source stores 601360 under its modern code even before the legal rename.
            if old=='sh.601313':
                extra=f.loc[f.instrument_id.eq(new)&f.trade_date.lt(ALIAS_DATES[old])].copy();extra.instrument_id=old
                extra=extra.loc[~extra.trade_date.isin(f.loc[f.instrument_id.eq(old),'trade_date'])]
                f=pd.concat([f,extra],ignore_index=True)
            # A newly effective code needs the prior close of the same legal security.
            extra=f.loc[f.instrument_id.eq(old)&f.trade_date.lt(ALIAS_DATES[old])].copy();extra.instrument_id=new
            extra['reference_alias_only']=True
            extra=extra.loc[~extra.trade_date.isin(f.loc[f.instrument_id.eq(new),'trade_date'])]
            f=pd.concat([f,extra],ignore_index=True)
        panels.append(f)
    all_prices=pd.concat(panels,ignore_index=True)
    markets={d:f.set_index('instrument_id',verify_integrity=True) for d,f in all_prices.groupby('trade_date')}
    del all_prices,panels
    cap,cap_source=capital_values(REPLICATION/'data/benchmark_v1',DAILY_SOURCE,schedules['early_rule_assisted'])
    actions=accounting.capital_events(REPLICATION/'data/benchmark_v1')
    preflight=[];invalid_variants=[]
    for label,seq in schedules.items():
        prior_members=None
        for j,u in enumerate(seq):
            prior=markets[u.prior].mark_close.reindex(u.members)
            valid=prior.notna()&np.isfinite(prior)&prior.gt(0)
            if not valid.all():raise ValueError(f'Preflight prior price {label} {u.day}: {list(u.members[~valid])}')
            dummy=None if prior_members is None else pd.Series(1/len(prior_members),index=prior_members)
            open_target(u,dummy,prior,cap.get(u.prior))
            if label=='review_all_share_proxy' and u.source=='regular_review':
                shares=cap[u.prior].reindex(u.members)
                if not (np.isfinite(shares)&shares.gt(0)).all():
                    invalid_variants.append(dict(variant=label,effective_date=u.day,reason='incomplete_historical_share_proxy',missing_members=int((~(np.isfinite(shares)&shares.gt(0))).sum())))
                    break
            stop=seq[j+1].day if j+1<len(seq) else '2025-01-01'
            days=[d for d in dates if u.day<=d<stop and d!=dates[0]]
            for d in days:
                q=markets[d].reindex(u.members)
                valid=np.isfinite(q.reference_proxy_return)&q.reference_proxy_return.gt(-1)&q.mark_close.gt(0)&q.reference_alias_only.eq(False)
                if not valid.all():
                    if label=='snapshot_only':
                        invalid_variants.append(dict(variant=label,effective_date=d,reason='snapshot_only_schedule_does_not_apply_legal_code_change',missing_members=int((~valid).sum())))
                        break
                    raise ValueError(f'Preflight daily {label} {d}: {list(u.members[~valid])}')
            if any(v['variant']==label for v in invalid_variants):break
            preflight.append(dict(variant=label,effective_date=u.day,days=len(days),members=len(u.members),complete=True))
            prior_members=u.members
    for failed in invalid_variants:
        schedules.pop(failed['variant'])
    js(output/'failed_candidates.json',invalid_variants)
    pd.DataFrame(preflight).to_csv(output/'preflight.csv',index=False)
    js(output/'alias_provenance.json',dict(source='check_historical_inputs.py:212 and TICKER_CHANGES',legal_dates=ALIAS_DATES,semantics='601360 provider backfill mapped to historical code before legal rename; prior_close lookup crosses valid rename using same security_id; reference-only copies excluded from daily return replay'))
    print('All schedule price/return/capital preflights passed',flush=True)
    weekly=rebalance_dates(sessions,sessions[sessions >= '2020-01-01'][0],dates[-1])
    capture=weekly|{e.effective_date for e in events if '2020-01-01'<=e.effective_date<=LAST}
    output_daily=[];books=[];targets=[];unresolved=[]
    terminal={d:g.to_dict('records') for d,g in temporary.loc[temporary.terminal_price.notna()].groupby('effective_date')}
    for label in [n for n in ['reference_proxy','corrected_events','early_rule_assisted','snapshot_only','review_all_share_proxy'] if n in schedules]:
        updates=schedules[label]
        print('Replaying',label,flush=True)
        book=None;last_close=pd.Series(dtype=float);anchor=None
        updates={u.day:u for u in updates}
        for day in dates:
            u=updates.get(day);q=markets[day]
            loss=sum(delisting_loss(book,last_close,e) for e in terminal.get(day,[]))
            if u is not None:
                anchor=day;prior=markets[u.prior].mark_close.reindex(u.members)
                last_close=prior.where(prior.gt(0)).combine_first(last_close).reindex(u.members)
                if label=='review_all_share_proxy' and u.source=='regular_review':
                    value=cap[u.prior].reindex(u.members)*last_close
                    book=value/value.sum()
                else:book=open_target(u,book,last_close,cap.get(u.prior))
                targets.append(book.rename('target_weight').rename_axis('instrument_id').reset_index().assign(
                    effective_date=day,reference_date=u.prior,variant=label,source=u.source))
            if len(book)!=1000 or not book.index.is_unique or not (np.isfinite(book)&book.gt(0)).all() or not np.isclose(book.sum(),1.,atol=1e-10):
                raise ValueError(f'Invalid full portfolio: {label} {day}')
            if day==dates[0]:
                output_daily.append((day,label,np.nan,np.nan,anchor,'initial_close',len(book),0.));continue
            f=q.reindex(book.index);r=f.reference_proxy_return
            valid=np.isfinite(r)&r.gt(-1)&f.mark_close.gt(0)
            if not valid.all():
                unresolved.extend(dict(variant=label,trade_date=day,instrument_id=i) for i in book.index[~valid])
                pd.DataFrame(unresolved).to_csv(private/'unresolved.csv',index=False)
                raise ValueError(f'{day} {label} missing {len(book.index[~valid])} holdings: {book.index[~valid].tolist()}')
            if label=='reference_proxy' and day in capture:
                b=book.rename('benchmark_weight').rename_axis('instrument_id').reset_index()
                b['security_id']=b.instrument_id.map(q.security_id)
                books.append(b.assign(trade_date=day,weight_phase='reference_close',source_status='reconstructed',publication_before_execution_verified=False))
            window=f[['pre_close']].assign(close=f.mark_close)
            base=accounting.opening_base(window,last_close,actions.get(day),book.index)
            price_base=base.copy()
            event=actions.get(day)
            if event is not None:
                event=event.reindex(book.index);shares=1+event.bonus+event.rights
                expected=(last_close-event.cash+event.rights_proceeds)/shares
                tol=np.where(event.cash.gt(0)&shares.eq(1),np.maximum(.011,event.cash*.02),.011)
                cash=event.cash.gt(0)&last_close.gt(0)&f.pre_close.gt(0)&(f.pre_close-expected).abs().le(tol)
                price_base.loc[cash]+=(event.cash/last_close).loc[cash]
            if label=='reference_proxy':base[:]=1;price_base[:]=1
            closing=book*base*(1+r);total_value=closing.sum()
            pr=(1+loss)*total_value/book.dot(price_base)-1
            tr=(1+loss)*total_value/book.dot(base)-1
            book=closing/total_value
            last_close=f.mark_close.combine_first(last_close)
            output_daily.append((day,label,pr,tr,anchor,u.source if u else 'drift',len(book),loss))
        if label == 'reference_proxy':
            pd.concat(books,ignore_index=True).to_parquet(private/'weekly_benchmark.parquet',index=False)
    daily=pd.DataFrame(output_daily,columns=['trade_date','variant','price_return','total_return','last_update','update_type','members','delisting_loss'])
    daily,metrics=report_outputs(daily,official)
    daily.to_csv(output/'daily.csv',index=False);metrics.to_csv(output/'metrics.csv',index=False)
    pd.concat(books,ignore_index=True).to_parquet(private/'weekly_benchmark.parquet',index=False)
    pd.concat(targets,ignore_index=True).to_parquet(private/'event_targets.parquet',index=False)
    annual=[]
    for (label,year),g in daily.assign(year=daily.trade_date.str[:4]).groupby(['variant','year']):
        for basis in ['price','total']:
            e=g[f'{basis}_active'].dropna()
            annual.append(dict(variant=label,year=year,basis=basis,returns=len(e),annual_tracking_error=e.std()*np.sqrt(252),mean_abs_daily_bp=e.abs().mean()*1e4,max_abs_daily_bp=e.abs().max()*1e4))
    pd.DataFrame(annual).to_csv(output/'annual_metrics.csv',index=False)
    rolling=daily.assign(rolling_te=lambda x:x.groupby('variant').total_active.transform(lambda s:s.rolling(63,min_periods=63).std()*np.sqrt(252)))
    rolling[['trade_date','variant','rolling_te']].to_csv(output/'rolling_te.csv',index=False)
    largest=daily.assign(abs_error=daily.total_active.abs()).sort_values('abs_error',ascending=False).groupby('variant').head(20)
    largest.to_csv(output/'largest_errors.csv',index=False)
    overlap=[]
    for label,seq in schedules.items():
        update={u.day:u for u in seq};members=None
        for day in dates:
            if day in update:members=update[day].members
            snap=weights.loc[weights.weight_as_of.eq(day),'instrument_id']
            if len(snap):overlap.append(dict(variant=label,trade_date=day,overlap=len(members.intersection(snap)),official_members=len(snap),same_period=True))
    pd.DataFrame(overlap).to_csv(output/'same_period_overlap.csv',index=False)
    checks.loc[checks.effective_date.le(LAST)].to_csv(output/'official_event_checks.csv',index=False)
    early_checks.to_csv(private/'early_membership_checks.csv',index=False)
    chart(daily,output/'comparison.png')
    fig=Figure(figsize=(12,5),layout='constrained');FigureCanvasAgg(fig);ax=fig.subplots()
    for name,g in rolling.groupby('variant'):ax.plot(pd.to_datetime(g.trade_date),g.rolling_te*100,label=name,lw=.9)
    ax.set_ylabel('63-session annualized tracking error (%)');ax.legend();ax.grid(alpha=.2);fig.savefig(output/'rolling_te.png',dpi=150)
    js(output/'summary.json',dict(scope='retrospective_reconstructed',holdout_accessed=False,first=FIRST,last=LAST,
       formal_trading_admission=False,primary_variant='early_rule_assisted',enhancement_proxy_variant='reference_proxy',
       private_interface=str(private/'weekly_benchmark.parquet'),proxy_return_semantics='mark_close/pre_close - 1; causal audited reference proxy, not shareholder total return',
       metrics=metrics.to_dict('records'),capital_source=cap_source,
       outputs_sha256={p.name:digest(p) for p in output.glob('*') if p.is_file()}))
    print(metrics.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel',type=Path,default=PROJECT/'data/causal-adjusted-quotes-20261210-v1')
    p.add_argument('--output',type=Path,default=PROJECT/'analysis/csi1000-adjusted-baseline-20261210-v7')
    p.add_argument('--private',type=Path,default=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7')
    a=p.parse_args();run(a.panel,a.output,a.private)
