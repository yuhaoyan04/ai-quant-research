"""Append fixed quote/basket inputs for the single authorized final Index evaluation.

No strategy account, forecast, IC, return metric or candidate selection is computed.
Prepare freezes code/dependencies before build; failures retain their directories/logs.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from index_paths import INDEX, ENHANCEMENT, REPLICATION
from index_build.sources import digest
from index_build.replication import banded_shares
from build_causal_adjusted_quotes import adjust_year
import build_causal_adjusted_quotes as original_adjustment
import read_research_quotes as reference_source
import study_adjusted_baseline as old_baseline
from index_build.csi1000_history import schedule, load_event_inputs, open_target
from index_build.early_membership import validated_reviews
from index_build.weekly_enhancement import rebalance_dates
from study_retrospective_index import corrected_reviews
from repair_csi1000_readiness import event_inventory, selected_snapshots
from check_historical_inputs import INCEPTION, DAILY_SOURCE

FINAL = ENHANCEMENT / 'analysis/csi1000-final-freeze-20261211-v1'
FINAL_SHA = 'a7f3dcec4849a8726a3d332f1e900437687cfa8655722a330205926af27871ed'
AUTH_SHA = '03517110e66f7709611e9dd35b1854a90a36d54c4b42b4a010b3f4cea79ffe27'
CALENDAR_ADDENDUM_SHA = 'fbc11930250a3e809ffca5548e19bda97c9f33df18f1038d683da63900fbb537'
RAW = ENHANCEMENT / 'data/retrospective-price-panel-20261209-v1'
RAW_SHA = '7c43cd36d250f5c6088d66506a79b79f2353a7e0de4ced197e5afe507d450e32'
OLD = ENHANCEMENT / 'data/causal-adjusted-quotes-20261210-v1'
OLD_SHA = '23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
OLD_BASE = ENHANCEMENT / 'data/csi1000-adjusted-baseline-20261210-v7'
OLD_BASKET_SHA = '76f19ec7d0cc099e0ac05b50afa923913e328c0dfdaeaa30e24a5d8260de4f6a'
QUOTE_NAME = 'csi1000-final-quote-inputs-20261211-v1'
BASE_NAME = 'csi1000-final-baseline-inputs-20261211-v1'
FIRST, DEV_LAST, TEST_FIRST, LAST = '2014-10-31', '2024-12-31', '2025-01-02', '2026-11-25'
CAPITAL = REPLICATION / 'data/benchmark_v1/gbbq-b3ee45bdb73a480a.parquet'
CAPITAL_SHA = '922112385271555a142ba54056adfdd4af616ad903f386c9ee62bf8eac8e06ce'
STATE_COLUMNS = ['security_id', 'trade_date', 'mark_close', 'adjustment_segment', 'adjustment_scale', 'adjusted_mark_close']


def js(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def authorized(final=FINAL, stage_path=None):
    if digest(final / 'protocol.json') != FINAL_SHA or digest(final / 'authorization.json') != AUTH_SHA:
        raise ValueError('This builder only accepts the exact single-candidate final authorization')
    checked(final/'calendar-addendum.json', CALENDAR_ADDENDUM_SHA)
    calendar_correction=json.loads((final/'calendar-addendum.json').read_text())
    assert calendar_correction['correct_continuation_count']==98 and calendar_correction['combined_decisions']==355
    p = json.loads((final / 'protocol.json').read_text())
    stage_path = stage_path or ENHANCEMENT / 'config/final-evaluation-stage.json'
    s = json.loads(stage_path.read_text())
    if not (p['candidate'] == s['candidate'] == 'hgb_mean_fast20' and
            p['test_first'] == TEST_FIRST and p['test_last'] == LAST and
            s['protocol_sha256'] == FINAL_SHA and s['selected_candidate_test_access_authorized'] is True and
            s['default_other_candidate_test_access'] is False and not s['test_based_model_selection_allowed']):
        raise ValueError('Final-evaluation authorization scope mismatch')
    return p


def locations(kind):
    name = QUOTE_NAME if kind == 'quotes' else BASE_NAME
    return ENHANCEMENT / 'analysis' / name, ENHANCEMENT / 'data' / name


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError('Frozen source changed: ' + str(path))


def source_pins(kind):
    paths = [Path(__file__), Path(original_adjustment.__file__), Path(reference_source.__file__),
             Path(old_baseline.__file__), FINAL/'protocol.json', FINAL/'authorization.json',
             FINAL/'calendar-addendum.json', RAW/'manifest.json', OLD/'manifest.json', INCEPTION/'calendar.csv',
             Path(__file__).parents[1]/'tests/test_final_quote_inputs.py']
    paths += sorted((REPLICATION/'src/index_build').rglob('*.py'))
    paths += [Path(__file__).parent/'index_paths.py']
    if kind == 'baseline':
        from index_build import csi1000_history, early_membership, weekly_enhancement
        import study_retrospective_index, repair_csi1000_readiness
        paths += [Path(m.__file__) for m in (csi1000_history, early_membership, weekly_enhancement,
                                            study_retrospective_index, repair_csi1000_readiness)]
        paths += [ENHANCEMENT/'data'/QUOTE_NAME/'manifest.json', OLD_BASE/'weekly_benchmark.parquet',
                  INCEPTION/'complete_weight_snapshots.parquet', CAPITAL,
                  DAILY_SOURCE/'manifest.json', REPLICATION/'data/benchmark_v1/gbbq.zip',
                  REPLICATION/'data/benchmark_v1/csi1000_temporary_events.csv']
        for root in [INCEPTION/'replication', INCEPTION/'source/regular-rebalances',
                     REPLICATION/'data/benchmark_v1/csi1000_events',
                     REPLICATION/'data/official-csi-announcements-20261207',
                     REPLICATION/'data/early-provider-membership-v2']:
            paths += sorted(p for p in root.rglob('*') if p.is_file())
    return {str(p.relative_to(INDEX.parent)): digest(p) for p in dict.fromkeys(paths)}


def prepare(kind):
    authorized(); checked(RAW/'manifest.json', RAW_SHA); checked(OLD/'manifest.json', OLD_SHA)
    public, private = locations(kind)
    if public.exists() or private.exists():
        raise FileExistsError('Immutable final input destination exists')
    pins = source_pins(kind)
    public.mkdir(parents=True, exist_ok=False)
    js(public/'protocol.json', dict(protocol='single_final_quote_inputs_v1', kind=kind,
       selected_candidate='hgb_mean_fast20', authorization_protocol_sha256=FINAL_SHA,
       authorization_sha256=AUTH_SHA, calendar_addendum_sha256=CALENDAR_ADDENDUM_SHA, private_output=str(private.relative_to(INDEX)),
       source_pins=pins, source_code_sha256=digest(Path(__file__)),
       test_first=TEST_FIRST, test_last=LAST, strategy_outcomes_computed=False,
       quote_policy='Exact original adjust_year/reference_gross; old19part byte copies; all seen security final state retained; unknown/gap anchors unchanged',
       benchmark_policy='Exact v7 reference_proxy schedule/open_target/drift; old weekly prefix exact. Existing temporary ledger has no2025/26 records, not proof of no temporary events.',
       source_capital_policy='Cached source only, dated merge_asof<=prior; fallback float_shares_est on prior session only. No fetch or present-date shares.',
       formal_trading_admission=False))
    print('PREPARED',kind,digest(public/'protocol.json'),flush=True)


def restore_partition(frame, previous, offset):
    """Recover every security's actual last state, retaining securities absent this year."""
    calendar = pd.Index(frame.trade_date.unique()).sort_values()
    frame = frame.sort_values(['security_id','trade_date'], ignore_index=True)
    final = ~frame.security_id.duplicated(keep='last')
    end = frame.loc[final, STATE_COLUMNS].copy().set_index('security_id')
    end['session'] = calendar.get_indexer(end.trade_date) + offset
    end = end.drop(columns='trade_date')
    remaining = previous.loc[~previous.index.isin(end.index)]
    if not remaining.empty:
        end = pd.concat([remaining, end])
    return end, len(calendar)


def build_quotes(public, private):
    raw = json.loads((RAW/'manifest.json').read_text()); old = json.loads((OLD/'manifest.json').read_text())
    old_years = {r['year']: r for r in old['years']}; raw_years = {r['year']: r for r in raw['years']}
    previous = pd.DataFrame(columns=['mark_close','adjustment_segment','adjustment_scale','adjusted_mark_close','session'])
    offset = 0; years = []; bridges = []; anomalies = []
    private.mkdir(parents=True, exist_ok=False)
    for year in range(2006, 2025):
        relative = f'year={year}/data.parquet'; source = OLD/relative; target = private/relative
        checked(source, old_years[year]['sha256']); target.parent.mkdir(); shutil.copyfile(source,target)
        checked(target, old_years[year]['sha256'])
        frame = pq.ParquetFile(source).read(columns=STATE_COLUMNS).to_pandas()
        previous, n = restore_partition(frame, previous, offset); offset += n
        assert n == old_years[year]['sessions']
        years.append(dict(old_years[year], prefix_byte_exact=True)); print('PREFIX',year,flush=True)
    assert offset == 4616
    for year in [2025,2026]:
        relative=f'year={year}/data.parquet'; source=RAW/relative; receipt=raw_years[year]
        checked(source,receipt['sha256']); frame=pq.ParquetFile(source).read().to_pandas()
        assert len(frame)==receipt['rows'] and frame.trade_date.dt.year.eq(year).all()
        assert not frame.duplicated(['security_id','trade_date']).any()
        result, new_previous, n=adjust_year(frame, previous, offset)
        assert n==receipt['sessions']
        first=~result.security_id.duplicated(); b=result.loc[first,['security_id','instrument_id','trade_date','available_date','adjustment_status','adjustment_linked','adjustment_segment','reference_proxy_return']].copy()
        b['previous_mark']=b.security_id.map(previous.mark_close);b['previous_session']=b.security_id.map(previous.session)
        b['previous_segment']=b.security_id.map(previous.adjustment_segment);b['previous_adjustment_scale']=b.security_id.map(previous.adjustment_scale)
        bridges.append(b)
        bad=result.reference_proxy_return.isna() | result.adjustment_status.eq('calendar_gap_anchor')
        if bad.any():anomalies.append(result.loc[bad,['security_id','instrument_id','trade_date','available_date','adjustment_status','adjustment_segment']])
        offset+=n;previous=new_previous
        target=private/relative;target.parent.mkdir();result.to_parquet(target,compression='zstd',index=False)
        years.append(dict(year=year,rows=len(result),sessions=n,first_date=receipt['first_date'],last_date=receipt['last_date'],
            parent_sha256=receipt['sha256'],sha256=digest(target),prefix_byte_exact=False,
            missing_returns=int(result.reference_proxy_return.isna().sum()),status_counts=result.adjustment_status.value_counts().to_dict()))
        print('APPENDED',year,len(result),'sessions',n,flush=True)
    bridge=pd.concat(bridges,ignore_index=True);bridge.to_parquet(private/'cross_year_bridges.parquet',index=False)
    missing=pd.concat(anomalies,ignore_index=True) if anomalies else pd.DataFrame(columns=['security_id','instrument_id','trade_date','available_date','adjustment_status','adjustment_segment'])
    missing.to_parquet(private/'missing_or_gap_rows.parquet',index=False)
    bridge.assign(year=bridge.trade_date.dt.year).groupby(['year','adjustment_status']).size().rename('rows').reset_index().to_csv(public/'bridge_summary.csv',index=False)
    pd.DataFrame([{k:v for k,v in y.items() if k!='status_counts'} for y in years]).to_csv(public/'yearly.csv',index=False)
    payload=dict(protocol='causal_reference_adjustment_v1',scope='single_final_authorized_quote_continuation',
        selected_candidate='hgb_mean_fast20',authorization_protocol_sha256=FINAL_SHA,parent_manifest_sha256=RAW_SHA,
        development_parent_manifest_sha256=OLD_SHA,years=years,output_columns=list(result),
        prefix_partitions_byte_exact=19,development_sessions=4616,total_sessions=offset,
        strategy_outcomes_computed=False,account_wealth_certified=False,
        private_files_sha256={p.name:digest(p) for p in private.glob('*.parquet')})
    js(private/'manifest.json',payload)
    return dict(rows=sum(y['rows'] for y in years),test_rows=sum(y['rows'] for y in years if y['year']>=2025),
                prefix_parts_byte_exact=19,missing_returns_test=sum(y['missing_returns'] for y in years if y['year']>=2025),
                bridge_rows=len(bridge),missing_or_gap_rows=len(missing),sessions_test=offset-4616,first_test=TEST_FIRST,last_test=LAST)


def merge_capital_asof(requested, events):
    values=pd.merge_asof(requested.sort_values(['trade_date','instrument_id']),events.sort_values(['trade_date','instrument_id']),on='trade_date',by='instrument_id')
    if not (values.capital_event_date.isna() | values.capital_event_date.le(values.trade_date)).all():
        raise ValueError('Capital source is later than the requested prior session')
    return values


def capital_values_cached(updates, public):
    checked(CAPITAL,CAPITAL_SHA)
    records=pd.read_parquet(CAPITAL)
    events=records.loc[records.category.isin([2,3,4,5,7,8,9,10])].copy()
    events['instrument_id']=events.market.map({0:'sz.',1:'sh.'})+events.code
    events['trade_date']=pd.to_datetime(events.datetime.astype(str),format='%Y%m%d',errors='coerce')
    keys=['trade_date','instrument_id']
    events=events.loc[events.peigu_houzongguben.gt(0)].dropna(subset=keys).drop_duplicates(keys,keep='last')
    events['capital_event_date']=events.trade_date
    requested=pd.concat([pd.DataFrame({'trade_date':pd.Timestamp(u.prior),'instrument_id':u.members}) for u in updates if u.close_weights is None],ignore_index=True).drop_duplicates(keys)
    requested['trade_date']=requested.trade_date.astype('datetime64[ns]')
    values=merge_capital_asof(requested,events)
    circulating=values.songgu_qianzongguben.where(values.songgu_qianzongguben.gt(0))
    values['shares']=banded_shares(circulating,values.peigu_houzongguben)*10000
    missing=values.loc[values.shares.isna(),keys];fallback_pins={}
    for year in missing.trade_date.dt.year.unique():
        group=missing.loc[missing.trade_date.dt.year.eq(year)]
        path=DAILY_SOURCE/'daily'/f'year={year}'/'data.parquet';fallback_pins[str(path.relative_to(INDEX.parent))]=digest(path)
        raw=pd.read_parquet(path,columns=[*keys,'float_shares_est'],filters=[('instrument_id','in',group.instrument_id.unique().tolist()),('trade_date','in',group.trade_date.dt.date.unique().tolist()),('canonical_security_day','=',True)])
        raw['trade_date']=pd.to_datetime(raw.trade_date).astype('datetime64[ns]')
        assert raw.trade_date.isin(group.trade_date).all()
        extra=raw.dropna(subset='float_shares_est').set_index(keys,verify_integrity=True).float_shares_est
        values=values.set_index(keys);values['shares']=values.shares.fillna(extra);values=values.reset_index()
    audit=values.assign(requests=1,missing_shares=values.shares.isna().astype(int)).groupby('trade_date').agg(requests=('requests','sum'),missing_shares=('missing_shares','sum'),latest_capital_event=('capital_event_date','max')).reset_index()
    audit.to_csv(public/'capital_asof_audit.csv',index=False)
    js(public/'capital_source.json',dict(cached_parquet_sha256=CAPITAL_SHA,network_accessed=False,matched_event_not_after_prior=True,
        source_events_after_test_end=int(events.trade_date.gt(LAST).sum()),fallback_partitions_sha256=fallback_pins))
    values['trade_date']=values.trade_date.dt.strftime('%Y-%m-%d')
    return {day:rows.set_index('instrument_id').shares for day,rows in values.groupby('trade_date')}


def with_aliases(frame):
    frame=frame.copy();frame.trade_date=frame.trade_date.astype(str);frame['reference_alias_only']=False
    for old,new in old_baseline.ALIASES.items():
        if old=='sh.601313':
            extra=frame.loc[frame.instrument_id.eq(new)&frame.trade_date.lt(old_baseline.ALIAS_DATES[old])].copy();extra.instrument_id=old
            extra=extra.loc[~extra.trade_date.isin(frame.loc[frame.instrument_id.eq(old),'trade_date'])];frame=pd.concat([frame,extra],ignore_index=True)
        extra=frame.loc[frame.instrument_id.eq(old)&frame.trade_date.lt(old_baseline.ALIAS_DATES[old])].copy();extra.instrument_id=new;extra['reference_alias_only']=True
        extra=extra.loc[~extra.trade_date.isin(frame.loc[frame.instrument_id.eq(new),'trade_date'])];frame=pd.concat([frame,extra],ignore_index=True)
    return frame


def valid_book(book):
    if len(book)!=1000 or not book.index.is_unique or not (np.isfinite(book)&book.gt(0)).all() or not np.isclose(book.sum(),1.,atol=1e-10):
        raise ValueError('Full benchmark must have1000 unique finite positive normalized weights')


def build_baseline(public, private):
    panel=ENHANCEMENT/'data'/QUOTE_NAME;qm=json.loads((panel/'manifest.json').read_text())
    checked(OLD_BASE/'weekly_benchmark.parquet',OLD_BASKET_SHA)
    calendar=pd.read_csv(INCEPTION/'calendar.csv',dtype=str).trade_date
    dates=pd.Index(calendar.loc[calendar.between(FIRST,LAST)])
    # Calendar only: official index returns are never read by this input producer.
    weights=pd.read_parquet(INCEPTION/'complete_weight_snapshots.parquet',filters=[('index_code','=','000852'),('weight_as_of','<=',LAST)])
    _,coverage,temporary=load_event_inputs(INCEPTION,REPLICATION/'data/benchmark_v1/csi1000_temporary_events.csv')
    events,event_checks=event_inventory(INCEPTION,pd.Index(calendar),selected_snapshots(weights),REPLICATION/'data/official-csi-announcements-20261207')
    corrected=corrected_reviews(events,coverage,selected_snapshots(weights))
    early,early_checks=validated_reviews(INCEPTION,weights,REPLICATION/'data/early-provider-membership-v2',REPLICATION/'data/official-csi-announcements-20261207/2998.json',allow_exclusion_inference=True)
    temporary=temporary.loc[temporary.effective_date.le(LAST)]
    updates=schedule(dates,weights,{**corrected,**early},temporary)
    cap=capital_values_cached(updates,public);byupdate={u.day:u for u in updates}
    union=sorted(set().union(*(set(u.members) for u in updates)))
    capture=rebalance_dates(pd.Index(calendar),calendar.loc[calendar.ge('2020-01-01')].iloc[0],LAST)|{e.effective_date for e in events if '2020-01-01'<=e.effective_date<=LAST}
    fields=['trade_date','instrument_id','security_id','mark_close','pre_close','reference_proxy_return','price_treatment']
    book=None;last_close=pd.Series(dtype=float);previous_market=None;books=[];daily_checks=[];target_checks=[]
    years={x['year']:x for x in qm['years']}
    for year in range(2014,2027):
        p=panel/f'year={year}/data.parquet';checked(p,years[year]['sha256'])
        q=pd.read_parquet(p,columns=fields,filters=[('instrument_id','in',union+list(old_baseline.ALIASES.values()))])
        q=with_aliases(q);q=q.loc[q.trade_date.between(FIRST,LAST)]
        markets={d:g.set_index('instrument_id',verify_integrity=True) for d,g in q.groupby('trade_date')}
        if previous_market is not None:markets[previous_market[0]]=previous_market[1]
        for day in dates[(dates.str[:4] == str(year))]:
            quote=markets[day];u=byupdate.get(day)
            if u is not None:
                prior=markets[u.prior].mark_close.reindex(u.members)
                if not (np.isfinite(prior)&prior.gt(0)).all():raise ValueError('Missing benchmark prior mark '+day)
                last_close=prior.where(prior.gt(0)).combine_first(last_close).reindex(u.members)
                book=open_target(u,book,last_close,cap.get(u.prior))
                target_checks.append(dict(effective_date=day,reference_date=u.prior,source=u.source,members=len(book)))
            valid_book(book)
            if day==dates[0]:continue
            f=quote.reindex(book.index);r=f.reference_proxy_return
            valid=np.isfinite(r)&r.gt(-1)&f.mark_close.gt(0)&f.reference_alias_only.eq(False)
            if not valid.all():
                pd.DataFrame({'trade_date':day,'instrument_id':book.index[~valid]}).to_parquet(private/'failed_benchmark_legs.parquet',index=False)
                raise ValueError('Unknown reference proxy for benchmark legs '+day+' count='+str(int((~valid).sum())))
            if day in capture:
                b=book.rename('benchmark_weight').rename_axis('instrument_id').reset_index();b['security_id']=b.instrument_id.map(quote.security_id)
                if b.security_id.isna().any() or not b.security_id.is_unique:raise ValueError('Benchmark stable identity missing/duplicate '+day)
                books.append(b.assign(trade_date=day,weight_phase='reference_close',source_status='reconstructed',publication_before_execution_verified=False))
            # Same v7 reference_proxy base[:] =1, normalization and mark update, no return output.
            closing=book*(1+r);total_value=closing.sum();book=closing/total_value
            last_close=f.mark_close.combine_first(last_close)
            daily_checks.append(dict(trade_date=day,members=len(book),all_reference_returns_known=True,weight_sum=float(book.sum())))
        final=dates[(dates.str[:4] == str(year))][-1];previous_market=(final,markets[final]);print('BASKET',year,flush=True)
    full=pd.concat(books,ignore_index=True);original=pd.read_parquet(OLD_BASE/'weekly_benchmark.parquet')
    prefix=full.loc[full.trade_date.le(DEV_LAST)].reset_index(drop=True)
    pd.testing.assert_frame_equal(prefix,original,check_exact=True)
    test=full.loc[full.trade_date.ge(TEST_FIRST)].reset_index(drop=True)
    assert len(test)==98000 and test.trade_date.nunique()==98 and len(full)==355000
    full.to_parquet(private/'weekly_benchmark.parquet',index=False);test.to_parquet(private/'test_weekly_benchmark.parquet',index=False)
    shutil.copyfile(INCEPTION/'calendar.csv',private/'calendar.csv')
    pd.DataFrame({'trade_date':calendar.loc[calendar.between(TEST_FIRST,LAST)]}).to_csv(private/'test_calendar.csv',index=False)
    pd.DataFrame(daily_checks).to_csv(public/'daily_input_checks.csv',index=False)
    pd.DataFrame(target_checks).to_csv(public/'event_schedule.csv',index=False)
    event_checks.to_csv(public/'event_coverage.csv',index=False)
    test.groupby('trade_date').agg(members=('security_id','size'),weight_sum=('benchmark_weight','sum')).reset_index().to_csv(public/'test_decisions.csv',index=False)
    js(public/'temporary_coverage.json',dict(existing_ledger_events=2,existing_latest='2024-08-26',new_test_events=0,
        no_test_temporary_events_proven=False,extra_2026_snapshot_dates=['2026-06-15','2026-10-12','2026-10-19'],
        treatment='All existing dated snapshots and regular events follow original v7 rules. Missing temporary ledger coverage remains an explicit retrospective limitation, not an invented no-event assertion.'))
    js(private/'manifest.json',dict(protocol='single_final_weekly_benchmark_v1',authorization_protocol_sha256=FINAL_SHA,
        quote_manifest_sha256=digest(panel/'manifest.json'),development_source_sha256=OLD_BASKET_SHA,
        prefix_rows_exact=257000,weekly_benchmark_sha256=digest(private/'weekly_benchmark.parquet'),
        test_weekly_benchmark_sha256=digest(private/'test_weekly_benchmark.parquet'),calendar_sha256=digest(private/'calendar.csv'),
        strategy_outcomes_computed=False,reference_proxy_is_not_shareholder_wealth=True))
    return dict(rows=len(full),prefix_rows_exact=len(prefix),test_rows=len(test),test_decisions=test.trade_date.nunique(),
                test_sessions=459,test_first=TEST_FIRST,test_last=LAST,benchmark_daily_preflight_passed=True,
                official_index_returns_opened=False,strategy_outcomes_computed=False)


def build(kind):
    authorized();public,private=locations(kind);proto=public/'protocol.json'
    if not proto.exists():raise ValueError('Run --prepare before any build')
    if private.exists() or (public/'attempt.json').exists():raise FileExistsError('Immutable input build already attempted')
    plan=json.loads(proto.read_text())
    for name,sha in plan['source_pins'].items():checked(INDEX.parent/name,sha)
    js(public/'attempt.json',dict(protocol_sha256=digest(proto),source_code_sha256=digest(Path(__file__)),status='registered',strategy_outcomes_computed=False))
    try:
        if kind=='quotes':summary=build_quotes(public,private)
        else:
            private.mkdir(parents=True,exist_ok=False);summary=build_baseline(public,private)
        js(public/'summary.json',dict(summary,authorized_reserved_quote_access=True,strategy_outcomes_computed=False))
        payload=json.loads((private/'manifest.json').read_text());js(public/'private_manifest.json',payload)
        files={p.name:digest(p) for p in public.iterdir() if p.is_file() and p.name!='manifest.json'}
        interfaces={p.stem:dict(path=str(p.relative_to(INDEX)),sha256=digest(p)) for p in private.glob('*') if p.is_file()}
        js(public/'manifest.json',dict(protocol='single_final_input_release_v1',kind=kind,passed=True,authorization_protocol_sha256=FINAL_SHA,
            selected_candidate='hgb_mean_fast20',calendar_addendum_sha256=CALENDAR_ADDENDUM_SHA,
            strategy_outcomes_computed=False,files_sha256=files,
            private_interfaces=interfaces,private_panel_manifest_sha256=digest(private/'manifest.json'),
            years=payload.get('years',[]),
            source_code_sha256=digest(Path(__file__)),source_pins=plan['source_pins']))
        print('READY',kind,digest(public/'manifest.json'),flush=True)
    except Exception:
        (public/'failure.log').write_text(traceback.format_exc());raise


def check(kind):
    authorized();public,private=locations(kind);m=json.loads((public/'manifest.json').read_text());assert m['passed']
    for name,sha in m['files_sha256'].items():checked(public/name,sha)
    for item in m['private_interfaces'].values():checked(INDEX/item['path'],item['sha256'])
    pm=json.loads((private/'manifest.json').read_text())
    if kind=='quotes':
        for y in pm['years']:checked(private/f"year={y['year']}/data.parquet",y['sha256'])
        assert pm['prefix_partitions_byte_exact']==19 and pm['development_sessions']==4616
    else:
        original=pd.read_parquet(OLD_BASE/'weekly_benchmark.parquet');full=pd.read_parquet(private/'weekly_benchmark.parquet')
        pd.testing.assert_frame_equal(full.loc[full.trade_date.le(DEV_LAST)].reset_index(drop=True),original,check_exact=True)
        assert full.trade_date.nunique()==355
    print('CHECK PASS',kind,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['quotes','baseline'],required=True)
    a=p.add_mutually_exclusive_group(required=True);a.add_argument('--prepare',action='store_true');a.add_argument('--build',action='store_true');a.add_argument('--check',action='store_true')
    x=p.parse_args();(prepare if x.prepare else check if x.check else build)(x.kind)
