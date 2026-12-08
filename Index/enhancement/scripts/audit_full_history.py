"""Audit every native historical stock row and propose evidence-backed reference repairs."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from index_build.history_quality import reference_from_terms
from index_build.sources import digest
from index_paths import ENHANCEMENT,WORKSPACE
from build_clean_features import checked_release,SOURCE,write


AS=WORKSPACE/'A-Share'
sys.path.insert(0,str(AS/'src'))
from quant_research.corporate_action_evidence import _schedules


def validate_files(root):
    manifest=json.loads((root/'manifest.json').read_text())
    for name,sha in manifest['files'].items():
        if digest(root/name)!=sha:raise ValueError(f'Changed external evidence {name}')
    return manifest


def primary_rights(row):
    corpus=AS/'data/processed/a_share_actions_v52';query=corpus/'queries'/f'{row.SECURITY_CODE}_{row.trade_date}.json'
    if not query.exists():return None
    notices=json.loads(query.read_text()).get('notices',[])
    numbers=[str(int(row.TOTAL_SHARES_BEFORE)),str(int(row.ISSUE_NUM)),f'{row.ISSUE_PRICE:g}']
    for notice in notices:
        if '配股' not in notice['title'] or not any(t in notice['title'] for t in ['结果','股份变动','上市']):continue
        article=notice['article_code'];meta=corpus/'pdf'/f'{article}.json';pdf=meta.with_suffix('.pdf');text=corpus/'text'/f'{article}.txt'
        if not all(p.exists() for p in [meta,pdf,text]):continue
        info=json.loads(meta.read_text())
        if not info.get('ok') or digest(pdf)!=info.get('sha256'):continue
        raw=text.read_text();compact=re.sub(r'[\s,，]','',raw)
        if all(n in compact for n in [row.SECURITY_CODE,*numbers]) and notice['notice_date']<=row.trade_date:
            return dict(article_code=article,pdf_url=info['url'],pdf_sha256=info['sha256'],
                        notice_date=notice['notice_date'],text_sha256=digest(text),terms_found=';'.join(numbers))
    return None


def audit(evidence,output):
    if output.exists():raise ValueError('Use a new audit snapshot')
    checked_release();external=validate_files(evidence);output.mkdir(parents=True)
    cols=['security_id','instrument_id','exchange','trade_date','available_date','session_id','observed_trade',
          'canonical_security_day','trade_status','is_st','open','high','low','close','pre_close','pct_chg',
          'volume','amount','qfq_return_1d','qfq_status','action_evidence']
    h=pd.read_parquet(SOURCE/'history.parquet',columns=cols)
    h.trade_date=h.trade_date.astype(str);h.available_date=h.available_date.astype(str)
    if h.trade_date.max()>='2025-01-01':raise ValueError('Reserved observations forbidden')
    if h.duplicated(['security_id','trade_date']).any():raise ValueError('Duplicate stable-ID date')
    h=h.sort_values(['security_id','session_id']).reset_index(drop=True)
    c=pd.read_parquet(AS/'data/a_share_full/calendar.parquet')
    days=pd.Index(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d')).sort_values()
    at=h.session_id.to_numpy(int)
    if not np.array_equal(days.to_numpy()[at],h.trade_date.to_numpy()):raise ValueError('Session/date mismatch')
    if not np.array_equal(days.to_numpy()[at+1],h.available_date.to_numpy()):raise ValueError('Available date mismatch')
    observed=h.observed_trade;price=h[['open','high','low','close']]
    geom=price.gt(0).all(axis=1)&np.isfinite(price).all(axis=1)&h.high.ge(price.max(axis=1))&h.low.le(price.min(axis=1))
    invalid=observed&(~geom|h.volume.lt(0)|h.amount.lt(0))
    h.loc[invalid].to_parquet(output/'invalid_raw_rows.parquet',index=False)
    if invalid.any() or not h.canonical_security_day.all():raise ValueError('Invalid raw fields or canonical identity')
    active=h.loc[observed].copy()
    active['previous_close']=active.groupby('security_id').close.shift()
    active['previous_date']=active.groupby('security_id').trade_date.shift()
    seeds=active.loc[active.qfq_status.eq('unconfirmed_action_break')&active.previous_close.isna()].copy()
    seeds[['security_id','instrument_id','trade_date','pre_close']].to_csv(output/'initial_observation_seeds.csv',index=False)
    unknown=active.loc[active.qfq_status.eq('unconfirmed_action_break')&active.previous_close.notna()].copy()
    if len(unknown)!=13931:raise ValueError('Native unresolved inventory changed')
    native=h.groupby([h.trade_date.str[:4].rename('year'),'exchange','qfq_status']).size().rename('rows').reset_index()
    native.to_csv(output/'native_inventory_by_year.csv',index=False)
    securities=h.groupby('security_id').agg(instrument_count=('instrument_id','nunique'),rows=('trade_date','size'),
        first=('trade_date','min'),last=('trade_date','max'),first_session=('session_id','min'),last_session=('session_id','max'))
    securities['missing_internal_sessions']=securities.last_session-securities.first_session+1-securities.rows
    securities.to_csv(output/'security_coverage.csv')
    aliases=h.groupby(['security_id','instrument_id']).agg(first=('trade_date','min'),last=('trade_date','max'),rows=('trade_date','size')).reset_index()
    aliases.to_csv(output/'identity_intervals.csv',index=False)
    gaps=h.loc[h.security_id.eq(h.security_id.shift())&h.session_id.sub(h.session_id.shift()).gt(1),['security_id','instrument_id','trade_date','session_id']].copy()
    gaps['prior_session']=h.session_id.shift().loc[gaps.index].to_numpy();gaps['missing_sessions']=gaps.session_id-gaps.prior_session-1
    gaps.to_csv(output/'internal_session_gaps.csv',index=False)
    coverage=pd.read_parquet(AS/'data/a_share_full/instrument_coverage.parquet')
    coverage['first_trade_date']=coverage.first_trade_date.astype(str)
    coverage=coverage.loc[coverage.first_trade_date.lt('2025-01-01')].copy()
    coverage['present_native_history']=coverage.instrument_id.isin(aliases.instrument_id)
    # Coverage is source metadata, not an exchange listing register or survival proof.
    coverage.to_csv(output/'source_security_inventory.csv',index=False)
    repairs=[];quote=pd.read_parquet(evidence/'bse_quotes.parquet')
    q=unknown.loc[unknown.instrument_id.str.startswith('bj')].merge(quote,on=['instrument_id','trade_date'],how='left',suffixes=('','_source'),validate='one_to_one')
    same=np.ones(len(q),dtype=bool)
    for name in ['open','high','low','close']:same &= np.isfinite(q[name+'_source'])&q[name].sub(q[name+'_source']).abs().le(1e-8)
    q['same_ohlc']=same
    q['reference_valid']=same&q.reference_consistent.fillna(False)&q.pre_close_source.gt(0)
    q['candidate_reference']=q.pre_close_source.where(q.reference_valid)
    q['identity_reference']=q.candidate_reference.sub(q.previous_close).abs().le(1e-8)
    q['published_reference_already_present']=q.pre_close.notna()
    q.to_csv(output/'bse_reference_crosscheck.csv',index=False)
    terms=pd.read_parquet(SOURCE/'evidence/dividend_events.parquet').rename(columns={'code':'instrument_id'})
    terms['trade_date']=terms.dividOperateDate
    supplement=pd.read_parquet(SOURCE/'evidence/supplemental_actions.parquet')
    schedules=_schedules(terms,supplement)
    for row in q.itertuples(index=False):
        if not row.reference_valid:continue
        reference=float(row.candidate_reference);proof=None
        if row.identity_reference:proof=dict(kind='dated_quote_identity_reference',action_source='none_required')
        else:
            for provider,events in schedules.get(row.instrument_id,{}).items():
                selected=[(d,v) for d,v in events if pd.Timestamp(row.previous_date)<d<=pd.Timestamp(row.trade_date)]
                if not selected or any(v is None for _,v in selected):continue
                expected=row.previous_close
                for d,values in selected:expected=reference_from_terms(expected,*values)
                if abs(expected-reference)<=.010001+2e-6*abs(row.previous_close):
                    proof=dict(kind='dated_quote_and_action_terms',action_source=provider,expected_reference=expected,
                               action_dates=','.join(str(d.date()) for d,_ in selected));break
        if proof:
            # A conflicting existing reference is not overwritten by a second vendor.
            if pd.notna(row.pre_close) and abs(row.pre_close-reference)>1e-8:continue
            repairs.append(dict(security_id=row.security_id,instrument_id=row.instrument_id,trade_date=row.trade_date,
                previous_close=row.previous_close,old_pre_close=row.pre_close,new_pre_close=reference,
                old_pct_chg=row.pct_chg,new_pct_chg=row.pct_chg_source,quote_sha256=row.source_sha256,**proof))
    rights=pd.read_parquet(evidence/'rights_actual.parquet')
    rights['trade_date']=rights.EX_DIVIDEND_DATE.str[:10]
    rights['instrument_id']=rights.SECUCODE.str[-2:].str.lower()+'.'+rights.SECURITY_CODE
    paired=unknown.merge(rights,on=['instrument_id','trade_date'],validate='many_to_one')
    paired['expected_reference']=(paired.previous_close+paired.actual_ratio*paired.ISSUE_PRICE)/(1+paired.actual_ratio)
    paired['formula_matches']=(paired.expected_reference-paired.pre_close).abs().le(.010001+2e-6*paired.previous_close.abs())
    rights_proofs=[]
    for row in paired.loc[paired.formula_matches&paired.valid_share_equation].itertuples(index=False):
        proof=primary_rights(row)
        rights_proofs.append(dict(instrument_id=row.instrument_id,trade_date=row.trade_date,actual_ratio=row.actual_ratio,
            nominal_entitlement=row.nominal_entitlement,expected_reference=row.expected_reference,
            published_reference=row.pre_close,primary_confirmed=bool(proof),**(proof or {})))
        if proof:
            repairs.append(dict(security_id=row.security_id,instrument_id=row.instrument_id,trade_date=row.trade_date,
                previous_close=row.previous_close,old_pre_close=row.pre_close,new_pre_close=row.pre_close,
                old_pct_chg=row.pct_chg,new_pct_chg=row.pct_chg,kind='actual_rights_primary_document',
                rights_actual_ratio=row.actual_ratio,rights_nominal_entitlement=row.nominal_entitlement,
                rights_price=row.ISSUE_PRICE,expected_reference=row.expected_reference,**proof))
    pd.DataFrame(rights_proofs).to_csv(output/'rights_formula_and_primary_proof.csv',index=False)
    repair=pd.DataFrame(repairs)
    if repair.duplicated(['security_id','trade_date']).any():raise ValueError('Conflicting repair keys')
    repair.to_parquet(output/'validated_reference_repairs.parquet',index=False)
    repair.to_csv(output/'validated_reference_repairs.csv',index=False)
    known=pd.MultiIndex.from_frame(repair[['security_id','trade_date']]);remaining=unknown.loc[~pd.MultiIndex.from_frame(unknown[['security_id','trade_date']]).isin(known)].copy()
    remaining['reason']=np.where(remaining.pre_close.isna(),'missing_reference',np.where(remaining.pre_close.sub(remaining.previous_close).abs().le(.010001),'reference_precision_or_small_action_unproved','nonidentity_action_unproved'))
    remaining.to_csv(output/'unresolved_reference_rows.csv',index=False)
    blocks=remaining.groupby(['exchange',remaining.trade_date.str[:4].rename('year'),'reason']).size().rename('rows').reset_index()
    blocks.to_csv(output/'unresolved_by_year.csv',index=False)
    summary=dict(scope='full_native_history_data_only_audit',first=h.trade_date.min(),last=h.trade_date.max(),
        rows=len(h),securities=int(h.security_id.nunique()),observed_rows=int(observed.sum()),invalid_raw_rows=0,
        initial_observations_misclassified_as_actions=len(seeds),
        initial_unconfirmed=len(unknown),validated_repairs=len(repair),remaining_unconfirmed=len(remaining),
        bse_quote_requests=external['planned_bse_securities'],bse_successful=external['successful_bse_securities'],
        bse_quote_ohlc_matches=int(same.sum()),bse_reference_consistent=int(q.reference_valid.sum()),
        rights_actual_ratio_matches=int(paired.formula_matches.sum()),rights_primary_confirmed=sum(r['primary_confirmed'] for r in rights_proofs),
        internal_missing_sessions=int(securities.missing_internal_sessions.sum()),
        source_instruments_absent_native=int((~coverage.present_native_history).sum()),
        complete_global_history_sealed=False,originals_overwritten=False,holdout_rows_decoded=0,new_fits=0,new_backtests=0,
        formal_trading_admission=False,financial_pit_proved=False,
        source_release_sha256=digest(SOURCE/'release.json'),evidence_manifest_sha256=digest(evidence/'manifest.json'),
        implementation_sha256=digest(Path(__file__)),spec_sha256=digest(ENHANCEMENT/'config/full-history-data-20261208.json'))
    write(output/'summary.json',summary)
    write(output/'manifest.json',dict(scope='full_native_history_audit_and_validated_repair_candidates',
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.evidence,a.output)
