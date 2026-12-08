"""Apply audited primary allocation fields while preserving every vendor version.

This produces an isolated field book, not a promoted strategy dataset or a
physical-account certification. Quoted prices are only compared, never changed;
stock and portfolio returns are not computed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.history_distributions import compose_distribution_fields
from index_build.sources import digest


def read_jsonl(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(base,reviewed,inventory,authorization,output):
    if output.exists():raise ValueError('Use a fresh adjudicated field book')
    a=json.loads(authorization.read_text());f=pd.read_csv(inventory,float_precision='round_trip')
    authorized_quality_historical_rows('{"rows":[]}',['rows'],f.trade_date.min(),f.trade_date.max(),a)
    validate_files(base);validate_files(reviewed);output.mkdir(parents=True)
    original=read_jsonl(base/'event_fields.jsonl');events={(r['instrument_id'],r['ex_date']):r for r in original}
    if len(events)!=len(original):raise ValueError('Duplicate base event keys')
    prior=[];changes=[]
    for r in read_jsonl(reviewed/'reviewed_actual_fields.jsonl'):
        key=(r['instrument_id'],r['ex_date'])
        if key not in events or not r['complete_dated_fields']:raise ValueError('Reviewed fields lack a valid base identity')
        previous=events[key];prior.append(previous)
        compared=['cash_per_share','bonus_per_share','registration_date','cash_payment_date','share_listing_date','share_credit_date']
        changed=[k for k in compared if previous.get(k)!=r.get(k)]
        updated=dict(previous);updated.update(r)
        updated.update(status='PRIMARY_ACTUAL_SHAREHOLDER_FIELDS_REVIEWED',primary_review_corroborated_existing_fields=not changed,
            share_tradable_not_before=max(filter(None,[r.get('share_listing_date'),r.get('share_credit_date')]),default=None) if r['bonus_per_share'] else None,
            full_physical_account_admission=False,quoted_reference_overridden=False)
        events[key]=updated
        changes.append(dict(instrument_id=r['instrument_id'],ex_date=r['ex_date'],prior_status=previous['status'],
            prior_fields_complete=bool(previous['complete_dated_fields']),changed_fields=';'.join(changed),
            primary_source_pdf_sha256=r['source_pdf_sha256'],all_original_vendor_observations_retained=True))
    bycode=defaultdict(list)
    for (code,day),r in events.items():bycode[code].append((day,r))
    decisions=[]
    for r in f.itertuples(index=False):
        eligible=[e for day,e in bycode[r.instrument_id] if r.previous_actual_date<day<=r.trade_date]
        expected=None;difference=None;reason=None
        if not eligible:status='NO_ACTION_RECORD_NOT_ZERO_PROOF'
        elif not all(e['complete_dated_fields'] for e in eligible):status='SOURCE_FIELDS_OR_DATES_REQUIRE_REVIEW'
        else:
            try:
                composed=compose_distribution_fields(r.previous_actual_close,eligible)
                expected=composed['theoretical_reference'];difference=r.quoted_pre_close-expected
                status='CROSS_CHECKED_TERMS_EXPLAIN_REFERENCE' if abs(difference)<=.010001+2e-6*abs(r.previous_actual_close) else 'CROSS_CHECKED_ACTUAL_TERMS_QUOTED_REFERENCE_DIFFERS'
            except ValueError as error:status='ENTITLEMENT_SEQUENCE_REQUIRES_REVIEW';reason=str(error)
        decisions.append(dict(instrument_id=r.instrument_id,trade_date=r.trade_date,previous_actual_date=r.previous_actual_date,
            previous_actual_close=r.previous_actual_close,quoted_pre_close=r.quoted_pre_close,dated_records=len(eligible),
            theoretical_reference=expected,reference_difference=difference,status=status,review_reason=reason,
            full_physical_account_admission=False,reference_override_admitted=False))
    e=pd.DataFrame(events.values());d=pd.DataFrame(decisions)
    e.to_json(output/'event_fields.jsonl',orient='records',lines=True,force_ascii=False);e.to_csv(output/'event_fields.csv',index=False)
    pd.DataFrame(prior).to_json(output/'superseded_field_records.jsonl',orient='records',lines=True,force_ascii=False)
    pd.DataFrame(changes).to_csv(output/'primary_field_adjudications.csv',index=False);d.to_csv(output/'connection_decisions.csv',index=False)
    write(output/'summary.json',dict(scope='authorized_isolated_primary_adjudicated_company_action_field_book',events=len(e),event_statuses=e.status.value_counts().to_dict(),
        connections=len(d),connection_statuses=d.status.value_counts().to_dict(),primary_reviewed_events=len(changes),
        primary_reviews_resolving_incomplete_fields=sum(not r['prior_fields_complete'] for r in changes),
        original_blanks_preserved=True,all_vendor_observation_versions_retained_in_base=True,
        full_physical_account_admission=False,stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,
        new_fits=0,new_backtests=0,strategy_outcomes_evaluated=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in [base,reviewed]},
        inventory_sha256=digest(inventory),authorization_sha256=digest(authorization),source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Primary-adjudicated action fields',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','reviewed','inventory','authorization','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.base,a.reviewed,a.inventory,a.authorization,a.output)
