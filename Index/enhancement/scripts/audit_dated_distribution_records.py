"""Check distribution dates and quoted references, never calculate strategy returns."""
import argparse
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_distributions import distribution_terms,compose_distribution_fields
from index_build.sources import digest


def run(source,inventory,output):
    if output.exists():raise ValueError('Use a fresh distribution-field audit')
    validate_files(source);output.mkdir(parents=True)
    f=pd.read_csv(inventory,float_precision='round_trip');cache={};records=[];decisions=[]
    for r in f.itertuples(index=False):
        first=int(r.previous_actual_date[:4]);last=int(r.trade_date[:4]);eligible=[];coverage=True;files=[]
        for year in range(first,last+1):
            key=(r.instrument_id,year)
            if key not in cache:
                path=source/'records'/f'{r.instrument_id}_{year}.json'
                if not path.exists():cache[key]=None
                else:
                    raw=json.loads(path.read_text());parsed=[]
                    if raw.get('status')=='CAPTURED':
                        for row in raw['rows']:
                            if len(row)!=len(raw['fields']):raise ValueError('Malformed distribution source row')
                            values=dict(zip(raw['fields'],row));terms=distribution_terms(values)
                            parsed.append(terms)
                            records.append(dict(instrument_id=r.instrument_id,source_year=year,source_file_sha256=digest(path),
                                **terms,source_record_json=json.dumps(values,ensure_ascii=False)))
                    cache[key]=dict(status=raw['status'],terms=parsed,sha=digest(path))
            available=cache[key]
            if available is None or available['status']=='FAILED':coverage=False;continue
            files.append(available['sha'])
            eligible.extend(t for t in available['terms'] if t['ex_date'] is not None and r.previous_actual_date<t['ex_date']<=r.trade_date)
        expected=None;difference=None;reason=None;shares=None;cash=None
        if not coverage:status='SOURCE_YEAR_COVERAGE_INCOMPLETE'
        elif not eligible:status='NO_DATED_DISTRIBUTION_RECORD_NOT_ZERO_PROOF'
        elif not all(t['complete_dated_fields'] for t in eligible):status='DISTRIBUTION_FIELDS_OR_PAYMENT_DELIVERY_DATES_INCOMPLETE'
        else:
            try:
                composed=compose_distribution_fields(r.previous_actual_close,eligible)
                expected=composed['theoretical_reference'];difference=r.quoted_pre_close-expected
                shares=composed['shares_per_initial_share'];cash=composed['cash_receivable_per_initial_share']
                status='DATED_TERMS_EXPLAIN_QUOTED_REFERENCE' if abs(difference)<=.010001+2e-6*abs(r.previous_actual_close) else 'COMPLETE_DATED_FIELDS_REFERENCE_DIFFERS_REQUIRES_REVIEW'
            except ValueError as e:status='ENTITLEMENT_SEQUENCE_REQUIRES_REVIEW';reason=str(e)
        decisions.append(dict(security_id=r.security_id,instrument_id=r.instrument_id,trade_date=r.trade_date,
            previous_actual_date=r.previous_actual_date,previous_actual_close=r.previous_actual_close,
            quoted_pre_close=r.quoted_pre_close,theoretical_reference=expected,reference_difference=difference,
            shares_per_initial_share=shares,cash_receivable_per_initial_share=cash,dated_records=len(eligible),
            source_year_coverage_complete=coverage,status=status,review_reason=reason,
            source_record_sha256=';'.join(files),automatic_price_overrides=0,full_physical_account_admission=False))
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    parsed=pd.DataFrame(records);parsed.to_parquet(output/'distribution_fields.parquet',index=False)
    parsed.to_csv(output/'distribution_fields.csv',index=False)
    write(output/'summary.json',dict(scope='isolated_company_action_field_and_reference_checks',connections=len(d),decisions=d.status.value_counts().to_dict(),
        source_distribution_records=len(parsed),payment_and_share_listing_dates_preserved=True,empty_responses_not_zero_proof=True,
        reference_price_tolerance_yuan=.010001,full_physical_entitlements_certified=False,
        stock_or_portfolio_returns_computed=0,new_fits=0,new_backtests=0,factor_or_label_columns_decoded=0,strategy_outcomes_evaluated=0,strategy_test_state='SEALED',
        source_manifest_sha256=digest(source/'manifest.json'),inventory_sha256=digest(inventory),
        source_code_sha256=digest(Path(__file__)),terms_code_sha256=digest(Path(__import__('index_build.history_distributions',fromlist=['x']).__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Dated distribution-field audit',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','inventory','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.source,a.inventory,a.output)
