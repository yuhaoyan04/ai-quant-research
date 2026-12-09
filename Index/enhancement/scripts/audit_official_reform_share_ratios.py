"""Check issuer floating-share ratios against an independent CSDC yearbook."""
import argparse
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import re
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_yearbooks import parse_csdc_bonus_table
from index_build.sources import digest


def source_ids(value):
    return [part.strip() for part in re.split(r'[;,]',str(value)) if part.strip()]


def issuer_document_bindings(event):
    articles=source_ids(event.get('holder_source_article_codes',''))
    originals=source_ids(event.get('holder_source_original_sha256',''))
    extracts=source_ids(event.get('holder_source_text_sha256',''))
    if not articles or not all(re.fullmatch(r'[a-f0-9]{64}',v) for v in originals+extracts):
        return set()
    if len(originals)==len(extracts)==1:
        originals*=len(articles)
        extracts*=len(articles)
    if not len(articles)==len(originals)==len(extracts):
        return set()
    return {(article.removeprefix('CNI'),raw,txt) for article,raw,txt in zip(articles,originals,extracts)}


def registration_match(candidates, issuer, event, target_day):
    """Choose a CSDC date without inspecting CSDC share ratios."""
    empty=candidates.iloc[0:0]
    if not len(issuer):
        return empty,'no_bound_issuer_plan'
    explicit=event.get('holder_record_date','')
    if not isinstance(explicit,str):
        explicit=''
    if explicit:
        record_day=date.fromisoformat(explicit)
        if (record_day>date.fromisoformat(target_day) or event.get('trade_date')!=target_day
                or issuer.instrument_id.nunique()!=1 or event.get('instrument_id')!=issuer.instrument_id.iloc[0]
                or not issuer.trade_date.eq(target_day).all()):
            return empty,'issuer_identity_or_registration_conflict'
        candidates=candidates.loc[candidates.registration_date.eq(explicit)]
        bindings=issuer_document_bindings(event)
        bonus=event.get('unambiguous_actual_bonus','')
        paid=event.get('status')=='UNAMBIGUOUS_FLOATING_SHARE_RATIO' and pd.notna(bonus) and str(bonus)!='' and Decimal(str(bonus))>0
        if paid and event.get('holder_new_shares_list_date')==target_day:
            for row in issuer.to_dict('records'):
                binding=(str(row.get('article_code','')).removeprefix('CNI'),row.get('pdf_sha256'),row.get('text_sha256'))
                if (binding not in bindings or pd.isna(row.get('actual_floating_bonus'))
                        or Decimal(str(row['actual_floating_bonus']))!=Decimal(str(bonus))):
                    continue
                dates=str(row.get('effective_dates',''))
                if dates.startswith('{'):
                    typed=json.loads(dates)
                    verified=(typed.get('record_date')==explicit and target_day in
                              [typed.get('ex_date'),typed.get('share_listing_date')])
                else:
                    # Historical issuers also have comma-separated literal dates. The
                    # separately typed, digest-bound event identifies the registration role.
                    values=dates.split(',')
                    verified=explicit in values and target_day in values
                if verified:
                    return candidates,'exact_issuer_registration_bound_to_plan'
    previous=issuer.previous_date.dropna()
    previous=previous.loc[previous.astype(str).ne('')]
    if previous.empty:
        return empty,'no_confirmed_registration_or_previous_trade'
    return candidates.loc[candidates.registration_date.gt(previous.min())],'strict_observation_window'


def run(source,holder_evidence,remaining,output):
    if output.exists():raise ValueError('Use fresh official share-ratio evidence')
    for root in [source,holder_evidence,remaining]:validate_files(root)
    receipt=pd.read_csv(source/'document_receipts.csv').set_index('source_id').loc['csdc-2006']
    if receipt.status!='CAPTURED':raise ValueError('CSDC original missing')
    path=source/'text/csdc-2006.txt'
    if digest(path)!=receipt.text_sha256:raise ValueError('Changed yearbook extraction')
    table=pd.DataFrame(parse_csdc_bonus_table(path.read_text()));output.mkdir(parents=True)
    table.to_csv(output/'all_primary_bonus_rows.csv',index=False)
    inventory=pd.read_csv(remaining/'remaining_unproved_connections.csv')
    holder=pd.read_csv(holder_evidence/'literal_actual_holder_terms.csv',float_precision='round_trip')
    events=pd.read_csv(holder_evidence/'event_decisions.csv',dtype=str,keep_default_na=False)
    if events.duplicated(['instrument_id','trade_date']).any():
        raise ValueError('Ambiguous holder event identity')
    events=events.set_index(['instrument_id','trade_date'],drop=False).to_dict('index')
    decisions=[];source_rows=[]
    for target in inventory.loc[inventory.trade_date.str.startswith('2006')].itertuples(index=False):
        issuer=holder.loc[holder.instrument_id.eq(target.instrument_id)&holder.trade_date.eq(target.trade_date)]
        dated=table.loc[table.instrument_id.eq(target.instrument_id)&table.registration_date.le(target.trade_date)]
        event=events.get((target.instrument_id,target.trade_date),{})
        dated,method=registration_match(dated,issuer,event,target.trade_date)
        source_rows.extend(dict(r,trade_date=target.trade_date) for r in dated.to_dict('records'))
        values=set(pd.to_numeric(dated.bonus_per_share));ratios=set(issuer.actual_floating_bonus.dropna())
        status='MISSING_DATED_ISSUER_OR_CSDC_RATIO'
        precision_tolerance=None
        if len(dated)>1:
            status='MULTIPLE_PRIMARY_RATIOS_NOT_AUTOMATICALLY_SUMMED'
        elif len(values)==len(ratios)==1:
            difference=abs(next(iter(values))-next(iter(ratios)))
            status='INDEPENDENT_PRIMARY_RATIO_CORROBORATES_ISSUER' if difference<=1e-10 else 'PRIMARY_HOLDER_SCOPE_OR_RATIO_CONFLICT_REQUIRES_REVIEW'
            tolerances=[]
            for row in issuer.itertuples(index=False):
                for term in json.loads(row.literal_share_terms_json):
                    if term.get('printed_decimal_places',0)<2 or abs(term['bonus']-next(iter(ratios)))>1e-12:continue
                    v=Decimal(term['printed_per_ten']);tolerances.append(float(Decimal(1).scaleb(v.as_tuple().exponent)/20))
            if tolerances:
                precision_tolerance=min(tolerances)
                if 1e-10<difference<=precision_tolerance:status='COMPATIBLE_AT_ISSUER_PRINTED_PRECISION_NOT_EXACT_RATIO_CERTIFICATION'
        elif len(values)>1 or len(ratios)>1:status='MULTIPLE_PRIMARY_RATIOS_NOT_AUTOMATICALLY_SUMMED'
        decisions.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,status=status,
            csdc_bonus_ratios=';'.join(map(str,sorted(values))),issuer_bonus_ratios=';'.join(map(str,sorted(ratios))),
            csdc_registration_dates=';'.join(sorted(dated.registration_date.unique())),
            registration_matching_method=method,
            issuer_displayed_half_quantum_per_share=precision_tolerance,exact_ratio_not_inferred_from_rounded_printing=True,
            cash_or_delivery_dates_inferred=False,raw_reference_changed=False,full_physical_account_admission=False))
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    pd.DataFrame(source_rows).to_csv(output/'matched_source_rows.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_primary_actual_floating_share_ratio_crosscheck_only',
        target_2006_connections=len(d),all_csdc_bonus_rows=len(table),statuses=d.status.value_counts().to_dict(),
        source_pdf_sha256=receipt.pdf_sha256,source_text_sha256=receipt.text_sha256,
        original_prices_changed=False,cash_or_share_delivery_certified=False,full_physical_account_admission=False,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in [source,holder_evidence,remaining]},
        source_code_sha256=digest(Path(__file__)),parser_sha256=digest(Path(__import__('index_build.history_yearbooks',fromlist=['x']).__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('CSDC independent share ratios',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','holder-evidence','remaining','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.source,a.holder_evidence,a.remaining,a.output)
