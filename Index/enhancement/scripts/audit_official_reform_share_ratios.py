"""Check issuer floating-share ratios against an independent CSDC yearbook."""
import argparse
from decimal import Decimal
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_yearbooks import parse_csdc_bonus_table
from index_build.sources import digest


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
    decisions=[];source_rows=[]
    for target in inventory.loc[inventory.trade_date.str.startswith('2006')].itertuples(index=False):
        issuer=holder.loc[holder.instrument_id.eq(target.instrument_id)&holder.trade_date.eq(target.trade_date)]
        dated=table.loc[table.instrument_id.eq(target.instrument_id)&table.registration_date.le(target.trade_date)]
        if len(issuer):dated=dated.loc[dated.registration_date.gt(issuer.previous_date.min())]
        else:dated=dated.iloc[0:0]  # Need an evidenced registration interval.
        source_rows.extend(dict(r,trade_date=target.trade_date) for r in dated.to_dict('records'))
        values=set(pd.to_numeric(dated.bonus_per_share));ratios=set(issuer.actual_floating_bonus.dropna())
        status='MISSING_DATED_ISSUER_OR_CSDC_RATIO'
        precision_tolerance=None
        if len(values)==len(ratios)==1:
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
