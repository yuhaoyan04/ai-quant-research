"""Compose additional primary proofs without losing any unresolved historical row."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import pandas as pd

from index_build.sources import digest
from audit_full_history import validate_files
from build_clean_features import write


def merge(source,additional,output):
    if output.exists():raise ValueError('Use a new immutable repair audit')
    validate_files(source);meta=validate_files(additional)
    extra=pd.read_parquet(additional/'additional_reference_repairs.parquet')
    if extra.empty:raise ValueError('No additional verified events')
    if not extra.notice_date.le(extra.trade_date).all():raise ValueError('Issuer result is later than the next-session information convention')
    output.mkdir(parents=True)
    for p in source.iterdir():
        if p.is_file() and p.name not in ['manifest.json','summary.json','validated_reference_repairs.csv','validated_reference_repairs.parquet',
                                          'unresolved_reference_rows.csv','unresolved_by_year.csv','rights_formula_and_primary_proof.csv']:
            copy2(p,output/p.name)
    base=pd.read_parquet(source/'validated_reference_repairs.parquet');all_rows=pd.concat([base,extra],ignore_index=True)
    if all_rows.duplicated(['security_id','trade_date']).any():raise ValueError('Additional proofs duplicate admitted events')
    remaining=pd.read_csv(source/'unresolved_reference_rows.csv');keys=pd.MultiIndex.from_frame(extra[['security_id','trade_date']])
    before=len(remaining);remaining=remaining.loc[~pd.MultiIndex.from_frame(remaining[['security_id','trade_date']]).isin(keys)]
    if before-len(remaining)!=len(extra):raise ValueError('Some additional proofs do not resolve existing open rows')
    all_rows.to_parquet(output/'validated_reference_repairs.parquet',index=False);all_rows.to_csv(output/'validated_reference_repairs.csv',index=False)
    remaining.to_csv(output/'unresolved_reference_rows.csv',index=False)
    remaining.groupby(['exchange',remaining.trade_date.str[:4].rename('year'),'reason']).size().rename('rows').reset_index().to_csv(output/'unresolved_by_year.csv',index=False)
    rights=pd.read_csv(source/'rights_formula_and_primary_proof.csv').set_index(['instrument_id','trade_date'])
    for row in extra.itertuples(index=False):
        key=(row.instrument_id,row.trade_date)
        if key not in rights.index:raise ValueError('Unplanned rights case')
        rights.at[key,'primary_confirmed']=True
        for name in ['article_code','pdf_url','pdf_sha256','notice_date','text_sha256','terms_found']:rights.at[key,name]=getattr(row,name)
    rights.reset_index().to_csv(output/'rights_formula_and_primary_proof.csv',index=False)
    summary=json.loads((source/'summary.json').read_text());summary.update(validated_repairs=len(all_rows),remaining_unconfirmed=len(remaining),
        rights_primary_confirmed=int(rights.primary_confirmed.sum()),parent_audit_manifest_sha256=digest(source/'manifest.json'),
        additional_proof_manifest_sha256=digest(additional/'manifest.json'),same_day_results_admitted_for_next_session_only=True)
    write(output/'summary.json',summary)
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Validated repairs:',len(all_rows),'; unresolved:',len(remaining),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','additional','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();merge(a.source,a.additional,a.output)
