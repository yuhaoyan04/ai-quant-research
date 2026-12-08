"""Combine independently audited field receipts without changing their evidence."""
import argparse
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.sources import digest


def run(sources,authorization,output):
    if output.exists():raise ValueError('Use fresh combined reviewed field evidence')
    rows=[];summaries=[]
    for root in sources:
        validate_files(root);summary=json.loads((root/'summary.json').read_text())
        if summary['new_fits'] or summary['new_backtests'] or summary['strategy_test_state']!='SEALED' or summary['full_physical_account_admission']:
            raise ValueError('Input is not isolated field-only evidence')
        summaries.append(summary)
        for line in (root/'reviewed_actual_fields.jsonl').read_text().splitlines():
            if line.strip():
                r=json.loads(line)
                if not r['complete_dated_fields']:raise ValueError('Cannot admit incomplete reviewed fields')
                rows.append(dict(r,reviewed_source_manifest_sha256=digest(root/'manifest.json')))
    f=pd.DataFrame(rows)
    if f.duplicated(['instrument_id','ex_date']).any():raise ValueError('Overlapping reviews require explicit adjudication')
    authorized_quality_historical_rows('{"rows":[]}',['rows'],f.ex_date.min(),f.ex_date.max(),json.loads(authorization.read_text()))
    output.mkdir(parents=True);f.to_csv(output/'reviewed_actual_fields.csv',index=False)
    f.to_json(output/'reviewed_actual_fields.jsonl',orient='records',lines=True,force_ascii=False)
    write(output/'summary.json',dict(scope='combined_independently_audited_primary_distribution_fields',events=len(f),
        statuses={'PRIMARY_ACTUAL_SHAREHOLDER_FIELDS_REVIEWED':len(f)},
        source_annotation_hashes={root.name:digest(root/'manifest.json') for root in sources},
        reviewed_fields_do_not_replace_original_vendor_rows=True,full_physical_account_admission=False,
        stock_or_portfolio_returns_computed=0,factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,
        strategy_test_state='SEALED',authorization_sha256=digest(authorization),source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(source_manifests={str(root):digest(root/'manifest.json') for root in sources},
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Combined reviewed distribution fields',len(f),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,action='append',required=True)
    p.add_argument('--authorization',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.source,a.authorization,a.output)
