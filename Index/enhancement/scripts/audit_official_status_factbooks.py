"""Find explicit exchange implementation dates for disputed issuer notices."""
import argparse
import json
from pathlib import Path

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_yearbooks import parse_sse_status_factbook
from index_build.sources import digest


def run(source,census,output):
    if output.exists():raise ValueError('Use a fresh official status-date audit')
    validate_files(source);validate_files(census)
    receipts=pd.read_csv(source/'document_receipts.csv');rows=[]
    for r in receipts.loc[receipts.status.eq('CAPTURED')].itertuples(index=False):
        text=source/'text'/f'{r.source_id}.txt';pdf=source/'pdf'/f'{r.source_id}.pdf'
        if digest(text)!=r.text_sha256 or digest(pdf)!=r.pdf_sha256:raise ValueError('Changed exchange factbook original')
        for item in parse_sse_status_factbook(text.read_text(),int(r.statistical_year)):
            rows.append(dict(**item,source_id=r.source_id,source_url=r.url,source_pdf_sha256=r.pdf_sha256,source_text_sha256=r.text_sha256))
    table=pd.DataFrame(rows);cases=pd.read_csv(census/'cases_requiring_review.csv')
    output.mkdir(parents=True);table.to_csv(output/'all_official_status_table_rows.csv',index=False)
    decisions=[];adjudications=[]
    for c in cases.itertuples(index=False):
        matches=table.loc[table.instrument_id.eq(c.instrument_id)&table.is_st.eq(c.document_is_st)].copy()
        distance=(pd.to_datetime(matches.effective_date)-pd.Timestamp(c.declared_effective_date)).dt.days
        matches=matches.loc[distance.between(-14,14)]
        values=set(matches.effective_date);status='NO_UNIQUE_OFFICIAL_IMPLEMENTATION_COLUMN'
        if len(values)==1:
            effective=next(iter(values));status='EXPLICIT_EXCHANGE_IMPLEMENTATION_DATE_FOUND'
            for r in matches.to_dict('records'):
                adjudications.append(dict(**r,original_declared_effective_date=c.declared_effective_date,
                    source_article_codes=c.article_codes,source_original_notice_date=c.latest_controlling_notice_date,
                    native_flag_used_to_choose_official_date=False,
                    historical_order_receipt_proved=False,may_use_as_contemporaneous_signal_proof=False))
        elif len(values)>1:status='OFFICIAL_IMPLEMENTATION_DATES_CONFLICT'
        decisions.append(dict(instrument_id=c.instrument_id,original_declared_effective_date=c.declared_effective_date,
            official_effective_dates=';'.join(sorted(values)),status=status,source_rows=len(matches),raw_status_changed=False))
    pd.DataFrame(adjudications).to_csv(output/'official_effective_date_adjudications.csv',index=False)
    d=pd.DataFrame(decisions);d.to_csv(output/'connection_decisions.csv',index=False)
    write(output/'summary.json',dict(scope='retrospective_explicit_exchange_status_dates_only',cases=len(d),
        statuses=d.status.value_counts().to_dict(),new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        native_flags_not_used_to_select_official_dates=True,administrative_dates_not_inferred_from_name_change=True,
        source_manifest_sha256=digest(source/'manifest.json'),census_manifest_sha256=digest(census/'manifest.json'),
        source_root=str(source),source_code_sha256=digest(Path(__file__)),
        parser_sha256=digest(Path(__import__('index_build.history_yearbooks',fromlist=['x']).__file__))))
    (output/'source_code').mkdir()
    for path in [Path(__file__),Path(__import__('index_build.history_yearbooks',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Official explicit status date columns',d.status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','census','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.source,a.census,a.output)
