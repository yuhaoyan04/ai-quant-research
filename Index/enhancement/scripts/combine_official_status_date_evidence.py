"""Combine explicit exchange date columns and identity-bound regulatory notices."""
import argparse
from datetime import date
import json
from pathlib import Path

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_status_dates import explicit_regulatory_implementation_dates
from index_build.sources import digest


def run(factbook,regulatory,census,plan,output):
    if output.exists():raise ValueError('Use a fresh official status-date packet')
    for root in [factbook,regulatory,census]:validate_files(root)
    config=json.loads(plan.read_text())
    if config['scope']!='retrospective_exchange_implementation_date_identity_links_only':raise ValueError('Source-link plan scope changed')
    original=pd.read_csv(census/'parsed_contemporaneous_events.csv')
    receipts={r['id']:r for r in json.loads((regulatory/'receipts.json').read_text())}
    adjudications=pd.read_csv(factbook/'official_effective_date_adjudications.csv').to_dict('records')
    reviews=[]
    for c in config['cases']:
        try:
            rows=original.loc[original.instrument_id.eq(c['instrument_id'])&original.article_code.eq(c['issuer_article'])&
                original.effective_date.eq(c['original_declared_effective_date'])]
            if rows.empty:raise ValueError('No matching original issuer interpretation')
            r=rows.iloc[0];text=Path(r.source_root)/'text'/f"{c['issuer_article']}.txt"
            if digest(text)!=r.text_sha256:raise ValueError('Original identity text changed')
            receipt=receipts[c['official_source_id']]
            if receipt['status']!='CAPTURED_NOT_ADMITTED' or receipt['document_format']!='HTML' or receipt['instrument_id']!=c['instrument_id']:
                raise ValueError('Missing direct exchange notice source')
            if receipt.get('http_status')!=200 or receipt.get('final_url')!=receipt['url']:raise ValueError('Missing direct original HTTP response without redirect')
            body=regulatory/'text'/f"{c['official_source_id']}.txt";raw=regulatory/'original'/f"{c['official_source_id']}.bin"
            if digest(body)!=receipt['text_sha256'] or digest(raw)!=receipt['document_sha256']:raise ValueError('Official exchange notice bytes changed')
            evidence=explicit_regulatory_implementation_dates(text.read_text(),body.read_text(),c['instrument_id'],receipt['url'])
            delta=(date.fromisoformat(evidence['effective_date'])-date.fromisoformat(c['original_declared_effective_date'])).days
            if abs(delta)>14 or not r.notice_date<=evidence['effective_date']<'2025-01-01' or evidence['is_st']!=r.is_st:
                raise ValueError('Official date or state belongs to another event')
            adjudications.append(dict(instrument_id=c['instrument_id'],original_declared_effective_date=c['original_declared_effective_date'],
                source_article_codes=c['issuer_article'],source_original_notice_date=r.notice_date,
                source_id=c['official_source_id'],source_url=receipt['url'],
                source_pdf_sha256=None,source_document_sha256=receipt['document_sha256'],source_text_sha256=receipt['text_sha256'],
                source_original_document_format=receipt['document_format'],
                source_table='exchange_regulatory_notice_explicit_implementation',
                effective_date_from_explicit_implementation_column=False,
                source_is_retrospective_not_contemporaneous_receipt=True,
                source_metadata_publication_date=receipt['notice_date'],
                source_line='官方监管公告明确记载此前实施日期，身份由原发行人完整名称及代码关联。',
                historical_order_receipt_proved=False,may_use_as_contemporaneous_signal_proof=False,**evidence))
            status,reason='EXPLICIT_REGULATORY_IMPLEMENTATION_DATE_IDENTITY_VERIFIED',None
        except (ValueError,KeyError,TypeError,OSError) as exc:status,reason='REGULATORY_SOURCE_REQUIRES_REVIEW',str(exc)
        reviews.append(dict(instrument_id=c['instrument_id'],original_declared_effective_date=c['original_declared_effective_date'],status=status,review_reason=reason))
    output.mkdir(parents=True);a=pd.DataFrame(adjudications)
    if a.duplicated(['instrument_id','original_declared_effective_date']).any():raise ValueError('Conflicting or duplicate official date proof')
    a.to_csv(output/'official_effective_date_adjudications.csv',index=False)
    pd.DataFrame(reviews).to_csv(output/'new_regulatory_source_reviews.csv',index=False)
    write(output/'summary.json',dict(scope='retrospective_explicit_exchange_status_dates_only',adjudicated_cases=len(a),
        new_regulatory_source_decisions=pd.DataFrame(reviews).status.value_counts().to_dict(),
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',native_flags_not_used_to_select_official_dates=True,
        source_link_plan_sha256=digest(plan),source_manifests={str(p):digest(p/'manifest.json') for p in [factbook,regulatory,census]},
        source_code_sha256=digest(Path(__file__)),parser_sha256=digest(Path(__import__('index_build.history_status_dates',fromlist=['x']).__file__))))
    (output/'source_code').mkdir()
    for path in [Path(__file__),Path(__import__('index_build.history_status_dates',fromlist=['x']).__file__)]:
        (output/'source_code'/path.name).write_bytes(path.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Combined explicit exchange date evidence',len(a),'cases;',pd.DataFrame(reviews).status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['factbook','regulatory','census','plan','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.factbook,a.regulatory,a.census,a.plan,a.output)
