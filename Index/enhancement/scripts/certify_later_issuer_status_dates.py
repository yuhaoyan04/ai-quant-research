"""Corroborate an inconsistent original schedule with a later issuer original."""
import argparse
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_status_rules import later_issuer_implementation_date
from index_build.sources import digest


def run(base, census, sources, plan, output):
    if output.exists():raise ValueError('Use a fresh later-issuer date evidence packet')
    for p in [base,census,sources]:validate_files(p)
    config=json.loads(plan.read_text())
    if config['scope']!='retrospective_later_issuer_implementation_and_original_schedule_only':raise ValueError('Later issuer date plan scope changed')
    original=pd.read_csv(census/'parsed_contemporaneous_events.csv')
    receipts={r['id']:r for r in json.loads((sources/'receipts.json').read_text())}
    proofs=pd.read_csv(base/'official_effective_date_adjudications.csv').to_dict('records');reviews=[]
    for c in config['cases']:
        try:
            rows=original.loc[original.instrument_id.eq(c['instrument_id'])&original.article_code.eq(c['issuer_article'])&
                original.effective_date.eq(c['original_declared_effective_date'])]
            if rows.empty:raise ValueError('Original issuer/date interpretation absent')
            row=rows.iloc[0];path=Path(row.source_root)/'text'/(c['issuer_article']+'.txt')
            if digest(path)!=row.text_sha256 or row.is_st!=1:raise ValueError('Original issuer bytes or state changed')
            r=receipts[c['later_source_id']];text=sources/'text'/(r['id']+'.txt');pdf=sources/'original'/(r['id']+'.bin')
            if r['status']!='CAPTURED_NOT_ADMITTED' or r['document_format']!='PDF' or r['instrument_id']!=c['instrument_id']:
                raise ValueError('Actual later issuer original not captured')
            if digest(text)!=r['text_sha256'] or digest(pdf)!=r['document_sha256']:raise ValueError('Later issuer original changed')
            fact=later_issuer_implementation_date(path.read_text(),text.read_text(),c['instrument_id'],row.notice_date,
                r['notice_date'],c['original_declared_effective_date'])
            proofs.append(dict(instrument_id=c['instrument_id'],original_declared_effective_date=c['original_declared_effective_date'],
                source_article_codes=c['issuer_article'],source_original_notice_date=row.notice_date,
                source_id=r['id'],source_url=r['url'],source_document_sha256=r['document_sha256'],
                source_pdf_sha256=r['document_sha256'],source_text_sha256=r['text_sha256'],
                source_table='later_issuer_explicit_implementation_and_original_schedule',
                source_original_document_format='PDF',source_metadata_publication_date=r['notice_date'],
                source_is_retrospective_not_contemporaneous_receipt=True,
                effective_date_from_explicit_implementation_column=False,exchange_authority_verified=False,
                historical_order_receipt_proved=False,may_use_as_contemporaneous_signal_proof=False,**fact))
            status,reason='LATER_ISSUER_ACTUAL_IMPLEMENTATION_AND_ORIGINAL_SCHEDULE_VERIFIED',None
        except (ValueError,KeyError,OSError,TypeError) as exc:status,reason='LATER_ISSUER_DATE_REQUIRES_REVIEW',str(exc)
        reviews.append(dict(**c,status=status,review_reason=reason))
    frame=pd.DataFrame(proofs)
    if frame.duplicated(['instrument_id','original_declared_effective_date']).any():raise ValueError('Duplicate source date interpretation')
    output.mkdir(parents=True);frame.to_csv(output/'official_effective_date_adjudications.csv',index=False)
    pd.DataFrame(reviews).to_csv(output/'later_issuer_date_reviews.csv',index=False)
    write(output/'summary.json',dict(scope='retrospective_source_based_status_date_adjudications',adjudicated_cases=len(frame),
        statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in [base,census,sources]},source_plan_sha256=digest(plan),
        source_code_sha256=digest(Path(__file__))))
    (output/'source_code').mkdir()
    for p in [plan,Path(__file__),Path(__import__('index_build.history_status_rules',fromlist=['x']).__file__)]:
        (output/'source_code'/p.name).write_bytes(p.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Source-based status date evidence',len(frame),';',pd.DataFrame(reviews).status.value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['base','census','sources','plan','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.base,a.census,a.sources,a.plan,a.output)
