"""Verify bounded primary-source cross checks for ambiguous historical ST dates.

Explicit source facts, derived calendar dates and native flags remain distinct.
This creates certificates and a proposed correction ledger, not PIT receipts.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import unicodedata
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest
from index_paths import WORKSPACE


def compact(value):return re.sub(r'\s+','',unicodedata.normalize('NFKC',value))


def run(plan,output):
    if output.exists():raise ValueError('Use a fresh reviewed-date proof archive')
    config=json.loads(plan.read_text());output.mkdir(parents=True);(output/'extracted').mkdir()
    calendar=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    days=sorted(pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d'))
    documents={};proofs=[];rows=[]
    for job in config['events']:
        evidence=[]
        for check in job['checks']:
            root=Path(check['root']);article=check['article'];key=(str(root),article,check.get('extraction','layout'))
            if key not in documents:
                validate_files(root)
                if (root/'receipts.json').exists():
                    meta=next(r for r in json.loads((root/'receipts.json').read_text()) if r['id']==article)
                    if meta['status']!='CAPTURED_NOT_ADMITTED':raise ValueError('Uncaptured review original')
                    original=root/'original'/f'{article}.bin';original_sha=meta['document_sha256'];url=meta['url'];published=meta['notice_date']
                else:
                    meta=pd.read_csv(root/'document_receipts.csv').set_index('article_code').loc[article].to_dict()
                    if meta['status']!='CAPTURED':raise ValueError('Uncaptured issuer original')
                    relative=meta.get('document_path');relative=relative if isinstance(relative,str) else f'pdf/{article}.pdf'
                    original=root/relative;original_sha=meta.get('document_sha256')
                    if not isinstance(original_sha,str):original_sha=meta['pdf_sha256']
                    notices=pd.read_csv(root/'notices.csv');notice=notices.loc[notices.article_code.eq(article)].iloc[0]
                    published=str(notice.notice_date);url=meta.get('document_url')
                    if not isinstance(url,str):url=meta['pdf_url']
                if digest(original)!=original_sha:raise ValueError('Changed source original')
                if key[2]=='raw':
                    target=output/'extracted'/f'{article}.txt'
                    subprocess.run(['pdftotext','-raw',str(original),str(target)],check=True,capture_output=True)
                    content=target.read_text();text_sha=digest(target)
                else:
                    target=root/'text'/f'{article}.txt';text_sha=digest(target)
                    if text_sha!=meta['text_sha256']:raise ValueError('Changed source extraction')
                    content=target.read_text()
                documents[key]=(compact(content),original_sha,text_sha,url,published)
            text,original_sha,text_sha,url,published=documents[key]
            snippets=[]
            for expression in check['required_regex']:
                matches=list(re.finditer(expression,text))
                if len(matches)!=1:raise ValueError(f'Expected one literal proof match: {article}: {expression}: {len(matches)}')
                snippets.append(matches[0][0])
            evidence.append(dict(article_code=article,source_root=str(root),source_manifest_sha256=digest(root/'manifest.json'),
                source_url=url,notice_date=published,document_sha256=original_sha,text_sha256=text_sha,
                extraction_mode=key[2],verified_snippets=snippets,role=check['role']))
        effective=job['effective_date']
        if job.get('next_open_after'):
            actual=next(day for day in days if day>job['next_open_after'])
            if actual!=effective:raise ValueError('Calendar-derived effective date mismatch')
        if effective not in days:raise ValueError('Effective day is not an open session')
        rows.append(dict(instrument_id=job['instrument_id'],trade_date=job['native_transition_date'],
            verified_effective_date=effective,is_st=job['is_st'],evidence_grade=job['grade'],
            source_fact_known_by=max(e['notice_date'] for e in evidence),original_pit_receipt_proved=False,
            native_date_requires_correction=effective!=job['native_transition_date']))
        proofs.append(dict(**job,verified_evidence=evidence,original_pit_receipt_proved=False,financial_feature_admission=False))
    pd.DataFrame(rows).to_csv(output/'reviewed_status_certificates.csv',index=False)
    write(output/'verified_proof_steps.json',proofs)
    write(output/'summary.json',dict(reviewed_events=len(rows),native_transition_dates_requiring_correction=sum(r['native_date_requires_correction'] for r in rows),
        contemporaneous_direct=sum(r['evidence_grade']=='contemporaneous_primary_cross_check' for r in rows),
        reconstructed_or_retrospective=sum(r['evidence_grade']!='contemporaneous_primary_cross_check' for r in rows),
        automatic_source_typo_replacements=0,original_pit_receipt_proved=False,new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(plan_sha256=digest(plan),source_code_sha256=digest(Path(__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Verified source-reviewed ST dates',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.plan,a.output)
