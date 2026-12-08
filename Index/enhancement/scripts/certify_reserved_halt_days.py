"""Certify missing calendar sessions using issuer halt and resumption dates only."""
import argparse
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd
from index_build.history_status import explicit_stock_dates
from index_build.history_risk_status import risk_status_events
from index_build.sources import digest
from index_paths import WORKSPACE
from collect_full_history_evidence import write
from audit_full_history import validate_files


def run(source,quality,crosswalk,baseline,output,supplement=None):
    if output.exists():raise ValueError('Use a new immutable halt-date certificate archive')
    roots=[source,quality,crosswalk,baseline]+([supplement] if supplement else [])
    for root in roots:validate_files(root)
    output.mkdir(parents=True)
    links=pd.read_csv(crosswalk/'verified_code_pairs.csv',dtype=str);aliases=dict(zip(links.new_code,links.old_code))
    # These two first-warning originals explicitly identify both issuers and
    # their historical codes; the source receipt is separately pinned below.
    scope=json.loads((baseline/'normal_status_scope.json').read_text())
    known={r['historical_code'] for r in scope['warning_notices']}
    if not {'835305','839680'}.issubset(known):raise ValueError('Initial BSE issuer-identity proof changed')
    aliases.update({'920305':'835305','920680':'839680'})
    n=pd.read_csv(source/'notices.csv');d={}
    for root in [source]+([supplement] if supplement else []):
        for meta in pd.read_csv(root/'document_receipts.csv').itertuples(index=False):
            if meta.status=='CAPTURED':d[meta.article_code]=(root,meta)
    extra=pd.read_csv(supplement/'notices.csv') if supplement else n.iloc[:0]
    c=pd.read_parquet(WORKSPACE/'A-Share/data/a_share_full/calendar.parquet',columns=['cal_date','is_open']);sessions=pd.Index(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date']).dt.strftime('%Y-%m-%d')).sort_values()
    intervals=[];ledger=[];unproved=[]
    for (code,resume,first,count),g in n.groupby(['instrument_id','trade_date','first_missing','missing_sessions']):
        starts=[];ends=[]
        if supplement:g=pd.concat([g,extra.loc[extra.instrument_id.eq(code)&extra.notice_date.le(resume)]],ignore_index=True).drop_duplicates('article_code')
        for notice in g.itertuples(index=False):
            if notice.article_code not in d:continue
            root,meta=d[notice.article_code];pdf=root/'pdf'/f'{notice.article_code}.pdf';text=root/'text'/f'{notice.article_code}.txt'
            if digest(pdf)!=meta.pdf_sha256 or digest(text)!=meta.text_sha256:raise ValueError('Gap original issuer document changed')
            t=text.read_text();head=unicodedata.normalize('NFKC',t.split('\f',1)[0]);codes={code[3:],aliases.get(code[3:],code[3:])}
            if not any(re.search(r'(?<!\d)'+v+r'(?!\d)',head) for v in codes):continue
            proof=dict(article_code=notice.article_code,pdf_sha256=meta.pdf_sha256,pdf_url=meta.pdf_url,notice_date=notice.notice_date)
            if notice.notice_date<=first and first in explicit_stock_dates(t,'停牌'):starts.append(proof)
            resumption=resume in explicit_stock_dates(t,'复牌')
            if not resumption:resumption=any(e['effective_date']==resume and e['listing_state']=='DELISTING_PERIOD' for e in risk_status_events(t,notice.notice_date))
            if notice.notice_date<=resume and resumption:ends.append(proof)
        if not starts or not ends:
            unproved.append(dict(instrument_id=code,resume=resume,first_missing=first,missing_sessions=count,halt_proved=bool(starts),resumption_proved=bool(ends)));continue
        start=sorted(starts,key=lambda x:x['notice_date'])[-1];end=sorted(ends,key=lambda x:x['notice_date'])[0]
        days=sessions[(sessions>=first)&(sessions<resume)]
        if len(days)!=int(count):raise ValueError('Halt certificate calendar count mismatch')
        evidence_id=start['article_code']+':'+end['article_code']
        intervals.append(dict(instrument_id=code,first_missing=first,resume=resume,missing_sessions=int(count),evidence_id=evidence_id,
            halt_notice_date=start['notice_date'],halt_pdf_url=start['pdf_url'],halt_pdf_sha256=start['pdf_sha256'],
            resume_notice_date=end['notice_date'],resume_pdf_url=end['pdf_url'],resume_pdf_sha256=end['pdf_sha256'],
            proof_basis='original_issuer_announcements',original_pit_receipt_proved=False))
        for day in days:ledger.append(dict(security_id=code,instrument_id=code,trade_date=day,evidence_id=evidence_id,evidence_verified=True,
            observed_quote=False,execution_allowed=False))
    pd.DataFrame(intervals).to_csv(output/'verified_halt_intervals.csv',index=False);pd.DataFrame(ledger).to_csv(output/'verified_halt_days.csv',index=False);pd.DataFrame(unproved).to_csv(output/'unproved_intervals.csv',index=False)
    expected=sum(pd.read_csv(quality/f'raw-{y}-internal-gaps.csv').missing_sessions.sum() for y in [2025,2026])
    write(output/'summary.json',dict(verified_intervals=len(intervals),verified_missing_sessions=len(ledger),
        remaining_missing_sessions=int(expected-len(ledger)),unproved_intervals=len(unproved),observed_quotes_created=0,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_manifests={str(p):digest(p/'manifest.json') for p in roots},source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Reserved halt days proved',len(ledger),'remaining',int(expected-len(ledger)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','quality','crosswalk','baseline','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--supplement',type=Path)
    a=p.parse_args();run(a.source,a.quality,a.crosswalk,a.baseline,a.output,a.supplement)
