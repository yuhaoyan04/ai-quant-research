"""Recover missed historical action/correction titles from already captured queries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def run(source,inventory,pending,output,already_recovered=(),additional_terms=()):
    if output.exists():raise ValueError('Use a fresh recovered issuer-title archive')
    for root in [source,inventory.parent,pending]:validate_files(root)
    cases=pd.read_csv(inventory);p=pd.read_csv(pending/'unresolved_reference_rows.csv')
    cases=cases.loc[pd.MultiIndex.from_frame(cases[['instrument_id','trade_date']]).isin(pd.MultiIndex.from_frame(p[['instrument_id','trade_date']]))]
    if not cases.trade_date.lt('2025-01-01').all():raise ValueError('Pre-2025 original recovery only')
    existing=pd.read_csv(source/'document_receipts.csv');captured=set(existing.loc[existing.status.eq('CAPTURED'),'article_code'])
    for root in already_recovered:
        validate_files(root);previous=pd.read_csv(root/'document_receipts.csv')
        captured.update(previous.loc[previous.status.eq('CAPTURED'),'article_code'])
    rows=[]
    for case in cases.itertuples(index=False):
        for page in sorted((source/'queries').glob(case.instrument_id[3:]+'_'+case.trade_date+'_*.json')):
            if page.name.endswith('.receipt.json'):continue
            receipt=json.loads(page.with_suffix('.receipt.json').read_text());query=receipt['params']
            if query['stock_list']!=case.instrument_id[3:] or query['end_time']!=case.trade_date:raise ValueError('Captured query identity/window mismatch')
            for item in json.loads(page.read_bytes())['data']['list']:
                day=item['notice_date'][:10]
                if not query['begin_time']<=day<=query['end_time']<'2025-01-01':raise ValueError('Query item outside historical boundary')
                if item['art_code'] in captured:continue
                if not any(word in item['title'] for word in ['股息','减资','开盘参考价','更正公告','补充说明公告',*additional_terms]):continue
                if case.instrument_id[3:] not in {str(v['stock_code']) for v in item.get('codes',[])}:raise ValueError('Issuer item identity differs')
                rows.append(dict(instrument_id=case.instrument_id,trade_date=case.trade_date,article_code=item['art_code'],
                    title=item['title'],notice_date=day,query_sha256=digest(page),
                    cancelled_source_title_retained='取消' in item['title'],automatic_admission=False))
    output.mkdir(parents=True)
    for name in ['pdf','text','source_code']:(output/name).mkdir()
    notices=pd.DataFrame(rows).drop_duplicates(['instrument_id','trade_date','article_code'])
    notices.to_csv(output/'notices.csv',index=False)
    def one(article):
        url=f'https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf'
        try:
            response=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25)
            body=response.read()
            if not body.startswith(b'%PDF'):raise ValueError('Not an original PDF')
            pdf=output/'pdf'/(article+'.pdf');text=output/'text'/(article+'.txt');pdf.write_bytes(body)
            process=subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True,capture_output=True)
            if b'Missing language pack' in process.stderr:raise ValueError('Missing PDF CJK mapping')
            return dict(article_code=article,status='CAPTURED',pdf_url=url,document_url=url,pdf_sha256=digest(pdf),
                document_sha256=digest(pdf),text_sha256=digest(text),http_status=response.status,final_url=response.url)
        except Exception as exc:return dict(article_code=article,status='FAILED',error=type(exc).__name__+': '+str(exc)[:180])
    with ThreadPoolExecutor(max_workers=3) as pool:receipts=list(pool.map(one,notices.article_code.unique()))
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    (output/'source_code'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(output/'summary.json',dict(scope='pre2025_missed_company_action_title_variants_from_captured_queries_only',
        selected_notices=len(notices),documents=len(receipts),statuses=pd.Series([r['status'] for r in receipts]).value_counts().to_dict(),
        new_fits=0,new_backtests=0,strategy_test_state='SEALED',no_new_announcement_queries=True,
        source_manifests={str(p):digest(p/'manifest.json') for p in [source,inventory.parent,pending,*already_recovered]},
        additional_title_terms=list(additional_terms)))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Recovered missed company-action titles',len(notices),'notices;',len(receipts),'PDFs',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','inventory','pending','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--already-recovered',type=Path,action='append',default=[])
    p.add_argument('--additional-title-term',action='append',default=[])
    a=p.parse_args();run(a.source,a.inventory,a.pending,a.output,a.already_recovered,a.additional_title_term)
