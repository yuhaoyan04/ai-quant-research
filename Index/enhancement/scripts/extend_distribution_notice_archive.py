"""Recover omitted implementation-title variants from captured query pages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from urllib.request import Request,urlopen
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def run(source,output):
    if output.exists():raise ValueError('Use fresh omitted-title source archive')
    validate_files(source);known=set(pd.read_csv(source/'notices.csv').article_code)
    jobs=json.loads((source/'plan.json').read_text())['jobs'];rows=[]
    for job in jobs:
        code=job['instrument_id'][3:];year=job['year']
        for page in sorted((source/'queries').glob(f'{code}_{year}_*.json')):
            for n in json.loads(page.read_text()).get('data',{}).get('list',[]):
                if n['art_code'] in known or not re.search(r'(?:特别分红|利润分配方案|权益分派方案)实施公告',n['title']):continue
                if code not in {str(v['stock_code']) for v in n.get('codes',[])}:raise ValueError('Issuer metadata mismatch')
                day=n['notice_date'][:10]
                if not day.startswith(str(year)):raise ValueError('Unexpected source publication year')
                rows.append(dict(**job,article_code=n['art_code'],title=n['title'],notice_date=day,query_sha256=digest(page)))
    output.mkdir(parents=True);(output/'pdf').mkdir();(output/'text').mkdir()
    notices=pd.DataFrame(rows).drop_duplicates(['instrument_id','article_code']);notices.to_csv(output/'notices.csv',index=False)
    def one(r):
        url=f'https://pdf.dfcfw.com/pdf/H2_{r.article_code}_1.pdf'
        try:
            body=urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30).read()
            if not body.startswith(b'%PDF'):raise ValueError('Non-PDF issuer attachment')
            pdf=output/'pdf'/f'{r.article_code}.pdf';text=output/'text'/f'{r.article_code}.txt';pdf.write_bytes(body)
            subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True,capture_output=True)
            return dict(article_code=r.article_code,status='CAPTURED',document_url=url,document_sha256=digest(pdf),text_sha256=digest(text))
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:200])
    with ThreadPoolExecutor(max_workers=3) as pool:docs=list(pool.map(one,notices.itertuples(index=False)))
    pd.DataFrame(docs).to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='omitted_implementation_title_variants_from_existing_company_action_queries',
        documents=len(docs),statuses=pd.Series([r['status'] for r in docs],dtype=str).value_counts().to_dict(),
        no_new_unbounded_queries=True,new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(parent_source_manifest_sha256=digest(source/'manifest.json'),source_code_sha256=digest(Path(__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Previously omitted title variants',len(docs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['source','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
