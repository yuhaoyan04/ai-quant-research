"""Recover original dated CNINFO HTML notices that were incorrectly requested as PDFs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from index_build.announcement_text import announcement_html_text
from index_build.sources import digest
from collect_full_history_evidence import write
from audit_full_history import validate_files


def run(source,output):
    if output.exists():raise ValueError('Use a new immutable HTML notice archive')
    validate_files(source);output.mkdir(parents=True)
    for n in ['html','text']:(output/n).mkdir()
    d=pd.read_csv(source/'document_receipts.csv');n=pd.read_csv(source/'notices.csv');ids=set(d.loc[d.status.ne('CAPTURED'),'article_code'])
    n=n.loc[n.article_code.isin(ids)].drop_duplicates('article_code');n=n.loc[n.pdf_url.str.endswith('.html')].copy();n.to_csv(output/'notices.csv',index=False)
    def one(row):
        try:
            if not row.pdf_url.startswith('https://static.cninfo.com.cn/finalpage/') or not row.notice_date<'2025-01-01':raise ValueError('Not bounded original CNINFO HTML')
            b=build_opener(ProxyHandler({})).open(Request(row.pdf_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read();text=announcement_html_text(b)
            if row.notice_date not in text:raise ValueError('Original announcement publication date absent')
            path=output/'html'/f'{row.article_code}.html';path.write_bytes(b);txt=output/'text'/f'{row.article_code}.txt';txt.write_text(text)
            return dict(article_code=row.article_code,status='CAPTURED',document_format='HTML',document_path=str(path.relative_to(output)),
                document_url=row.pdf_url,document_sha256=digest(path),pdf_url=None,pdf_sha256=None,text_sha256=digest(txt),primary_source=True)
        except Exception as e:return dict(article_code=row.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    with ThreadPoolExecutor(max_workers=4) as pool:r=list(pool.map(one,n.itertuples(index=False)))
    pd.DataFrame(r).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='original_historical_status_announcement_html',parent_manifest_sha256=digest(source/'manifest.json'),
        source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0,
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print(pd.DataFrame(r).status.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
