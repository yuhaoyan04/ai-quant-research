"""Recover archived issuer TEXT attachments served with a PDF MIME type.

Bytes and their real format are preserved; a content-type header alone never
turns plain text into a PDF or proves an unavailable original notice.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,build_opener,ProxyHandler
import re
import pandas as pd
from collect_full_history_evidence import write
from index_build.sources import digest
from audit_full_history import validate_files


def run(source,output):
    if output.exists():raise ValueError('Use fresh original-text attachment evidence')
    validate_files(source);output.mkdir(parents=True)
    for n in ['original','text']:(output/n).mkdir()
    docs=pd.read_csv(source/'document_receipts.csv');notices=pd.read_csv(source/'notices.csv');ids=set(docs.loc[docs.status.ne('CAPTURED'),'article_code'])
    n=notices.loc[notices.article_code.isin(ids)].drop_duplicates('article_code');n.to_csv(output/'notices.csv',index=False)
    def one(r):
        url=f'https://pdf.dfcfw.com/pdf/H2_{r.article_code}_1.pdf'
        try:
            response=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20);b=response.read()
            for encoding in ['utf-8-sig','gb18030']:
                try:text=b.decode(encoding);break
                except UnicodeDecodeError:continue
            else:raise ValueError('Not a supported original text encoding')
            if '<html' in text[:500].lower() or '<script' in text[:500].lower():raise ValueError('Portal HTML is not an issuer text attachment')
            if len(text)<100 or not any(v in text for v in ['公告','通报','决定']) or not any(v in text for v in ['股票','证券','上市']):raise ValueError('Not an issuer status bulletin')
            original=output/'original'/f'{r.article_code}.bin';txt=output/'text'/f'{r.article_code}.txt';original.write_bytes(b);txt.write_text(text)
            return dict(article_code=r.article_code,status='CAPTURED',document_format='TEXT',
                document_path=str(original.relative_to(output)),document_sha256=digest(original),document_url=url,
                pdf_url=None,pdf_sha256=None,text_sha256=digest(txt),server_content_type=response.headers.get('Content-Type'),
                encoding=encoding,source_grade='archived_issuer_original_text_attachment',original_bytes_preserved=True)
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    with ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(one,n.itertuples(index=False)))
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='original_issuer_text_attachments_not_pdf',source_manifest_sha256=digest(source/'manifest.json'),
        source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0,
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Recovered text attachments',pd.DataFrame(receipts).status.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
