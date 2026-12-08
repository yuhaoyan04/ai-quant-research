"""Retry failed original issuer PDF captures; retain every failed attempt."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from collect_full_history_evidence import write
from index_build.sources import digest
from audit_full_history import validate_files


def run(sources,output):
    if output.exists():raise ValueError('Use a fresh original-document retry archive')
    output.mkdir(parents=True)
    for n in ['pdf','text']:(output/n).mkdir()
    targets=[]
    for root in sources:
        validate_files(root);docs=pd.read_csv(root/'document_receipts.csv');notices=pd.read_csv(root/'notices.csv')
        for article in docs.loc[docs.status.ne('CAPTURED'),'article_code']:
            row=notices.loc[notices.article_code.eq(article)].iloc[0]
            url=row.get('pdf_url') or f'https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf'
            targets.append(dict(article_code=article,pdf_url=url))
    targets=pd.DataFrame(targets).drop_duplicates('article_code');targets.to_csv(output/'targets.csv',index=False)
    def one(r):
        try:
            b=build_opener(ProxyHandler({})).open(Request(r.pdf_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
            if not b.startswith(b'%PDF'):raise ValueError('Not PDF')
            pdf=output/'pdf'/f'{r.article_code}.pdf';txt=output/'text'/f'{r.article_code}.txt';pdf.write_bytes(b)
            result=subprocess.run(['pdftotext','-layout',str(pdf),str(txt)],check=True,capture_output=True)
            if b'Missing language pack' in result.stderr:raise ValueError('CJK mappings absent')
            return dict(article_code=r.article_code,status='CAPTURED',pdf_url=r.pdf_url,pdf_sha256=digest(pdf),text_sha256=digest(txt))
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',pdf_url=r.pdf_url,error=type(e).__name__+': '+str(e)[:160])
    with ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(one,targets.itertuples(index=False)))
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='retry_original_status_documents_no_market_quotes',new_fits=0,new_backtests=0,
        source_manifests={str(p):digest(p/'manifest.json') for p in sources},source_code_sha256=digest(Path(__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print(pd.DataFrame(receipts).status.value_counts().to_dict(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
