"""Retrieve independent-census implementation notices using logical source overlays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.announcement_text import announcement_html_text
from index_build.sources import digest


def run(census,sources,output):
    if output.exists():raise ValueError('Use a fresh census document archive')
    validate_files(census);output.mkdir(parents=True)
    for folder in ['original','text']:(output/folder).mkdir()
    f=pd.read_csv(census/'unique_notices.csv',dtype={'stock_code':str})
    f=f.loc[f.stock_code.str.match(r'^[036]\d{5}$',na=False)].copy()
    include=f.title.str.contains('撤销|撤消|实施|实行|恢复正常交易|恢复上市',regex=True)&~f.title.str.contains('可能|申请|提示|进展|核查|意见|审计|风险报告|专项|年度报告|半年度|季度',regex=True)
    f['selected_for_effective_event_review']=include
    f.to_csv(output/'title_selection_ledger.csv',index=False);f=f.loc[include].copy()
    f['instrument_id']=f.stock_code.map(lambda s:('sh.' if s.startswith('6') else 'sz.')+s)
    known={}
    for root in sources:
        d=pd.read_csv(root/'document_receipts.csv')
        for row in d.loc[d.status.eq('CAPTURED')].itertuples(index=False):known[row.article_code]=str(root)
    f['source_root']=f.article_code.map(known);f.to_csv(output/'notices.csv',index=False)
    new=f.loc[f.source_root.isna()].copy();results=[]
    def one(r):
        try:
            body=build_opener(ProxyHandler({})).open(Request(r.document_url,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
            original=output/'original'/f'{r.article_code}.bin';text=output/'text'/f'{r.article_code}.txt';original.write_bytes(body)
            if body.startswith(b'%PDF'):
                fmt='PDF';p=subprocess.run(['pdftotext','-layout',str(original),str(text)],check=True,capture_output=True)
                if b'Missing language pack' in p.stderr:raise ValueError('CJK mapping absent')
            elif body.lstrip().startswith(b'<'):
                fmt='HTML';text.write_text(announcement_html_text(body))
            else:
                fmt='TEXT'
                for encoding in ['utf-8-sig','gb18030']:
                    try:content=body.decode(encoding);break
                    except UnicodeDecodeError:continue
                else:raise ValueError('Unknown original encoding')
                text.write_text(content)
            if len(text.read_text())<50:raise ValueError('Empty issuer attachment')
            return dict(article_code=r.article_code,status='CAPTURED',document_format=fmt,document_path=str(original.relative_to(output)),document_url=r.document_url,document_sha256=digest(original),text_sha256=digest(text),pdf_url=r.document_url if fmt=='PDF' else None,pdf_sha256=digest(original) if fmt=='PDF' else None)
        except Exception as e:return dict(article_code=r.article_code,status='FAILED',error=type(e).__name__+': '+str(e)[:160])
    print('Independent census:',len(f),'selected;',len(new),'new original documents',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,result in enumerate(pool.map(one,new.itertuples(index=False))):
            results.append(result)
            if n%50==0:print('Census original documents',n+1,'/',len(new),flush=True)
    pd.DataFrame(results,columns=['article_code','status','document_format','document_path','document_url','document_sha256','text_sha256','pdf_url','pdf_sha256','error']).to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(selected_notices=len(f),known_source_notices=int(f.source_root.notna().sum()),new_originals=len(new),failed_documents=sum(r['status']=='FAILED' for r in results),new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(source_manifests={str(p):digest(p/'manifest.json') for p in [census,*sources]},source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['census','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',type=Path,action='append',default=[])
    a=p.parse_args();run(a.census,a.source,a.output)
