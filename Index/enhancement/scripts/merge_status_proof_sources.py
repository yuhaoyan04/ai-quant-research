"""Compose immutable status evidence from original issuer-announcement archives."""
import argparse
from pathlib import Path
from shutil import copy2
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def run(primary,supplement,output):
    if output.exists():raise ValueError('Use a fresh status evidence version')
    for root in [primary,supplement]:validate_files(root)
    output.mkdir(parents=True)
    for n in ['pdf','text']:(output/n).mkdir()
    copy2(primary/'native_transitions.csv',output/'native_transitions.csv')
    notices=[];documents=[]
    for root in [primary,supplement]:
        n=pd.read_csv(root/'notices.csv');d=pd.read_csv(root/'document_receipts.csv')
        if 'pdf_url' not in n:n['pdf_url']=n.article_code.map(d.set_index('article_code').pdf_url)
        notices.append(n)
        for r in d.loc[d.status.eq('CAPTURED')].itertuples(index=False):
            for folder,ext in [('pdf','pdf'),('text','txt')]:
                name=f'{r.article_code}.{ext}';target=output/folder/name
                if target.exists() and digest(target)!=digest(root/folder/name):raise ValueError('Conflicting issuer source identity')
                if not target.exists():copy2(root/folder/name,target)
            documents.append(r._asdict())
    n=pd.concat(notices,ignore_index=True).drop_duplicates(['instrument_id','trade_date','article_code'])
    n.to_csv(output/'notices.csv',index=False)
    pd.DataFrame(documents).drop_duplicates('article_code').to_csv(output/'document_receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='pre2025_status_original_issuer_sources',new_fits=0,new_backtests=0,
        parent_manifests={str(p):digest(p/'manifest.json') for p in [primary,supplement]},
        source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Combined original status PDFs',len(set(r['article_code'] for r in documents)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['primary','supplement','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.primary,a.supplement,a.output)
