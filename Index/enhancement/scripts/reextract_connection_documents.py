"""Re-extract original PDF bytes after installing Poppler's CJK character maps."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import pandas as pd

from index_build.sources import digest
from audit_full_history import validate_files
from collect_full_history_evidence import write


def run(source,output):
    if output.exists():raise ValueError('Use a new immutable extraction directory')
    validate_files(source);output.mkdir(parents=True)
    cmap=Path('/usr/share/poppler/cidToUnicode/Adobe-GB1')
    if not cmap.is_file():raise ValueError('Install poppler-data; Adobe-GB1 mappings are required')
    receipts=pd.read_csv(source/'document_receipts.csv');receipts=receipts.loc[receipts.status.eq('CAPTURED')]
    def one(row):
        pdf=source/'pdf'/f'{row.article_code}.pdf';text=output/f'{row.article_code}.txt'
        if digest(pdf)!=row.pdf_sha256:raise ValueError('Issuer PDF changed')
        result=subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True,capture_output=True)
        if b'Missing language pack' in result.stderr:raise ValueError('Incomplete PDF character mappings')
        value=text.read_text();old=(source/'text'/f'{row.article_code}.txt').read_text()
        return dict(article_code=row.article_code,pdf_sha256=row.pdf_sha256,text_sha256=digest(text),
            old_cjk_characters=len(re.findall('[\u4e00-\u9fff]',old)),new_cjk_characters=len(re.findall('[\u4e00-\u9fff]',value)),
            text_changed=value!=old)
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(one,receipts.itertuples(index=False)))
    pd.DataFrame(rows).to_csv(output/'receipts.csv',index=False)
    write(output/'manifest.json',dict(scope='source_pdf_reextraction_not_data_fitting',
        poppler_data_version=subprocess.run(['dpkg-query','-W','-f=${Version}','poppler-data'],check=True,capture_output=True,text=True).stdout,
        adobe_gb1_sha256=digest(cmap),source_manifest_sha256=digest(source/'manifest.json'),source_code_sha256=digest(Path(__file__)),
        new_fits=0,new_backtests=0,files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Re-extracted original PDFs:',len(rows),'; text changed:',sum(r['text_changed'] for r in rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
