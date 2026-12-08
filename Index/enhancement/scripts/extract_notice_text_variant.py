"""Create a second text extraction without changing any original announcement."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def run(source,output):
    if output.exists():raise ValueError('Use a fresh text-extraction source')
    validate_files(source);output.mkdir(parents=True);(output/'text').mkdir()
    receipts=pd.read_csv(source/'document_receipts.csv')
    def one(r):
        if r.status!='CAPTURED':return dict(article_code=r.article_code,status='ORIGINAL_NOT_CAPTURED')
        original=source/'pdf'/f'{r.article_code}.pdf';target=output/'text'/f'{r.article_code}.txt'
        sha=digest(original)
        if sha!=r.document_sha256:raise ValueError('Original PDF changed')
        process=subprocess.run(['pdftotext','-raw',str(original),str(target)],check=True,capture_output=True)
        if b'Missing language pack' in process.stderr:raise ValueError('PDF language mapping incomplete')
        return dict(article_code=r.article_code,status='CAPTURED',document_path=str(original.resolve()),document_sha256=sha,
            text_sha256=digest(target),extraction_mode='pdftotext -raw',original_unchanged=True)
    with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,receipts.itertuples(index=False)))
    f=pd.DataFrame(rows);f.to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(documents=len(f),statuses=f.status.value_counts().to_dict(),originals_changed=0,
        source_manifest_sha256=digest(source/'manifest.json'),source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
