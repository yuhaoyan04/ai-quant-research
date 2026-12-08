"""Optional local RapidOCR for issuer PDFs with missing Chinese font mappings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess


ENGINE=None


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.sha256(stream.read()).hexdigest()


def one(job):
    global ENGINE
    source,output,article=map(str,job)
    source=Path(source);output=Path(output)/article;output.mkdir()
    if ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        ENGINE=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,use_cls=False)
    pdf=source/'pdf'/f'{article}.pdf'
    meta=subprocess.run(['pdfinfo',str(pdf)],check=True,capture_output=True,text=True).stdout
    count=int(next(line.split(':')[1].strip() for line in meta.splitlines() if line.startswith('Pages:')))
    if count>20:raise ValueError('Long document requires an explicit page plan')
    subprocess.run(['pdftoppm','-r','170','-png',str(pdf),str(output/'page')],check=True,capture_output=True)
    pages=[]
    for image in sorted(output.glob('page-*.png')):
        lines,_=ENGINE(str(image),use_cls=False)
        pages.append(dict(page=int(image.stem.split('-')[-1]),image_sha256=sha(image),
            lines=[dict(box=box,text=text,confidence=float(conf)) for box,text,conf in (lines or [])]))
    def default(v):return v.tolist() if hasattr(v,'tolist') else float(v)
    trace=dict(article_code=article,pdf_sha256=sha(pdf),pages=pages,engine='rapidocr-onnxruntime=='+version('rapidocr-onnxruntime'),
        source_text_sha256=sha(source/'text'/f'{article}.txt'),status='OCR_NOT_ADMITTED_WITHOUT_TERM_AND_DATE_CHECKS')
    (output/'trace.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2,default=default)+'\n')
    text='\n\f\n'.join('\n'.join(line['text'] for line in page['lines']) for page in pages)
    (output/'text.txt').write_text(text)
    print(article,count,'pages OCR complete',flush=True)
    return dict(article_code=article,pages=count,pdf_sha256=sha(pdf),text_sha256=sha(output/'text.txt'),trace_sha256=sha(output/'trace.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','output','jobs']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Use a new immutable OCR directory')
    a.output.mkdir(parents=True)
    rows=list(csv.DictReader(a.jobs.open()));jobs=[(a.source,a.output,r['article']) for r in rows]
    with ProcessPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(one,jobs))
    models=Path(__import__('rapidocr_onnxruntime').__file__).parent/'models'
    manifest=dict(scope='local_document_extraction_only',receipts=receipts,source_manifest_sha256=sha(a.source/'manifest.json'),
        source_code_sha256=sha(Path(__file__)),model_sha256={v.name:sha(v) for v in models.glob('*.onnx')},
        new_fits=0,new_backtests=0,files={str(v.relative_to(a.output)):sha(v) for v in a.output.rglob('*') if v.is_file()})
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
