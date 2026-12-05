"""Local-only OCR for scanned primary PDFs; optional isolated OCR environment.

Run with rapidocr-onnxruntime==1.4.4. No document is uploaded. Original PDF bytes
and recognized line boxes/confidences are retained for independent inspection.
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"data/processed/a_share_actions_v52"
ENGINE=None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def one(path):
    global ENGINE
    meta=json.loads(path.read_text())
    pdf=path.with_suffix(".pdf")
    if meta.get("ok") or not pdf.exists():
        return
    if ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        ENGINE=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1,use_cls=False)
    pages=[]
    with tempfile.TemporaryDirectory(prefix="quant-action-ocr-") as tmp:
        prefix=Path(tmp)/"page"
        subprocess.run(["pdftoppm","-f","1","-l","10","-r","170","-png",str(pdf),str(prefix)],check=True,capture_output=True)
        for i,image in enumerate(sorted(Path(tmp).glob("page-*.png"))):
            result,timing=ENGINE(str(image),use_cls=False)
            pages.append(dict(page=i+1,lines=[dict(box=box,text=text,confidence=confidence) for box,text,confidence in result or []]))
    article=meta["article_code"]
    text=P/"text"/f"{article}.txt"
    content="\n\f\n".join("\n".join(l["text"] for l in page["lines"]) for page in pages)
    text.write_text(content)
    trace=P/"text"/f"{article}.ocr.json"
    trace.write_text(json.dumps(dict(engine="rapidocr-onnxruntime==1.4.4",pages=pages,pdf_sha256=sha(pdf)),ensure_ascii=False,indent=2,default=lambda v:v.tolist() if hasattr(v,"tolist") else float(v)))
    meta.update(ok=len(content)>50,sha256=sha(pdf),text_sha256=sha(text),extraction="local_ocr",ocr_trace_sha256=sha(trace))
    path.write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print("OCR primary PDF",article,len(pages),len(content),flush=True)


if __name__=="__main__":
    if (P/'release.json').exists():
        raise SystemExit('Primary document corpus is frozen; choose a new version for OCR changes')
    jobs=[p for p in (P/"pdf").glob("*.json") if not json.loads(p.read_text()).get("ok")]
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(one,jobs))
