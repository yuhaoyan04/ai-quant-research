"""Archive explicitly identified issuer/exchange status cross-check documents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
from index_build.announcement_text import announcement_html_text
from index_build.sources import digest
from collect_full_history_evidence import write


def run(plan,output):
    if output.exists():raise ValueError('Use a fresh status cross-check source archive')
    config=json.loads(plan.read_text())
    if config['automatic_overrides'] or config['scope']!='historical_status_document_cross_check_only':raise ValueError('Source cross-check scope changed')
    output.mkdir(parents=True)
    for n in ['original','text']:(output/n).mkdir()
    def one(r):
        try:
            body=build_opener(ProxyHandler({})).open(Request(r['url'],headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read();original=output/'original'/f'{r["id"]}.bin';original.write_bytes(body);text=output/'text'/f'{r["id"]}.txt'
            if body.startswith(b'%PDF'):
                fmt='PDF';p=subprocess.run(['pdftotext','-layout',str(original),str(text)],check=True,capture_output=True)
                if b'Missing language pack' in p.stderr:raise ValueError('CJK mappings absent')
            else:fmt='HTML';text.write_text(announcement_html_text(body))
            return dict(**r,status='CAPTURED_NOT_ADMITTED',document_format=fmt,document_sha256=digest(original),text_sha256=digest(text))
        except Exception as e:return dict(**r,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    with ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(one,config['sources']))
    write(output/'receipts.json',receipts);write(output/'manifest.json',dict(scope=config['scope'],plan_sha256=digest(plan),new_fits=0,new_backtests=0,source_code_sha256=digest(Path(__file__)),files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print([(r['id'],r['status']) for r in receipts],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['plan','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.plan,a.output)
