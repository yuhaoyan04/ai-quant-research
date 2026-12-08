"""Archive explicitly identified issuer/exchange status cross-check documents."""
import argparse
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
import json
import os
import io
import zipfile
from xml.etree import ElementTree
from pathlib import Path
import subprocess
from urllib.request import Request,build_opener,ProxyHandler
from index_build.announcement_text import announcement_html_text
from index_build.sources import digest
from collect_full_history_evidence import write


def run(plan,output,source_ids=(),antiword=None,mapping_dir=None):
    if output.exists():raise ValueError('Use a fresh status cross-check source archive')
    config=json.loads(plan.read_text())
    if config['automatic_overrides'] or config['scope']!='historical_status_document_cross_check_only':raise ValueError('Source cross-check scope changed')
    selected=[r for r in config['sources'] if not source_ids or r['id'] in source_ids]
    if source_ids and {r['id'] for r in selected}!=set(source_ids):raise ValueError('Unknown planned source identifier')
    output.mkdir(parents=True)
    for n in ['original','text']:(output/n).mkdir()
    def one(r):
        try:
            response=build_opener(ProxyHandler({})).open(Request(r['url'],headers={'User-Agent':'Mozilla/5.0'}),timeout=25)
            body=response.read();original=output/'original'/f'{r["id"]}.bin';original.write_bytes(body);text=output/'text'/f'{r["id"]}.txt'
            if body.startswith(b'%PDF'):
                fmt='PDF';p=subprocess.run(['pdftotext','-layout',str(original),str(text)],check=True,capture_output=True)
                if b'Missing language pack' in p.stderr:raise ValueError('CJK mappings absent')
            elif body.startswith(bytes.fromhex('d0cf11e0a1b11ae1')):
                if antiword is None or mapping_dir is None:raise ValueError('Binary Word source requires an explicit converter and UTF-8 mapping directory')
                fmt='DOC';env=dict(os.environ,ANTIWORDHOME=str(mapping_dir.resolve()))
                p=subprocess.run([str(antiword.resolve()),'-m','UTF-8.txt',str(original)],env=env,check=True,capture_output=True)
                text.write_text(p.stdout.decode('utf-8'))
            elif body.startswith(b'PK\x03\x04'):
                with zipfile.ZipFile(io.BytesIO(body)) as archive:
                    tree=ElementTree.fromstring(archive.read('word/document.xml'))
                ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
                fmt='DOCX';text.write_text('\n'.join(''.join(p.itertext()) for p in tree.findall('.//w:p',ns)))
            else:fmt='HTML';text.write_text(announcement_html_text(body))
            return dict(**r,status='CAPTURED_NOT_ADMITTED',http_status=response.status,final_url=response.url,
                retrieved_at=datetime.now(timezone.utc).isoformat(),document_format=fmt,document_sha256=digest(original),text_sha256=digest(text))
        except Exception as e:return dict(**r,status='FAILED',error=type(e).__name__+': '+str(e)[:150])
    with ThreadPoolExecutor(max_workers=4) as pool:receipts=list(pool.map(one,selected))
    write(output/'receipts.json',receipts);write(output/'manifest.json',dict(scope=config['scope'],plan_sha256=digest(plan),new_fits=0,new_backtests=0,source_code_sha256=digest(Path(__file__)),word_converter_sha256=digest(antiword) if antiword else None,word_utf8_mapping_sha256=digest(mapping_dir/'UTF-8.txt') if mapping_dir else None,files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print([(r['id'],r['status']) for r in receipts],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['plan','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--source-id',action='append',default=[])
    p.add_argument('--antiword-executable',type=Path)
    p.add_argument('--antiword-mapping-dir',type=Path)
    a=p.parse_args();run(a.plan,a.output,a.source_id,a.antiword_executable,a.antiword_mapping_dir)
