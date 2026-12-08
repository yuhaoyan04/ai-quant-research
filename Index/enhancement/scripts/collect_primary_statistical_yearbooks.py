"""Archive bounded official 2006 statistics; source evidence, never strategy data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import subprocess
from urllib.request import Request,urlopen
import pandas as pd
from collect_full_history_evidence import write
from index_build.sources import digest

SOURCES={
    'sse-2007':dict(url='https://www.sse.com.cn/aboutus/publication/yearly/documents/c/10061087/files/5d57e51da9af4c2b946cc14811c6c4c3.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2006),
    'csdc-2006':dict(url='https://www.chinaclear.cn/old_files/1192763915494.pdf',
        issuer='China Securities Depository and Clearing',statistical_year=2006)}


def run(output):
    if output.exists():raise ValueError('Use fresh official yearbook archive')
    output.mkdir(parents=True);(output/'pdf').mkdir();(output/'text').mkdir()
    def one(item):
        key,meta=item;record=dict(source_id=key,**meta,retrieved_at=datetime.now(timezone.utc).isoformat(),
            original_historical_availability_proved=False,statistics_are_retrospective=True)
        try:
            response=urlopen(Request(meta['url'],headers={'User-Agent':'Mozilla/5.0'}),timeout=40)
            body=response.read();record.update(http_status=response.status,final_url=response.url)
            if not body.startswith(b'%PDF'):raise ValueError('Official attachment is not a PDF')
            pdf=output/'pdf'/f'{key}.pdf';text=output/'text'/f'{key}.txt';pdf.write_bytes(body)
            done=subprocess.run(['pdftotext','-layout',str(pdf),str(text)],capture_output=True,check=True)
            if b'Missing language pack' in done.stderr:raise ValueError('Text extraction lacks language maps')
            record.update(status='CAPTURED',pdf_sha256=digest(pdf),text_sha256=digest(text),bytes=len(body))
        except Exception as e:record.update(status='FAILED',error=type(e).__name__+': '+str(e)[:250])
        return record
    with ThreadPoolExecutor(max_workers=2) as pool:receipts=list(pool.map(one,SOURCES.items()))
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='official_2006_company_action_statistical_yearbooks_source_only',
        sources=receipts,new_fits=0,new_backtests=0,strategy_test_state='SEALED',original_market_data_changed=False))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Official yearbooks',[(r['source_id'],r['status']) for r in receipts],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    run(p.parse_args().output)
