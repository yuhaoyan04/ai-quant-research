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
        issuer='China Securities Depository and Clearing',statistical_year=2006),
    'sse-2008':dict(url='https://www.sse.com.cn/aboutus/publication/yearly/documents/c/10061086/files/c6db3f91030b4533ad5bd85cb421b18e.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2007),
    'sse-2009':dict(url='https://www.sse.com.cn/aboutus/publication/yearly/documents/c/10061085/files/10093621bdad44b2aaf7fc39c85c9256.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2008),
    'sse-2010':dict(url='https://www.sse.com.cn/aboutus/publication/yearly/documents/c/10061084/files/9e2dc0c6290d425cb9747c2160516fd4.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2009),
    'sse-2011':dict(url='https://www.sse.com.cn/aboutus/publication/yearly/documents/c/10061083/files/51de7c7f4ad14ec89d6df9dc732849f2.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2010),
    'sse-2012':dict(url='https://www.sse.com.cn/aboutus/publication/yearly/documents/c/10061082/files/a21d89f75cc64fb5bbcabeb3fdc84ee9.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2011),
    'sse-factbook-2012':dict(url='https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170570/files/9a7b8e0d00e84d358d02fbba056f7bda.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2011),
    'sse-factbook-2014':dict(url='https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170568/files/7ff41b8a306a4376aa785aec7bb1fc34.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2013),
    'sse-factbook-2015':dict(url='https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170567/files/cafa59ab90014dd98a4b3de148a75a5d.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2014),
    'sse-factbook-2018':dict(url='https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170564/files/300a2dcef0f0452794683bd1bfbf65b0.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2017),
    'sse-factbook-2020':dict(url='https://www.sse.com.cn/aboutus/publication/factbook/documents/c/10170562/files/da4f403a0b7443fa9b2ba2e002d38f10.pdf',
        issuer='Shanghai Stock Exchange',statistical_year=2019)}


def run(output,source_ids=('sse-2007','csdc-2006')):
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
    selected={k:SOURCES[k] for k in source_ids}
    with ThreadPoolExecutor(max_workers=2) as pool:receipts=list(pool.map(one,selected.items()))
    pd.DataFrame(receipts).to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='official_historical_company_action_statistical_yearbooks_source_only',
        sources=receipts,new_fits=0,new_backtests=0,strategy_test_state='SEALED',original_market_data_changed=False))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Official yearbooks',[(r['source_id'],r['status']) for r in receipts],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-id',action='append',choices=sorted(SOURCES))
    a=p.parse_args();run(a.output,a.source_id or ('sse-2007','csdc-2006'))
