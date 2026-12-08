"""Archive issuer-filtered SZSE name changes around disputed pre-2025 dates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import pandas as pd

from collect_full_history_evidence import capture,write
from index_build.bounded_json import bounded_historical_rows
from index_build.sources import digest


def run(census,output):
    if output.exists():raise ValueError('Use a fresh official name-change archive')
    cases=pd.read_csv(census/'cases_requiring_review.csv')
    cases=cases.loc[cases.instrument_id.str.startswith('sz.')]
    bounded_historical_rows('{"rows":[]}',['rows'],cases.declared_effective_date.min(),cases.declared_effective_date.max())
    output.mkdir(parents=True);(output/'original').mkdir()
    url='https://www.szse.cn/api/report/ShowReport/data'
    def one(case):
        start=str((pd.Timestamp(case.declared_effective_date)-pd.Timedelta(days=7)).date())
        end=min('2024-12-31',str((pd.Timestamp(case.declared_effective_date)+pd.Timedelta(days=10)).date()))
        records=[];expected=None;seen=set();hashes={}
        try:
            for page in range(1,20):
                params=dict(SHOWTYPE='JSON',CATALOGID='SSGSGMXX',TABKEY='tab2',txtZqdm=case.instrument_id[3:],
                    txtKsrq=start,txtZzrq=end,PAGENO=page)
                path=output/'original'/f'{case.instrument_id}_{case.declared_effective_date}_{page}.json'
                payload,receipt=capture(path,url,params);hashes[path.name]=receipt['sha256']
                branches=[b for b in payload if b['metadata']['tabkey']=='tab2']
                if len(branches)!=1:raise ValueError('Missing unique official short-name history table')
                b=branches[0];count=int(b['metadata']['recordcount']);data=b.get('data') or []
                if expected is None:expected=count
                if count!=expected:raise ValueError('Unstable official pagination count')
                for r in data:
                    if set(r)!={'bgrq','zqdm','zqjc','bgqzqjc','bghzqjc'} or r['zqdm']!=case.instrument_id[3:]:
                        raise ValueError('Unsupported official name schema or wrong issuer')
                    if not start<=r['bgrq']<=end:raise ValueError('Server ignored pre-2025 date filters')
                    key=(r['bgrq'],r['zqdm'],r['bgqzqjc'],r['bghzqjc'])
                    if key in seen:raise ValueError('Repeated official name-change row')
                    seen.add(key);records.append(dict(instrument_id=case.instrument_id,disputed_date=case.declared_effective_date,
                        official_change_date=r['bgrq'],official_old_name=r['bgqzqjc'],official_new_name=r['bghzqjc'],
                        source_file=path.name,source_sha256=receipt['sha256'],
                        contemporaneous_download_receipt_proved=False,administrative_warning_date_not_inferred=True))
                if len(records)==expected:break
                if not data:raise ValueError('Missing official name-change page')
                time.sleep(.3)
            if len(records)!=expected:raise ValueError('Incomplete official name-change result')
            return records,dict(instrument_id=case.instrument_id,status='CAPTURED',records=len(records),empty_response_not_absence_proof=True,
                source_hashes_json=json.dumps(hashes,sort_keys=True))
        except Exception as exc:return [],dict(instrument_id=case.instrument_id,status='REQUIRES_REVIEW',error=repr(exc))
    rows=[];receipts=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result,receipt in pool.map(one,cases.itertuples(index=False)):rows.extend(result);receipts.append(receipt)
    pd.DataFrame(rows).to_csv(output/'official_name_changes.csv',index=False)
    pd.DataFrame(receipts).to_csv(output/'query_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_official_trading_name_change_crosscheck_only',cases=len(cases),records=len(rows),
        statuses=pd.Series([r['status'] for r in receipts]).value_counts().to_dict(),new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_census_manifest_sha256=digest(census/'manifest.json'),source_code_sha256=digest(Path(__file__)),
        administrative_status_not_inferred_from_name_change=True))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Official SZSE short-name changes',len(rows),'records;',[(r['instrument_id'],r['status']) for r in receipts],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['census','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.census,a.output)
