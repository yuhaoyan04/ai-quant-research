"""Check early snapshot deltas against independent Sina stock-index interval records.

Provider records are not relabeled as original CSI announcements or trading receipts.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from index_build.sources import digest
from index_build.early_membership import intervals
import index_build.early_membership as parser_code
from check_historical_inputs import INCEPTION


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=INCEPTION)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    raw=args.output/'source';raw.mkdir(exist_ok=True)
    weights=pd.read_parquet(args.archive/'complete_weight_snapshots.parquet',filters=[('index_code','=','000852')])
    coverage=pd.read_csv(args.archive/'replication/official_regular_review_coverage.csv',dtype=str)
    requests=[]
    for row in coverage.loc[coverage.index_code.eq('000852')].head(2).itertuples(index=False):
        before=set(weights.loc[weights.weight_as_of.eq(row.prior_snapshot_date),'instrument_id'])
        after=set(weights.loc[weights.weight_as_of.eq(row.post_effective_snapshot_date),'instrument_id'])
        for action,names in [('add',after-before),('remove',before-after)]:
            for name in sorted(names):requests.append(dict(effective_date=row.effective_date,action=action,
                instrument_id=name,prior_snapshot=row.prior_snapshot_date,confirmation_snapshot=row.post_effective_snapshot_date))
    todo=sorted({r['instrument_id'] for r in requests})

    def fetch(sid):
        market,code=sid.split('.')
        url=f'https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_CorpXiangGuan/stockid/{market}{code}.phtml'
        path=raw/f'{sid}.html'
        try:
            if not path.exists():
                with urlopen(Request(url,headers={'User-Agent':'Index-research historical membership audit'}),timeout=20) as response:
                    payload=response.read(2000001)
                if len(payload)>2000000:raise ValueError('Provider response exceeds limit')
                # Validate the security before caching a successful response.
                intervals(payload,sid)
                path.write_bytes(payload)
            payload=path.read_bytes()
            return sid,dict(source_url=url,source_file=str(path),source_sha256=sha256(payload).hexdigest(),
                            intervals=intervals(payload,sid),status='parsed')
        except Exception as error:return sid,dict(source_url=url,status='unresolved',error=str(error),intervals=[])

    resolved={}
    with ThreadPoolExecutor(max_workers=min(max(args.workers,1),4)) as pool:
        for future in as_completed([pool.submit(fetch,s) for s in todo]):
            sid,row=future.result();resolved[sid]=row
            if len(resolved)%40==0:print(f'Checked {len(resolved)}/{len(todo)} security pages',flush=True)
    checks=[]
    for item in requests:
        evidence=resolved[item['instrument_id']]
        column=0 if item['action']=='add' else 1
        matched=any(r[column]==item['effective_date'] for r in evidence['intervals'])
        checks.append({**item,**{k:v for k,v in evidence.items() if k!='intervals'},
                       'provider_date_matches':matched,'source_status':'provider_history_not_original_CSI'})
    table=pd.DataFrame(checks)
    table.to_csv(args.output/'membership_checks.csv',index=False)
    summary=[]
    for (date,action),rows in table.groupby(['effective_date','action']):
        summary.append(dict(effective_date=date,action=action,required=len(rows),matched=int(rows.provider_date_matches.sum())))
    (args.output/'summary.json').write_text(json.dumps(dict(scope='retrospective_provider_interval_validation',
        retrieved_at_utc=datetime.now(timezone.utc).isoformat(),formal_trading_admission=False,
        checks=summary,original_official_annex_recovered=False,
        input_sha256={str(p):digest(p) for p in [args.archive/'complete_weight_snapshots.parquet',
            args.archive/'replication/official_regular_review_coverage.csv',Path(__file__),Path(parser_code.__file__)]}),indent=2)+'\n')
    (args.output/'provider_records.json').write_text(json.dumps(resolved,ensure_ascii=False,indent=2)+'\n')
    print(pd.DataFrame(summary).to_string(index=False),flush=True)


if __name__=='__main__':main()
