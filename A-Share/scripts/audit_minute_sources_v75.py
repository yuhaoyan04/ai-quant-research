"""Fresh full raw-minute inventory and explicit active-index conflict checks."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.data_audit_v75 import validate_minute_frame
from quant_research.full_market_minute_view import FullMarketMinuteView

BASE=ROOT/'data/processed/a_share_data_integrity_v75'
RAW=ROOT/'data/processed/a_share_research_20060104_20261125_v1/five_minute'
DATA=ROOT/'data/processed/a_share_audited_research_v60'
COLUMNS=['security_id','instrument_id','trade_date','timestamp','open','high','low','close','shares','amount','quote_valid','trades_valid']


def one(task):
    key,item=task;dest=BASE/'minute_parts'/f'{key}.json'
    source=sha256(__file__);helper=sha256(ROOT/'src/quant_research/data_audit_v75.py')
    if dest.exists():
        old=json.loads(dest.read_text())
        require(old['parent_sha256']==item['sha256'] and old['source_sha256']==source and old['helper_sha256']==helper,'Cached minute audit belongs to different code/source')
        return old
    p=RAW/item['path'];require(sha256(p)==item['sha256'],'Minute source changed: '+str(p))
    f=pd.read_parquet(p,columns=COLUMNS,filters=[('trade_date','>=',pd.Timestamp('2006-01-01')),('trade_date','<',pd.Timestamp('2025-01-01'))])
    result=dict(part=key,parent_sha256=item['sha256'],source_sha256=source,helper_sha256=helper,**validate_minute_frame(f))
    require(result['duplicates']==0 and result['off_grid']==0,'Minute key/time ambiguity: '+str(key))
    dest.write_text(json.dumps(result,sort_keys=True)+'\n');return result


def main(workers=24):
    BASE.mkdir(parents=True,exist_ok=True);(BASE/'minute_parts').mkdir(exist_ok=True)
    manifest=json.loads((RAW/'manifest.json').read_text());tasks=list(manifest['bar_partitions'].items());results=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,t) for t in tasks]):
            results.append(future.result())
            if len(results)%1000==0:print('Minute source scan',len(results),'/',len(tasks),flush=True)
    idx=pd.read_parquet(RAW/'security_days.parquet',columns=['instrument_id','trade_date','bar_partition'],filters=[('trade_date','<',pd.Timestamp('2025-01-01'))])
    require(not idx.duplicated(['instrument_id','trade_date']).any(),'Ambiguous active minute selection')
    require(idx.bar_partition.astype(str).isin(manifest['bar_partitions']).all(),'Unknown minute partition in active index')
    conflicts=pd.read_parquet(ROOT/'data/processed/a_share_full_rebuild_v60/minute_audit/price_quantity_conflicts.parquet')
    joined=conflicts.merge(idx,on=['instrument_id','trade_date'],how='left',validate='many_to_one')
    selected=joined.parent_part.astype(int).eq(joined.bar_partition)
    view=FullMarketMinuteView(DATA,ROOT);checked=0
    for (code,day),g in joined.loc[selected].groupby(['instrument_id','trade_date']):
        f=view.day(code,day).set_index('timestamp')
        for stamp in g.timestamp:
            require(not bool(f.loc[stamp,'trades_valid']),'Selected bad archived bar remains tradable');checked+=1
    counts=['rows','duplicates','off_grid','quoted_geometry_conflicts','negative_quantity','quoted_without_trades','tradable_vwap_conflicts']
    totals={k:sum(r[k] for r in results) for k in counts}
    old=json.loads((ROOT/'data/processed/a_share_full_rebuild_v60/minute_audit/summary.json').read_text())
    require(totals['rows']==old['totals']['research_rows'],'Raw minute row inventory changed')
    require(totals['quoted_geometry_conflicts']==old['totals']['quoted_geometry_conflicts'],'Raw anomaly inventory changed')
    out=dict(status='PASS_RAW_INVENTORY_AND_ACTIVE_CONFLICT_SELECTION',partitions=len(results),totals=totals,
        active_security_days=len(idx),archived_conflicting_rows=len(conflicts),selected_conflicting_rows=int(selected.sum()),
        selected_bad_bars_rechecked=checked,raw_anomalies_not_silently_deleted=True,
        active_index_sha256=sha256(RAW/'security_days.parquet'),parent_manifest_sha256=sha256(RAW/'manifest.json'),
        raw_anomalies_are_not_equivalent_to_active_data_defects=True,holdout_rows_decoded=0,
        source_sha256=sha256(__file__),helper_sha256=sha256(ROOT/'src/quant_research/data_audit_v75.py'))
    (BASE/'minute_acceptance.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Minute audit complete',totals,flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24);main(p.parse_args().workers)
