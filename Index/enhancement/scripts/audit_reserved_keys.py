"""Compare reserved source security/date metadata without reading price or outcome columns."""

import argparse
from pathlib import Path

import pandas as pd

from index_build.history_keys import KEYS,key_differences,normalized_keys
from index_build.sources import digest
from index_paths import WORKSPACE
from build_clean_features import write


def audit(output):
    if output.exists():raise ValueError('Use a new immutable metadata audit')
    output.mkdir(parents=True);rows=[]
    base=WORKSPACE/'A-Share/data'
    changes=pd.read_csv(WORKSPACE/'A-Share/config/historical_stock_code_changes.csv',dtype=str)
    for year in [2025,2026]:
        raw=base/f'a_share_full/daily/year={year}/data.parquet'
        processed=base/f'processed/a_share_research_20060104_20261125_v1/daily_panel/daily/year={year}/data.parquet'
        a=pd.read_parquet(raw,columns=KEYS+['quality_status','quality_flags','trade_status']);b=pd.read_parquet(processed,columns=KEYS)
        mapped=normalized_keys(a)
        for change in changes.itertuples(index=False):
            mapped.loc[mapped.instrument_id.isin([change.prior_instrument_id,change.new_instrument_id]),'security_id']=change.prior_instrument_id
        diff=key_differences(mapped,b);diff.to_csv(output/f'key_difference_{year}.csv',index=False)
        flags=a.copy();flags['trade_date']=pd.to_datetime(flags.trade_date,format='mixed').dt.strftime('%Y-%m-%d')
        detail=diff.merge(flags.drop(columns='security_id'),on=['instrument_id','trade_date'],how='left',validate='one_to_one')
        explained=(detail.raw_rows.eq(1)&detail.processed_rows.eq(0)&detail.quality_status.eq('fail')&detail.trade_status.eq(0)&detail.quality_flags.str.contains('not_tradable',na=False))
        detail['flagged_nontradable_source_row']=explained
        detail.to_csv(output/f'key_difference_explanation_{year}.csv',index=False)
        row=dict(year=year,raw_rows=len(a),processed_rows=len(b),
            raw_duplicate_keys=int(normalized_keys(a).duplicated(KEYS).sum()),
            processed_duplicate_keys=int(normalized_keys(b).duplicated(KEYS).sum()),differing_keys=len(diff),
            differences_explained_by_existing_source_failure_flags=int(explained.sum()),
            unexplained_operational_key_differences=int((~explained).sum()),
            price_volume_and_return_columns_decoded=0,raw_source_sha256=digest(raw),processed_source_sha256=digest(processed))
        rows.append(row);print('Operational identity metadata',year,':',len(diff),'differing keys',flush=True)
    write(output/'summary.json',dict(scope='reserved_operational_security_date_keys_only',years=rows,
        decoded_price_volume_or_return_columns=0,new_strategy_evaluations=0,test_data_remain_sealed=True,
        source_code_sha256=digest(Path(__file__)),key_contract_sha256=digest(Path(__import__('index_build.history_keys',fromlist=['x']).__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);audit(p.parse_args().output)
