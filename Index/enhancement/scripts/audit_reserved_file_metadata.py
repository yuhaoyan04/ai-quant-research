"""Read reserved-file footers and checksums only, never decode market observations."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from index_build.sources import digest
from index_paths import WORKSPACE
from build_clean_features import write


def audit(output):
    if output.exists():raise ValueError('Use a new immutable metadata receipt')
    output.mkdir(parents=True);rows=[]
    base=WORKSPACE/'A-Share/data'
    roots=[base/'a_share_full/daily',base/'processed/a_share_research_20060104_20261125_v1/daily_panel/daily']
    for root in roots:
        for year in [2025,2026]:
            path=root/f'year={year}/data.parquet'
            if not path.exists():
                rows.append(dict(path=str(path.relative_to(WORKSPACE)),status='MISSING'));continue
            before=path.stat();footer=pq.ParquetFile(path);dates=[]
            if 'trade_date' not in footer.schema_arrow.names:raise ValueError('Missing date column in file schema')
            for i in range(footer.num_row_groups):
                group=footer.metadata.row_group(i)
                for j in range(group.num_columns):
                    col=group.column(j)
                    if col.path_in_schema=='trade_date' and col.statistics and col.statistics.has_min_max:
                        dates.extend([str(col.statistics.min),str(col.statistics.max)])
            sha=digest(path);after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Source changed during metadata hashing')
            rows.append(dict(path=str(path.relative_to(WORKSPACE)),status='METADATA_AND_BYTES_VERIFIED',
                rows=footer.metadata.num_rows,row_groups=footer.num_row_groups,bytes=after.st_size,sha256=sha,
                first_date_metadata=min(dates) if dates else None,last_date_metadata=max(dates) if dates else None,
                decoded_market_rows=0,market_data_quality_certified=False))
    write(output/'summary.json',dict(scope='reserved_file_metadata_and_checksums_only',files=rows,
        decoded_market_rows=0,new_fits=0,new_backtests=0,reserved_strategy_outcomes_evaluated=0,
        market_data_quality_certified=False,test_data_remain_sealed=True,implementation_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={'summary.json':digest(output/'summary.json')}))
    print('Reserved-period file footers and bytes checked; no market rows decoded')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);audit(p.parse_args().output)
