"""Combine disjoint independently certified quote corrections, retaining provenance."""
import argparse
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def run(sources, output):
    if output.exists():
        raise ValueError('Use a fresh combined proof archive')
    parts=[]
    for root in sources:
        validate_files(root)
        p=pd.read_parquet(root/'certified_bar_repairs.parquet')
        p['certificate_source_root']=str(root)
        p['certificate_source_manifest_sha256']=digest(root/'manifest.json')
        parts.append(p)
    combined=pd.concat(parts,ignore_index=True)
    if combined.duplicated(['security_id','trade_date']).any():
        raise ValueError('Overlapping certificates require explicit review')
    output.mkdir(parents=True)
    combined.to_parquet(output/'certified_bar_repairs.parquet',index=False)
    combined.to_csv(output/'certified_bar_repairs.csv',index=False)
    write(output/'summary.json',dict(certified_bars=len(combined),sources=[str(p) for p in sources],
        new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(source_manifests={str(p):digest(p/'manifest.json') for p in sources},
        source_code_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Combined certified bars',len(combined),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
