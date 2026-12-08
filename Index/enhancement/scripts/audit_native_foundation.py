"""Run the upstream independent native-data audit into an isolated Index snapshot."""

import argparse
import importlib
from pathlib import Path
import sys

from index_build.sources import digest
from index_paths import WORKSPACE
from build_clean_features import write


def main(output,workers):
    if output.exists():raise ValueError('Use a new native audit directory')
    ashare=WORKSPACE/'A-Share';sys.path[:0]=[str(ashare/'src'),str(ashare/'scripts')]
    module=importlib.import_module('audit_data_foundation_v75');module.BASE=output
    module.main(workers)
    write(output/'index_wrapper.json',dict(upstream_auditor_sha256=digest(ashare/'scripts/audit_data_foundation_v75.py'),
        upstream_helper_sha256=digest(ashare/'src/quant_research/data_audit_v75.py'),holdout_rows_decoded=0,new_fits=0,new_backtests=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();main(a.output,a.workers)
