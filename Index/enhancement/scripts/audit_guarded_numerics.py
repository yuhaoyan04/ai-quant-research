"""Replay archived failed optimizer inputs without executing or evaluating a strategy."""
import argparse
import json
from pathlib import Path
import numpy as np
from guarded_impact_optimizer import solve_guarded
from index_build.sources import digest


def run(source,output):
    output.mkdir(exist_ok=False,parents=True)
    optimizer=Path(__file__).with_name('guarded_impact_optimizer.py');optimizer_pin=digest(optimizer)
    receipt=json.loads((source/'manifest.json').read_text());rows=[]
    for case in receipt['cases']:
        path=source/case['file']
        if digest(path)!=case['sha256']:raise AssertionError('Archived input changed')
        with np.load(path) as archive:
            args={key:float(archive[key]) if archive[key].ndim==0 else archive[key].copy() for key in archive.files}
        w,status,proof=solve_guarded(**args)
        print(len(rows)+1,case['trade_date'],case['strategy'],status,flush=True)
        rows.append(dict(trade_date=case['trade_date'],strategy=case['strategy'],status=status,
            solved=w is not None,input_sha256=case['sha256'],**proof))
    if digest(optimizer)!=optimizer_pin:raise AssertionError('Optimizer source changed during audit')
    report=dict(scope='fixed numerical input replay, no strategy P&L accessed',cases=len(rows),
        certified_solutions=sum(r['solved'] for r in rows),records=rows,
        source_input_manifest_sha256=digest(source/'manifest.json'),
        optimizer_source_sha256=optimizer_pin,
        audit_source_sha256=digest(Path(__file__)))
    (output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();run(args.source,args.output)
