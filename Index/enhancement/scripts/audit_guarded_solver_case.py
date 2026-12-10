"""Replay the largest archived guard-band miss with identical model matrices."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import clarabel
import numpy as np

from guarded_impact_optimizer_v1 import solve_guarded
from index_build.sources import digest
from index_paths import ENHANCEMENT


def problem_hash(p,q,a,b,cones):
    h=hashlib.sha256()
    for arr in (np.asarray(p.shape),p.indptr,p.indices,p.data,q,np.asarray(a.shape),a.indptr,a.indices,a.data,b):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(str(cones).encode())
    return h.hexdigest()


def audit():
    data=ENHANCEMENT/'data/csi1000-guarded-failure-inputs-20261210-v1'
    receipt=json.loads((data/'manifest.json').read_text())
    case=max(receipt['cases'],key=lambda c:c['whole_share'])
    path=data/case['file']
    if digest(path)!=case['sha256']:
        raise ValueError('Changed failure case')
    original=clarabel.DefaultSolver
    results=[]
    with np.load(path) as f:
        values=dict(f)
    for equilibrate,step in [(True,.99),(False,.99),(False,.95),(True,.95),(False,.9)]:
        record=dict(equilibration=equilibrate,max_step_fraction=step)
        def capture(p,q,a,b,cones,settings):
            record['matrices_objective_cones_sha256']=problem_hash(p,q,a,b,cones)
            settings.equilibrate_enable=equilibrate
            settings.max_step_fraction=step
            solver=original(p,q,a,b,cones,settings)
            class Probe:
                def solve(self):
                    s=solver.solve()
                    record.update(primal_residual=s.r_prim,dual_residual=s.r_dual,
                                  relative_gap=abs(s.obj_val-s.obj_val_dual)/(1+abs(s.obj_val)))
                    return s
            return Probe()
        with patch.object(clarabel,'DefaultSolver',capture):
            w,status,proof=solve_guarded(**values)
        record.update(status=status,certified=w is not None and max(record['primal_residual'],record['dual_residual'])<=1e-7 and record['relative_gap']<=1e-6,
                      economic_audit=proof)
        results.append(record)
    if len({r['matrices_objective_cones_sha256'] for r in results})!=1 or not any(r['certified'] for r in results):
        raise ValueError('Model changed or no certified feasible solution')
    public=ENHANCEMENT/'analysis/csi1000-guarded-numerical-case-20261210-v1'
    public.mkdir(exist_ok=False)
    result=dict(case=case['file'],input_sha256=case['sha256'],source_sha256=digest(Path(__file__)),
                v1_solver_sha256=digest(Path(__file__).with_name('guarded_impact_optimizer_v1.py')),cases=results)
    (public/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(r['status'],r['certified']) for r in results])


if __name__=='__main__':
    audit()
