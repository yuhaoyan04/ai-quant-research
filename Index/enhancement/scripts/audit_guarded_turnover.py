"""Check necessary linear feasibility on archived failed optimisation inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from index_build.sources import digest
from index_paths import ENHANCEMENT


def minimum_turnover(x):
    b,current=x['b'],x['current']
    n=len(b)
    lower=np.maximum(-b,-.004)
    upper=np.minimum(np.maximum(.01,b)-b,.004)
    upper[x['outside']]=np.minimum(upper[x['outside']],current[x['outside']])
    prior=current-b
    lower[x['locked']]=np.maximum(lower[x['locked']],prior[x['locked']])
    upper[x['locked']]=np.minimum(upper[x['locked']],prior[x['locked']])
    cap=.05*x['adv']/x['nav']
    cap[x['locked']]=0.
    stats=dict(securities=n,locked=int(x['locked'].sum()),locked_name_conflicts=int((lower>upper+1e-10).sum()),
               outside_weight=float(current[x['outside']].sum()),locked_outside_weight=float(current[x['outside']&x['locked']].sum()))
    if stats['locked_name_conflicts']:
        return dict(**stats,linear_infeasible=True,min_turnover=None)
    # Variables are active equity weight, absolute trades, absolute active equity.
    eye=sparse.eye(n,format='csc')
    zeros=sparse.csc_matrix((n,n))
    one=np.ones((1,n))
    expo=np.vstack([x['h'].T,x['beta']])
    width=np.r_[np.full(expo.shape[0]-1,.016),.04]
    a=sparse.vstack([sparse.hstack([eye,-eye,zeros]),sparse.hstack([-eye,-eye,zeros]),
        sparse.hstack([eye,zeros,-eye]),sparse.hstack([-eye,zeros,-eye]),
        np.hstack([one,0*one,0*one]),np.hstack([-one,0*one,0*one]),np.hstack([-one,0*one,one]),
        np.hstack([expo,0*expo,0*expo]),np.hstack([-expo,0*expo,0*expo])]).tocsr()
    rhs=np.r_[prior,-prior,np.zeros(2*n),0.,.005,.08,width,width]
    solution=linprog(np.r_[np.zeros(n),np.ones(n),np.zeros(n)],A_ub=a,b_ub=rhs,
                     bounds=list(zip(lower,upper))+list(zip(np.zeros(n),cap))+[(0,None)]*n,method='highs')
    if solution.status not in (0,2):
        raise ValueError(solution.message)
    turn=solution.fun/2 if solution.success else None
    return dict(**stats,linear_infeasible=not solution.success or turn>.15+1e-8,min_turnover=turn)


def audit():
    inputs=ENHANCEMENT/'data/csi1000-guarded-failure-inputs-20261210-v1'
    public=ENHANCEMENT/'analysis/csi1000-guarded-linear-feasibility-20261210-v1'
    archive=json.loads((inputs/'manifest.json').read_text())
    rows=[]
    for case in archive['cases']:
        path=inputs/case['file']
        if digest(path)!=case['sha256']:
            raise ValueError('Changed archived failure input')
        with np.load(path) as data:
            rows.append(dict(trade_date=case['trade_date'],strategy=case['strategy'],**minimum_turnover(data)))
    frame=pd.DataFrame(rows).sort_values(['trade_date','strategy'])
    public.mkdir(exist_ok=False)
    frame.to_csv(public/'linear_feasibility.csv',index=False)
    summary=dict(cases=len(frame),proved_linearly_infeasible=int(frame.linear_infeasible.sum()),
                 locked_name_conflicts=int(frame.locked_name_conflicts.sum()),max_minimum_oneway_turnover=frame.min_turnover.max(),
                 scope='Necessary linear constraints only; cash funding for fees/impact and quadratic tracking risk require separate conic certification.',
                 source_sha256=digest(Path(__file__)),input_manifest_sha256=digest(inputs/'manifest.json'),
                 table_sha256=digest(public/'linear_feasibility.csv'))
    (public/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    audit()
