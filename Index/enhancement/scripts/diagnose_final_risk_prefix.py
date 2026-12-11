"""Inspect only the first old forecast failure; never construct reserved forecasts."""
import inspect,json,pickle,shutil
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info,threadpool_limits
import build_final_risk_inputs as worker
from build_final_quote_supervised_features import digest
root=worker.ROOT
pub=root/'analysis/csi1000-final-risk-prefix-diagnostic-20261211-v1';data=root/'data/csi1000-final-risk-prefix-diagnostic-20261211-v1'
pub.mkdir();data.mkdir();shutil.copyfile(worker.PUBLIC/'protocol.json',pub/'protocol.json')
worker.PUBLIC=pub;worker.PRIVATE=data

def capture(a,b,path='context'):
    state=inspect.currentframe().f_back.f_locals
    assert path=='2020-01-02'
    differences={}
    for k,x in a.items():
        y=b[k]
        if isinstance(x,np.ndarray):
            if not np.array_equal(x,y,equal_nan=True) if x.dtype.kind in 'fc' else not np.array_equal(x,y):
                differences[k]={'count':int(np.count_nonzero(x!=y)),'max_abs':float(np.nanmax(np.abs(x-y)))}
        elif isinstance(x,dict):
            if str(x)!=str(y):differences[k]={'expected':x,'actual':y}
        elif str(x)!=str(y):differences[k]={'expected':str(x),'actual':str(y)}
    with (data/'first_contexts.pkl').open('xb') as f:pickle.dump({'canonical':a,'computed':b},f)
    np.savez(data/'matrix_case.npz',b=state['b'],covroot=state['covroot'],canonical_root=a['root'],computed_root=b['root'],canonical_covariance=a['factor_covariance'],computed_covariance=b['factor_covariance'])
    matrix=state['b'];factor=state['covroot'];probes=[]
    for count in [1,2,4,8,16,32,64]:
        with threadpool_limits(limits=count,user_api='blas'):z=factor@matrix.T
        probes.append({'threads':count,'different':int(np.count_nonzero(z!=a['root'])),'max_abs':float(np.max(np.abs(z-a['root'])))})
    report={'first_decision':path,'source_sha256':digest(Path(worker.__file__)),'differences':differences,'matrix_probes':probes,'threadpools':threadpool_info(),'reserved_forecasts_computed':0}
    (pub/'diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    raise RuntimeError('Intentional diagnostic stop at first development forecast')
worker.assert_exact=capture
worker.build()
