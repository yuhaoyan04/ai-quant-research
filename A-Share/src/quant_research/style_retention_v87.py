"""Retain a fixed fraction of model overlap with contemporaneous known styles."""
import numpy as np
from quant_research.residual_amplitude_v86 import map_signal as previous
from quant_research.signal_mapping_v85 import STYLE,map_signal as original,residualize

RETENTION={'retain25':.25,'retain50':.5,'retain75':.75}
POLICIES=['full','pool_rank','amplitude',*RETENTION]


def map_signal(prediction,style,native_eligible,policy):
    if policy in ['full','amplitude']:return previous(prediction,style,native_eligible,policy)
    if policy=='pool_rank':return original(prediction,style,native_eligible,'model_rank')
    if policy not in RETENTION:raise ValueError('Unknown style-retention policy')
    result=original(prediction,style,native_eligible,'model_rank')
    m=result['model'];z=np.asarray(style,float)[result['indices']]
    e,info=residualize(m,z);e=np.round(e,12);rho=RETENTION[policy]
    used=np.clip((1-rho)*e+rho*m,-1,1)
    result['model']=used
    result['score']=.2*used+.25*result['quality']-.25*result['risk']-.3*result['beta']
    result['diagnostic'].update(info,policy=policy,style_retention=rho,
        residual_sigma=float(e.std()) if len(e) else 0.,used_model_sigma=float(used.std()) if len(used) else 0.)
    return result


def variants():
    return [dict(name='control',forecast='control',mapping='full')]+[
        dict(name=f'{family}_{policy}',forecast=family,mapping=policy)
        for family in ['reference','huber'] for policy in POLICIES]
