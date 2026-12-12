"""Residual contribution without automatic expansion back to a full rank range."""
import numpy as np
from quant_research.signal_mapping_v85 import STYLE,map_signal as original,residualize
from quant_research.strategy_iteration_v83 import symmetric

POLICIES=['full','residual','amplitude','novelty']


def map_signal(prediction,style,native_eligible,policy):
    if policy in ['full','residual']:return original(prediction,style,native_eligible,policy)
    if policy not in ['amplitude','novelty']:raise ValueError('Unknown residual-amplitude policy')
    result=original(prediction,style,native_eligible,'model_rank')
    z=np.asarray(style,float)[result['indices']]
    e,info=residualize(result['model'],z);e=np.round(e,12)
    r2=info['style_r2'];shrink=float(np.sqrt(np.clip(1-(0 if r2 is None else r2),0,1)))
    m=np.clip(e,-1,1) if policy=='amplitude' else shrink*symmetric(e)
    result['model']=m
    result['score']=.2*m+.25*result['quality']-.25*result['risk']-.3*result['beta']
    result['diagnostic'].update(info,policy=policy,novelty_scale=shrink,residual_sigma=float(e.std()) if len(e) else 0.,
        used_model_sigma=float(m.std()) if len(m) else 0.)
    return result


def variants():
    return [dict(name='control',forecast='control',mapping='full')]+[
        dict(name=f'{family}_{policy}',forecast=family,mapping=policy)
        for family in ['reference','huber'] for policy in POLICIES]
