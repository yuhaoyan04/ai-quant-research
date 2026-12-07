"""Risk-aware preference directions without constructing a dense stock covariance."""

import numpy as np


def inverse_risk_direction(preference,industry,specific,factor_root=None):
    q,h,d=map(lambda v:np.asarray(v,dtype=float),(preference,industry,specific))
    root=np.empty((0,len(q))) if factor_root is None else np.asarray(factor_root,dtype=float)
    if (q.ndim!=1 or d.shape!=q.shape or h.ndim!=2 or h.shape[0]!=len(q)
            or root.ndim!=2 or root.shape[1]!=len(q) or (d<=0).any()
            or not all(np.isfinite(v).all() for v in [q,h,d,root])):
        raise ValueError('Finite preferences, exposures and positive specific risk required')
    def inverse(value):
        value=np.atleast_2d(value).T if value.ndim==1 else value
        diagonal=value/d[:,None]
        if not len(root):return diagonal
        middle=np.eye(len(root))+(root/d[None,:])@root.T
        return diagonal-(root.T/d[:,None])@np.linalg.solve(middle,root@diagonal)
    iq=inverse(q);ih=inverse(h)
    correction=np.linalg.solve(h.T@ih,h.T@iq)
    return (iq-ih@correction).ravel()
