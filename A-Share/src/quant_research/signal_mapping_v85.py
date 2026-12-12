"""Contemporaneous candidate gating and score mapping; no return/label argument."""
import numpy as np
from scipy.stats import rankdata
from quant_research.strategy_iteration_v83 import symmetric

STYLE = ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy',
         'volatility_60d','downside_volatility_60d','market_residual_vol_60d','market_beta_60d']
POLICIES = ['full','native_gate','model_rank','all_rank','residual']


def residualize(model, style):
    m=np.asarray(model,float);x=np.asarray(style,float)
    if x.shape!=(len(m),9) or not np.isfinite(m).all() or not np.isfinite(x).all():raise ValueError('Invalid contemporaneous style design')
    if len(m)<30:return m.copy(),dict(residual_fallback='too_few_names',style_r2=None,orthogonality_error=None)
    center=x.mean(0);scale=x.std(0);ok=scale>1e-12
    design=np.column_stack([np.ones(len(m)),(x[:,ok]-center[ok])/scale[ok]])
    coef,_,rank,_=np.linalg.lstsq(design,m,rcond=1e-10)
    e=m-design@coef;denom=float(np.sum((m-m.mean())**2))
    r2=1-float(e@e)/denom if denom>1e-20 else 0.
    error=float(np.max(abs(design.T@e))/len(m))
    if e.std()<max(1e-12,1e-8*m.std()):e=np.zeros_like(e)
    return e,dict(residual_fallback=None,style_r2=float(r2),orthogonality_error=error,style_design_rank=int(rank))


def map_signal(prediction,style,native_eligible,policy):
    p=np.asarray(prediction,float);x=np.asarray(style,float);eligible=np.asarray(native_eligible,bool)
    if p.ndim!=1 or x.shape!=(len(p),9) or eligible.shape!=p.shape or not np.isfinite(p).all() or not np.isfinite(x).all():raise ValueError('Signal/known-style alignment differs')
    if policy not in POLICIES:raise ValueError('Unknown score mapping')
    full_model=symmetric(p);indices=np.arange(len(p)) if policy=='full' else np.flatnonzero(eligible)
    m=full_model[indices];z=x[indices].copy();info=dict(policy=policy,full_names=len(p),native_names=int(eligible.sum()),selected_names=len(indices))
    if policy in {'model_rank','all_rank','residual'}:m=symmetric(p[indices])
    if policy=='all_rank' and len(indices)>1:z=2*(rankdata(z,axis=0,method='average')-1)/(len(indices)-1)-1
    elif policy=='all_rank':z=np.zeros_like(z)
    if policy=='residual':
        e,diagnostic=residualize(m,z);info.update(diagnostic);m=symmetric(np.round(e,12))
    q=np.mean([z[:,i] for i in range(5)],axis=0);risk=np.mean([z[:,i] for i in range(5,8)],axis=0);beta=z[:,8]
    score=.2*m+.25*q-.25*risk-.3*beta
    if eligible.sum()>1:
        a=full_model[eligible];b=symmetric(p[eligible]);info.update(full_rank_sigma_in_native=float(a.std()),native_rank_sigma=float(b.std()))
    else:info.update(full_rank_sigma_in_native=0.,native_rank_sigma=0.)
    return dict(indices=indices,model=m,quality=q,risk=risk,beta=beta,score=score,diagnostic=info)


def variants():
    return [dict(name='control',forecast='control',mapping='full')]+[
        dict(name=family+'_'+policy,forecast=family,mapping=policy)
        for family in ['reference','huber'] for policy in POLICIES]
