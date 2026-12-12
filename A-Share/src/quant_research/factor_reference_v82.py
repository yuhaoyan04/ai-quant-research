"""Scalar formula reference. Does not import production rolling/factor helpers."""
import numpy as np

STEMS=["ts_price_percentile","high_recency","low_recency","trend_endpoint_residual",
       "liquidity_conditional_return","return_tail_asymmetry","gap_intraday_regression_beta","gap_reversal_notional"]

def percentile(x,p):
    ordered=sorted(float(v) for v in x);position=(len(ordered)-1)*p
    a=int(np.floor(position));b=int(np.ceil(position))
    return ordered[a]+(ordered[b]-ordered[a])*(position-a)

def point(frame,index):
    scale=np.exp(frame.qfq_log_scale.to_numpy(float)-float(frame.qfq_log_scale.iloc[0]))
    close=frame.close.to_numpy(float)*scale;op=frame.open.to_numpy(float)*scale
    high=frame.high.to_numpy(float)*scale;low=frame.low.to_numpy(float)*scale
    amount=frame.amount.to_numpy(float);result={}
    for n in [20,60,120]:
        names=[f"{stem}_{n}d" for stem in STEMS];out={name:np.nan for name in names}
        start=index-n+1
        if start<0:result.update(out);continue
        c=np.log(close[start:index+1]);h=high[start:index+1];l=low[start:index+1]
        if np.isfinite(c).all():
            out[names[0]]=(sum(v<c[-1] for v in c[:-1])+.5*sum(v==c[-1] for v in c[:-1]))/(n-1)
            design=np.column_stack([np.ones(n),np.arange(n,dtype=float)])
            coefficient=np.linalg.lstsq(design,c,rcond=None)[0];deviation=float(np.std(c,ddof=0))
            if np.ptp(c)>0 and deviation>0:out[names[3]]=float((c[-1]-design[-1]@coefficient)/deviation)
        if np.isfinite(h).all():out[names[1]]=max(j for j,v in enumerate(h) if v==max(h))/(n-1)
        if np.isfinite(l).all():out[names[2]]=max(j for j,v in enumerate(l) if v==min(l))/(n-1)
        if start>=1:
            returns=np.log(close[start:index+1])-np.log(close[start-1:index])
            gap=np.log(op[start:index+1])-np.log(close[start-1:index])
            intra=np.log(close[start:index+1]/op[start:index+1]);a=amount[start:index+1]
            if np.isfinite(returns).all():
                positive=returns>0;negative=returns<0
                if positive.any() and negative.any() and np.isfinite(a[positive|negative]).all():
                    up=sum(float(v) for v in a[positive]);down=sum(float(v) for v in a[negative])
                    if up>0 and down>0:
                        out[names[4]]=sum(float(r*v) for r,v in zip(returns[positive],a[positive]))/up+sum(float(r*v) for r,v in zip(returns[negative],a[negative]))/down
                out[names[5]]=percentile(returns,.9)+percentile(returns,.1)-2*percentile(returns,.5)
            if np.isfinite(gap).all() and np.isfinite(intra).all():
                if np.ptp(gap)>0 and np.var(gap)>0:
                    design=np.column_stack([np.ones(n),gap]);coef=np.linalg.lstsq(design,intra,rcond=None)[0]
                    out[names[6]]=float(coef[1])
                if np.isfinite(a).all() and sum(a)>0:
                    out[names[7]]=-sum(float(g*j*v) for g,j,v in zip(gap,intra,a))/sum(float(v) for v in a)
        result.update(out)
    return result
