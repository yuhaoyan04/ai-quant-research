"""Date-local ranking pairs and independent date-weight certificates."""
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.close1d_baselines import daily_slices
from quant_research.strict_integrity import require


def build_pairs(dates,y,*,method='uniform',max_pairs=1000,seed=42):
    dates=np.asarray(dates,dtype='datetime64[ns]');y=np.asarray(y,float);n=len(y)
    require(dates.ndim==y.ndim==1 and dates.shape==y.shape and n>1 and np.isfinite(y).all() and not np.isnat(dates).any(),'Invalid ranking observations')
    require((dates[1:]>=dates[:-1]).all() and n<2**31 and method in ['uniform','top_profit'] and type(max_pairs) is int and max_pairs>0,'Invalid ranking controls/order')
    groups=dates.astype('datetime64[D]').astype('int64');all_pairs=[];all_weights=[];summary=[]
    for sl in daily_slices(dates):
        z=y[sl];size=len(z);_,counts=np.unique(z,return_counts=True);possible=int((size*size-np.sum(counts*counts))//2)
        target=min(max_pairs,possible);chosen=[];seen=set()
        rng=np.random.default_rng(np.random.SeedSequence([seed,int(groups[sl.start])&0xffffffff]))
        while len(chosen)<target:
            a,b=rng.integers(0,size,size=(2,max(64,2*(target-len(chosen)))))
            for i,j in zip(a,b):
                if z[i]==z[j]:continue
                win,lose=(int(i),int(j)) if z[i]>z[j] else (int(j),int(i))
                key=win*size+lose
                if key in seen:continue
                seen.add(key);chosen.append((win,lose))
                if len(chosen)==target:break
        if not chosen:
            summary.append(dict(date=str(dates[sl.start])[:10],rows=size,pairs=0,weight=0.));continue
        pair=np.asarray(chosen,dtype='int32');w=np.ones(len(pair),float)
        if method=='top_profit':
            pct=(rankdata(z,method='average')-1)/max(1,size-1)
            w=np.clip(z[pair[:,0]]-z[pair[:,1]],1e-4,.2)*(1+4*(pct[pair[:,0]]>.9))
        w*=max_pairs/w.sum();all_pairs.append(pair+sl.start);all_weights.append(w)
        summary.append(dict(date=str(dates[sl.start])[:10],rows=size,pairs=len(pair),weight=float(w.sum())))
    pairs=np.concatenate(all_pairs) if all_pairs else np.empty((0,2),dtype='int32')
    weights=np.concatenate(all_weights) if all_weights else np.empty(0,float)
    return pairs,weights,groups,pd.DataFrame(summary)


def audit_pairs(dates,y,pairs,weights,*,method='uniform',max_pairs=1000):
    dates=np.asarray(dates,dtype='datetime64[ns]');y=np.asarray(y,float);p=np.asarray(pairs);w=np.asarray(weights,float);n=len(y)
    require(p.ndim==2 and p.shape[1]==2 and len(p)==len(w)>0 and np.issubdtype(p.dtype,np.integer),'Invalid pair structure')
    require(p.min()>=0 and p.max()<n and np.isfinite(w).all() and (w>0).all(),'Invalid pair indices/weights')
    require((dates[p[:,0]]==dates[p[:,1]]).all() and (y[p[:,0]]>y[p[:,1]]).all(),'Cross-date or reversed/equal ranking pair')
    require(len(np.unique(p[:,0].astype('int64')*n+p[:,1]))==len(p),'Duplicate ranking pair')
    unique,inv=np.unique(dates,return_inverse=True);g=inv[p[:,0]];total=np.bincount(g,weights=w,minlength=len(unique));active=total>0
    require(abs(total[active]-max_pairs).max()<1e-7,'Unequal date weights')
    if method=='uniform':raw=np.ones(len(w),float)
    else:
        require(method=='top_profit','Unknown pair weighting')
        pct=np.zeros(n,float)
        for sl in daily_slices(dates):pct[sl]=(pd.Series(y[sl]).rank(method='average').to_numpy()-1)/max(1,sl.stop-sl.start-1)
        raw=np.minimum(.2,np.maximum(1e-4,y[p[:,0]]-y[p[:,1]]))*(1+4*(pct[p[:,0]]>.9))
    scale=np.bincount(g,weights=raw,minlength=len(unique));expected=raw*max_pairs/scale[g]
    error=float(np.max(abs(w-expected)));require(error<1e-9,'Pair objective weights mismatch')
    return dict(pairs=len(p),weighted_days=int(active.sum()),date_weight_max_error=float(abs(total[active]-max_pairs).max()),
        pair_weight_max_error=error,method=method,object_weights_used=False)
