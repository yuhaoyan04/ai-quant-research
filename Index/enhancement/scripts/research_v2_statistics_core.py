"""Reusable paired circular-block statistics with explicit nested trial families."""
import numpy as np
from summarize_final_reserved import holm


def information_ratio(values, axis=None):
    x = np.asarray(values, float); m = x.mean(axis=axis); s = x.std(axis=axis, ddof=1)
    return np.divide(np.sqrt(252)*m, s, out=np.zeros_like(m), where=s > 1e-15)


def contrasts(returns, candidates, passive, references, families, block, draws=2000, seed=852):
    n = len(returns); rng = np.random.default_rng(seed)
    starts = rng.integers(0,n,size=(draws,(n+block-1)//block))
    ix = ((starts[...,None]+np.arange(block)) % n).reshape(draws,-1)[:,:n]
    ir, boot_ir, logs, boot_logs = {}, {}, {}, {}
    base = returns[passive].to_numpy()
    for name in returns:
        r = returns[name].to_numpy(); a = r-base; z = np.log1p(r)-np.log1p(base)
        ir[name] = float(information_ratio(a)); boot_ir[name] = information_ratio(a[ix],axis=1)
        logs[name] = float(z.mean()); boot_logs[name] = z[ix].mean(axis=1)
    rows=[]
    for arm in candidates:
        for ref in references:
            di = ir[arm]-ir[ref]; bi = boot_ir[arm]-boot_ir[ref]
            dz = logs[arm]-logs[ref]; bz = boot_logs[arm]-boot_logs[ref]
            rows.append(dict(candidate=arm,reference=ref,block_sessions=block,draws=draws,seed=seed,
                delta_active_ir=di,delta_ir_ci_low=float(np.quantile(bi,.025)),delta_ir_ci_high=float(np.quantile(bi,.975)),
                delta_ir_centered_one_sided_p=float((1+np.count_nonzero(bi-di >= di))/(draws+1)),
                geometric_net_increment=float(np.expm1(252*dz)),net_increment_ci_low=float(np.expm1(252*np.quantile(bz,.025))),
                net_increment_ci_high=float(np.expm1(252*np.quantile(bz,.975))),
                net_centered_one_sided_p=float((1+np.count_nonzero(bz-dz >= dz))/(draws+1))))
    for family, names in families.items():
        selected=[r for r in rows if r['candidate'] in names]
        assert len(selected)==len(names)*len(references)
        for metric in ['delta_ir','net']:
            adjusted=holm([r[metric+'_centered_one_sided_p'] for r in selected])
            for row,p in zip(selected,adjusted): row[f'holm{len(selected)}_{metric}']=p
    return rows
