"""Fixed forecast/factor-prior mixtures, with no outcome-driven daily weights."""
import numpy as np
from scipy.stats import rankdata
from .actual_inventory_cost import inventory_specs, inventory_gate


def signal_specs(config):
    specs=inventory_specs(config)
    for spec in specs: spec['id']=spec['id'].replace('actual69__','signal70__')
    return specs


def symmetric_rank(values):
    values=np.asarray(values,float)
    if not np.isfinite(values).all(): raise ValueError('Forecasts must be finite')
    if len(values)==1: return np.zeros(1)
    return 2*(rankdata(values,method='average')-1)/max(1,len(values)-1)-1


def mix_signal(model_ranks, quality, volatility, beta, *, model_share, disagreement_penalty=0.):
    if not 0<=model_share<=1 or disagreement_penalty<0:
        raise ValueError('Invalid predeclared signal mixture')
    m=np.asarray(model_ranks,float)
    if m.ndim!=2 or not len(m): raise ValueError('Need at least one model rank vector')
    q,v,b=[np.asarray(a,float) for a in (quality,volatility,beta)]
    if m.shape[1]!=len(q) or q.shape!=v.shape or q.shape!=b.shape or not np.isfinite(np.r_[m.ravel(),q,v,b]).all():
        raise ValueError('Misaligned signal inputs')
    score=m.mean(axis=0)
    if disagreement_penalty:
        if len(m)!=2: raise ValueError('The declared disagreement proxy uses two forests')
        score=score-disagreement_penalty*abs(m[0]-m[1])
    prior_scale=(1-model_share)/.8
    # Preserve the arithmetic order of the frozen .20/.25/-.25/-.30 signal.
    return model_share*score+(.25*prior_scale)*q-(.25*prior_scale)*v-(.30*prior_scale)*b


def signal_gate(frame, config, original):
    compatible=frame.copy(); compatible['id']=compatible.id.str.replace('signal70__','actual69__',regex=False)
    gate=inventory_gate(compatible,config)
    g=config['promotion_gate']
    for row in gate:
        a=frame.loc[frame.variant.eq(row['variant'])&frame.label.eq(row['label'])].set_index('cut').sort_index()
        b=original.loc[original.label.eq(row['label'])].set_index('cut').sort_index()
        if not a.index.equals(b.index): raise ValueError('Original baseline pairing mismatch')
        delta=a.sharpe-b.sharpe
        row['frozen_original_wins']=int((delta>0).sum())
        row['frozen_original_gain_median']=float(delta.median())
        row['checks']['beats_frozen_original']=(int((delta>0).sum())>=g['min_paired_sharpe_wins_per_label'] and
            float(delta.median())>=g['min_median_sharpe_gain'] and
            float(a.max_drawdown.median()-b.max_drawdown.median())<=g['max_median_drawdown_increase'] and
            float(a.cagr.min()-b.cagr.min())>=-g['max_worst_cagr_decrease'])
        row['passed']=all(row['checks'].values())
    return gate
