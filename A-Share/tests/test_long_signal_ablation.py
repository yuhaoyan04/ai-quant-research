from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from quant_research.long_signal_ablation import symmetric_rank,mix_signal,signal_specs,signal_gate


def config(): return yaml.safe_load((Path(__file__).parents[1]/'config/long_signal_v70.yaml').read_text())


def test_ranking_preserves_ties_and_ignores_raw_scale():
    a=symmetric_rank([2.,2.,8.])
    np.testing.assert_array_equal(a,symmetric_rank([200.,200.,800.]))
    assert a[0]==a[1] and a[2]==1
    with pytest.raises(ValueError): symmetric_rank([1.,np.nan])


def test_frozen_baseline_arithmetic_and_extreme_ablations():
    rng=np.random.default_rng(42)
    m=rng.uniform(-1,1,(2,30));q,v,b=rng.uniform(-1,1,(3,30))
    expected=.2*m.mean(axis=0)+.25*q-.25*v-.30*b
    np.testing.assert_array_equal(mix_signal(m,q,v,b,model_share=.2),expected)
    np.testing.assert_allclose(mix_signal(m,q,v,b,model_share=1),m.mean(axis=0))
    np.testing.assert_allclose(mix_signal(m,q,v,b,model_share=0),.3125*q-.3125*v-.375*b)


def test_disagreement_reduces_score_at_same_mean_without_future_outcomes():
    m=np.array([[.5,1.],[.5,0.]])
    a=mix_signal(m,np.zeros(2),np.zeros(2),np.zeros(2),model_share=.2,disagreement_penalty=.25)
    assert a[0]>.0 and a[0]>a[1]


def test_candidate_must_beat_the_frozen_original_not_just_new_framework():
    cfg=config();specs=signal_specs(cfg)
    assert len(specs)==90 and len({s['id'] for s in specs})==90
    f=pd.DataFrame([dict(s,sharpe=.8,cagr=.1,max_drawdown=.1,mean_long=.95,audited=True) for s in specs])
    f.loc[f.variant.eq('rf20'),'sharpe']=.9
    original=f.loc[f.variant.eq('control')].copy();original['sharpe']=1.
    g=signal_gate(f,cfg,original)
    assert not any(r['passed'] for r in g)
