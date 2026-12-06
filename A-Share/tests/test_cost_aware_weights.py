import numpy as np
import pytest
from scipy.stats import rankdata
from quant_research.cost_aware_weights import proximal_weights


def test_proximal_allocation_is_full_invested_positive_and_capped():
    rng=np.random.default_rng(11);n=60
    w=proximal_weights(rng.normal(size=n),rng.uniform(.01,.04,n),np.full(n,1/n))
    assert w.sum()==pytest.approx(1,abs=1e-10)
    assert w.min()>=0 and w.max()<=3/n+1e-12


def test_turnover_penalty_reduces_distance_from_the_same_previous_portfolio():
    rng=np.random.default_rng(12);n=40;s=rng.normal(size=n);sigma=rng.uniform(.01,.04,n)
    p=rng.uniform(size=n);p=p/p.sum()
    plain=proximal_weights(s,sigma,p,0)
    penalized=proximal_weights(s,sigma,p,.8)
    assert abs(penalized-p).sum()<=abs(plain-p).sum()+1e-10


def test_proximal_solution_satisfies_kkt_conditions():
    rng=np.random.default_rng(13);n=40;s=rng.normal(size=n);sigma=rng.uniform(.01,.04,n)
    p=np.full(n,1/n);tau=.25;w=proximal_weights(s,sigma,p,tau)
    risk=n*np.clip(sigma/np.median(sigma),.5,2)**2
    alpha=2*(rankdata(s)-1)/(n-1)-1
    interior=(w>1e-8)&(w<3/n-1e-8)&(abs(w-p)>1e-8)
    lam=(alpha-risk*w-tau*np.sign(w-p))[interior]
    assert len(lam)>0 and np.ptp(lam)<1e-8
    flat=(abs(w-p)<1e-8)&(w>1e-8)&(w<3/n-1e-8)
    assert (abs((alpha-risk*w-lam[0])[flat])<=tau+1e-8).all()
