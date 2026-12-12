"""Economic invariants and separate authorization for observed-period development."""
import ast
from pathlib import Path
import numpy as np
import pytest
from quant_research.portfolio_development_v89 import covariance,solve,development_scope
from quant_research.convex_risk_weights import risk_weights
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.ingest import ROOT


def test_qp_matches_old_objective_with_negative_reference():
    rng=np.random.default_rng(89);n=60;s=rng.normal(size=n);b=rng.uniform(-.2,1.2,n);r=rng.uniform(.008,.05,n);p=rng.uniform(0,.03,n)
    sigma=.013;c=np.diag(r*r)+sigma*sigma*np.outer(b,b)
    old,info=risk_weights(s,b,r,sigma,p)
    new,cert=solve(.002*symmetric(s),b,c,p)
    np.testing.assert_allclose(new,old,atol=3e-7,rtol=0)
    assert cert['kkt_stationarity']<2e-7
    negative=p.copy();negative[:5]=-.02
    a,_=solve(.002*symmetric(s),b,c,negative);z,_=solve(.002*symmetric(s),b,c,np.maximum(negative,0))
    np.testing.assert_allclose(a,z,atol=3e-7,rtol=0)


def test_covariance_psd_missing_risk_and_identity_limit():
    rng=np.random.default_rng(3);n=10;x=rng.normal(0,.02,(120,n));b=np.linspace(-.2,1.4,n);r=np.linspace(.01,.04,n);m=rng.normal(0,.01,120)
    x[:,:2]=np.nan;x[:110,2]=np.nan
    c=covariance(x,b,r,m,.012)
    assert np.linalg.eigvalsh(c).min()>0
    np.testing.assert_allclose(np.diag(c),r*r+.012**2*b*b,atol=1e-14)
    identity=covariance(x,b,r,m,.012,shrink=1.)
    np.testing.assert_allclose(identity,np.diag(r*r)+.012**2*np.outer(b,b),atol=1e-14)
    # A trailing-window caller never passes observations after the decision.
    full=np.vstack([x,np.ones((5,n))*100]);np.testing.assert_array_equal(c,covariance(full[:120],b,r,m,.012))


def test_whole_account_cross_risk_derivative():
    rng=np.random.default_rng(19);x=rng.normal(size=(8,8));c=x@x.T*.0001;w=np.ones(3)/3;h=rng.uniform(0,.2,5);f=.198
    cross=c[:3,3:]@h;eps=1e-6;gradient=2*f*c[:3,:3]@w+2*cross
    def risk(z):v=np.r_[f*z,h];return v@c@v/f
    numeric=np.array([(risk(w+eps*np.eye(3)[j])-risk(w-eps*np.eye(3)[j]))/(2*eps) for j in range(3)])
    np.testing.assert_allclose(gradient,numeric,atol=1e-12)


def test_development_scope_does_not_unseal_old_fixed_protocol():
    from quant_research.holdout_authorization import evaluation_scope
    config=ROOT/'config/development_v89.yaml'
    assert development_scope(config,'2025-01-02','2026-11-25')['authorization']['model_selection_enabled']
    with pytest.raises(PermissionError):evaluation_scope(config,'2025-01-02','2026-11-25')
    with pytest.raises(ValueError):development_scope(config,'2024-12-31','2026-11-25')
    with pytest.raises(ValueError):development_scope(config,'2025-01-02','2026-11-26')


def test_ledger_arithmetic_unchanged_only_authorization_guard_changed():
    old=(ROOT/'src/quant_research/account_audit_v88.py').read_text()
    expected=old.replace('from quant_research.holdout_authorization import evaluation_scope','from quant_research.portfolio_development_v89 import development_scope').replace("evaluation_scope(ROOT/'config/final_evaluation_v88.yaml'","development_scope(ROOT/'config/development_v89.yaml'")
    assert ast.dump(ast.parse(expected))==ast.dump(ast.parse((ROOT/'src/quant_research/account_audit_v89.py').read_text()))


def test_non_psd_risk_rejected():
    with pytest.raises(ValueError):solve([0,0],[0,0],[[1,2],[2,1]],[.5,.5],name_cap=.5)
