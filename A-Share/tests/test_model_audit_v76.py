"""Adversarial training-contract tests, independent of local market files."""
import os,subprocess,sys
from pathlib import Path
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from quant_research.model_audit_v76 import (training_rows,equal_date_weights,daily_statistics,
    linear_certificate,replay_bootstrap,factor_weights)


def test_maturity_equal_to_cutoff_and_missing_targets_are_excluded():
    d=np.array(['2019-12-18','2019-12-19','2019-12-20','2019-12-23','2020-01-02'],dtype='datetime64[ns]')
    k=np.array(['2019-12-31','2020-01-01','NaT','2019-12-31','2020-01-10'],dtype='datetime64[ns]')
    np.testing.assert_array_equal(training_rows(d,k,[1,2,3,np.nan,5],'2010-01-01','2020-01-01'),[0])


@pytest.mark.parametrize('start,cut',[('2010-01-01','2025-02-01'),('2020-01-01','2019-01-01')])
def test_training_cannot_enter_reserved_period(start,cut):
    with pytest.raises(ValueError,match='boundary'):training_rows(['2019-01-01'],['2019-01-10'],[1],start,cut)


def test_equal_dates_with_unequal_counts_and_shuffled_rows():
    d=np.array(['2020-01-01','2020-01-02','2020-01-01','2020-01-01'],dtype='datetime64[ns]')
    w=equal_date_weights(d)
    np.testing.assert_allclose(w,[2/3,2,2/3,2/3])
    assert w.sum()==pytest.approx(4)
    assert w[[0,2,3]].sum()==pytest.approx(w[1])


@pytest.mark.parametrize('dates',[[],['NaT']])
def test_invalid_weight_dates_rejected(dates):
    with pytest.raises(ValueError):equal_date_weights(dates)


def test_centered_statistic_reconstruction_excludes_only_missing_y():
    rng=np.random.default_rng(4);x=rng.normal(size=(100,4));y=rng.normal(size=(100,4));y[0]=np.nan
    x[0]=1e10;g,b,m,n,ic=daily_statistics(x,y,ic=True)
    aug=np.c_[np.ones(99),x[1:]]
    np.testing.assert_allclose(g,aug.T@aug/99,atol=1e-13)
    np.testing.assert_allclose(b,aug.T@y[1:]/99,atol=1e-13)
    assert n==99 and np.isfinite(ic).all()


def test_constant_factor_ic_remains_undefined_not_infinite():
    x=np.c_[np.ones(40),np.arange(40)];y=np.tile(np.arange(40)[:,None],(1,4))
    _,_,_,_,ic=daily_statistics(x,y,ic=True)
    assert np.isnan(ic[0]) and ic[1]==pytest.approx(1)
    values,w=factor_weights(np.array([ic,ic]),True)
    np.testing.assert_allclose(w,[0,1])


@pytest.mark.parametrize('raw',[False,True])
def test_date_weighted_ridge_matches_independent_estimator(raw):
    rng=np.random.default_rng(17);x=rng.normal(size=(100,5))*([1,10,100,1000,10000] if raw else 1)
    y=rng.normal(size=100);w=np.r_[np.full(20,2.5),np.full(80,.625)]
    aug=np.c_[np.ones(100),x];g=(aug.T*w)@aug/w.sum();b=aug.T@(y*w)/w.sum()
    scale=np.sqrt(np.diag(g[1:,1:])-g[0,1:]**2) if raw else np.ones(5)
    fit=Ridge(alpha=.01*w.sum()).fit(x/scale,y,sample_weight=w)
    coef=np.r_[fit.intercept_,fit.coef_/scale]
    cert=linear_certificate(g,b,coef,'ridge',raw=raw)
    assert cert['stationarity_max']<1e-10
    bad=coef.copy();bad[0]+=.01
    with pytest.raises(ValueError,match='intercept'):linear_certificate(g,b,bad,'ridge',raw=raw)
    bad=coef.copy();bad[1]+=.01
    with pytest.raises(ValueError):linear_certificate(g,b,bad,'ridge',raw=raw)


def test_bootstrap_replay_matches_saved_sklearn_tree():
    import sklearn
    if sklearn.__version__!='1.9.1':pytest.skip('Specifically audits the pinned 1.9.1 weighted-bootstrap semantics')
    from sklearn.ensemble import RandomForestRegressor
    rng=np.random.default_rng(7);x=rng.normal(size=(200,3));y=rng.normal(size=200)
    weights=np.r_[np.full(20,5),np.full(180,100/180)]
    model=RandomForestRegressor(n_estimators=3,max_depth=3,bootstrap=True,max_samples=.5,random_state=42).fit(x,y,sample_weight=weights)
    for tree in model.estimators_:
        replay=replay_bootstrap(weights,y,tree.random_state,model._n_samples_bootstrap)
        assert replay['unique']==tree.tree_.n_node_samples[0]
        assert replay['mean']==pytest.approx(tree.tree_.value[0,0,0],abs=1e-13)
        assert tree.tree_.weighted_n_node_samples[0]==model._n_samples_bootstrap


def test_bad_bootstrap_weights_rejected():
    with pytest.raises(ValueError,match='weights'):replay_bootstrap([1,0],[1,2],42,10)


def test_ic_equal_direction_does_not_equal_positive_raw_average():
    ic=np.array([[.1,-.4,0],[.3,-.2,0]])
    mean,w=factor_weights(ic,True);np.testing.assert_allclose(w,[.5,-.5,0])
    _,w=factor_weights(ic,False);np.testing.assert_allclose(w,[.4,-.6,0])


def test_contract_checks_survive_python_optimization():
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
    code="from quant_research.model_audit_v76 import training_rows;training_rows(['2025-02-01'],['2025-02-10'],[1],'2010-01-01','2025-03-01')"
    p=subprocess.run([sys.executable,'-O','-c',code],env=env,capture_output=True,text=True)
    assert p.returncode!=0 and 'boundary violation' in p.stderr


def test_catboost_native_schema_survives_serialization(tmp_path):
    catboost=pytest.importorskip('catboost');import joblib
    from quant_research.model_audit_v76 import stored_feature_count
    x=np.arange(120,dtype=float).reshape(40,3);y=np.sin(np.arange(40))
    model=catboost.CatBoostRegressor(iterations=2,depth=2,thread_count=1,verbose=False,allow_writing_files=False).fit(x,y)
    joblib.dump(model,tmp_path/'model.joblib');restored=joblib.load(tmp_path/'model.joblib')
    assert stored_feature_count(restored,'catboost')==3
    np.testing.assert_allclose(restored.predict(x),model.predict(x))
    from types import SimpleNamespace
    with pytest.raises(ValueError,match='schema'):stored_feature_count(SimpleNamespace(feature_names_=['wrong']),'catboost')
