import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import build_alpha_shapes as shapes


def test_cardinal_matches_rank_eligible_first_two_moments_and_order():
    raw=np.array([-10.,-.2,-.2,0.,.001,2.,30.]);before=raw.copy()
    z,r=shapes.cardinal_map(raw)
    np.testing.assert_array_equal(raw,before)
    np.testing.assert_allclose(z.mean(),r.mean(),atol=1e-15)
    np.testing.assert_allclose(z.std(ddof=0),r.std(ddof=0),rtol=1e-14)
    np.testing.assert_allclose(shapes.correlation(z,raw,rank=True),1.,rtol=1e-14)
    assert not np.allclose(z,r)


def test_cardinal_ignores_prediction_units_and_neutralizes_constants():
    raw=np.array([-4.,0.,1.,10.]);a,_=shapes.cardinal_map(raw);b,_=shapes.cardinal_map(7*raw+3)
    np.testing.assert_allclose(a,b,rtol=1e-14,atol=1e-15)
    for raw in [np.ones(5),np.array([8.]),np.array([])]:
        z,r=shapes.cardinal_map(raw);np.testing.assert_array_equal(z,np.zeros(len(raw)));np.testing.assert_array_equal(r,np.zeros(len(raw)))
    with pytest.raises(ValueError):shapes.cardinal_map([1,np.nan])


def test_threshold_and_noneligible_fallback_are_exact_before_full_scale():
    old=np.array([.4,-.1,.2,-.3,.05]);raw=np.array([-2.,-1.,0.,20.,np.nan]);eligible=np.array([1,1,1,1,0],dtype=bool)
    score,meta=shapes.cardinal_book(raw,eligible,old)
    assert not meta['date_fallback'] and meta['pre_full_book'][-1]==old[-1]
    np.testing.assert_allclose(score.std(ddof=0),old.std(ddof=0),rtol=1e-14)
    np.testing.assert_allclose(score.mean(),0,atol=1e-15)
    eligible[3]=False;score,meta=shapes.cardinal_book(raw,eligible,old)
    assert meta['date_fallback'];np.testing.assert_array_equal(meta['pre_full_book'],old)
    np.testing.assert_allclose(score,old-old.mean(),rtol=1e-14,atol=1e-15)


def test_cardinal_fallback_can_change_global_rank_without_changing_eligible_rank():
    old=np.array([.4,-.1,.2,-.3,.4]);raw=np.array([-2.,-1.,0.,20.,np.nan]);eligible=np.array([1,1,1,1,0],dtype=bool)
    score,meta=shapes.cardinal_book(raw,eligible,old);control=shapes.rank_book(raw,eligible,old)
    assert shapes.correlation(score,control,rank=True)<1
    np.testing.assert_allclose(shapes.correlation(score[eligible],raw[eligible],rank=True),1,rtol=1e-14)


def test_cubic_preserves_order_and_scale_but_final_centering_can_move_sign():
    old=np.array([-1.,-.1,0.,.1,.1,5.]);before=old.copy();score,degenerate=shapes.cubic_book(old,old)
    assert not degenerate;np.testing.assert_array_equal(old,before)
    assert np.all(np.diff(score[np.argsort(old)])>=0)
    np.testing.assert_allclose(shapes.correlation(score,old,rank=True),1,rtol=1e-14)
    np.testing.assert_allclose(score.std(ddof=0),old.std(ddof=0),rtol=1e-14)
    assert (score[old>0]<0).any()


def example_source():
    rng=np.random.default_rng(42);n=1000;old=rng.normal(size=n);old-=old.mean();eligible=np.ones(n,dtype=bool);eligible[:20]=False
    ridge=rng.lognormal(size=n);hgb=rng.normal(size=n);ridge[~eligible]=np.nan;hgb[~eligible]=np.nan
    rr=shapes.rank_book(ridge,eligible,old);hr=shapes.rank_book(hgb,eligible,old);hb=shapes.full_scale(.5*hr+.5*old,old)[0]
    return pd.DataFrame(dict(trade_date='2020-01-02',security_id=[f'id{i:04d}' for i in range(n)],signal_date='2019-12-31',model_fit_date='2020-01-01',x_eligible=eligible,fallback_reason=np.where(eligible,'none','ineligible'),date_coverage=.98,date_fallback=False,legacy_blend=old,raw_pred_ridge=ridge,raw_pred_hgb=hgb,score_ridge_rank=rr,score_hgb_rank=hr,score_hgb_old_blend=hb))


def test_transform_has_no_label_dependency_and_no_input_mutation():
    q=example_source();before=q.copy(deep=True);a,qa=shapes.transform(q)
    pd.testing.assert_frame_equal(q,before,check_exact=True)
    q['future_label']=np.arange(len(q))*1e20;q['future_strategy_return']=-1e100
    b,qb=shapes.transform(q);pd.testing.assert_frame_equal(a,b,check_exact=True);pd.testing.assert_frame_equal(qa,qb,check_exact=True)
    for arm in shapes.ARMS:np.testing.assert_array_equal(a['alpha_'+arm],.0025*a['score_'+arm])
    assert a.source_model_fit_date_old_cubic.isna().all() and not a.uses_supervised_model_old_cubic.any()


def test_no_overwrite_existing_artifacts(tmp_path,monkeypatch):
    public=tmp_path/'public';private=tmp_path/'private';public.mkdir();sentinel=public/'frozen';sentinel.write_text('immutable')
    monkeypatch.setattr(shapes,'PUB',public);monkeypatch.setattr(shapes,'OUT',private)
    with pytest.raises(FileExistsError):shapes.prepare()
    assert sentinel.read_text()=='immutable' and not private.exists()


def test_eligible_constant_and_full_book_degenerate_fallback_are_distinct():
    old=np.array([-.3,-.1,.1,.3]);score,meta=shapes.cardinal_book(np.ones(4),np.ones(4,dtype=bool),old)
    np.testing.assert_array_equal(meta['eligible_mapped'],np.zeros(4))
    assert meta['degenerate'];np.testing.assert_array_equal(score,old-old.mean())
    score,meta=shapes.cardinal_book(np.ones(4),np.ones(4,dtype=bool),np.ones(4))
    np.testing.assert_array_equal(score,np.zeros(4))
