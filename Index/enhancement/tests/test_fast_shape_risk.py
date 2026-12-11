import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import build_fast_shape_risk as fast
from check_fast_shape_risk import independent_fast


def calendar():return pd.Index(pd.bdate_range('2019-01-01','2024-12-31').strftime('%Y-%m-%d'))


def labels(n=300):
    cal=calendar();start=cal.get_loc('2020-01-02');rows=[]
    for arm in fast.ARMS:
        for j in range(n):
            i=start+j;rows.append(dict(label_day=cal[i],source_arm=arm,proxy_available=True,label_known_date=cal[i+1],z_proxy=.01*np.sin(j),raw_forecast_variance=.0001,unknown_legs=0))
    return pd.DataFrame(rows)


def decision(q):
    cal=calendar();i=cal.get_loc(q.label_day.max())+3;return cal,cal[i],cal[i-1]


def test_daily_anchor_is_strictly_previous_not_same_day_source():
    days=['2020-01-02','2020-01-06','2020-01-13']
    assert fast.prior_source(days,'2020-01-02')==''
    assert fast.prior_source(days,'2020-01-06')=='2020-01-02'
    assert fast.prior_source(days,'2020-01-07')=='2020-01-06'


def test_absent_only_proxy_and_invalid_existing_or_missing_availability_rejected():
    r=fast.daily_proxy([.01,np.nan],[True,False],['2020-01-07',''],[.02,-.01],'2020-01-07')
    assert r['proxy_available'] and not r['strict_available'] and r['unknown_legs']==1
    assert r['z_proxy']==.01*.02 and r['unknown_signed_weight']==-.01
    r=fast.daily_proxy([.01,np.nan],[True,True],['2020-01-07','2020-01-07'],[.02,-.01],'2020-01-07')
    assert not r['proxy_available'] and np.isnan(r['z_proxy']) and r['unknown_legs']==0
    r=fast.daily_proxy([.01,.02],[True,True],['2020-01-07',''],[.02,-.01],'2020-01-07')
    assert not r['proxy_available'] and r['missing_availability_legs']==1


def test_late_quote_delays_label_known_and_terminal_without_next_is_unavailable():
    r=fast.daily_proxy([.01],[True],['2020-02-01'],[.02],'2020-01-07')
    assert r['label_known_date']=='2020-02-01' and r['proxy_available']
    r=fast.daily_proxy([.01],[True],['2025-01-02'],[.02],'2024-12-31');assert not r['proxy_available']
    r=fast.daily_proxy([.01],[True],['2024-12-31'],[.02],'');assert not r['proxy_available'] and r['label_known_date']==''


def test_future_and_other_book_perturbation_leaves_past_effective_k_unchanged():
    q=labels();cal=calendar();day='2020-07-06';risk=cal[cal.get_loc(day)-1]
    before=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.2)
    q.loc[q.label_known_date.ge(day),'z_proxy']=1e30;q.loc[q.source_arm.eq(fast.ARMS[1]),'raw_forecast_variance']=1e-30
    assert fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.2)==before


def test_prefix_replay_and_independent_arithmetic():
    q=labels();cal=calendar();day='2020-10-05';risk=cal[cal.get_loc(day)-1]
    full=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],60,1.2345678901234567)
    prefix=q.loc[q.label_known_date.lt(day)];shortcal=cal[:cal.get_loc(day)+1]
    assert fast.estimate_fast(prefix,shortcal,day,risk,fast.ARMS[0],60,1.2345678901234567)==full
    independent=independent_fast(list(q.itertuples(index=False)),list(cal),day,risk,fast.ARMS[0],60,1.2345678901234567)
    for key in ['n','n_eff','sum_w_squared','weighted_mean_z','v_real','v_pred','fast_ratio','effective_k']:np.testing.assert_allclose(full[key],independent[key],rtol=1e-12,atol=1e-18)


def test_decay_uses_original_label_age_not_receipt_order():
    q=labels(100);cal,day,risk=decision(q);before=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.)
    stamps=q.loc[q.source_arm.eq(fast.ARMS[0]),'label_known_date'].to_numpy()[::-1]
    q.loc[q.source_arm.eq(fast.ARMS[0]),'label_known_date']=stamps
    after=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.)
    for key in ['n_eff','v_real','v_pred','fast_ratio','effective_k']:assert before[key]==after[key]


def test_252_day_window_is_before_riskdate_and_never_backfills_unavailable():
    q=labels(300);cal,day,risk=decision(q);before=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.)
    cutoff=before['candidate_label_start'];q.loc[q.label_day.lt(cutoff),'z_proxy']=1e20
    after=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.)
    assert before==after and before['n']<=252 and before['candidate_label_end']<risk
    q.loc[q.label_day.eq(before['last_label_day']),'proxy_available']=False
    fewer=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.);assert fewer['n']==before['n']-1


def test_minimum_count60_is_not_n_eff_and_fallback_preserves_slow_bits():
    q=labels(59);cal,day,risk=decision(q);slow=np.nextafter(1.234,2.)
    r=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,slow)
    assert r['n']==59 and not r['fast_available'] and r['effective_k']==slow
    q=labels(60);cal,day,risk=decision(q);r=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,slow)
    assert r['n']==60 and r['n_eff']<60 and r['fast_available']


def test_finite_weight_variance_correction_and_raw_prediction_units():
    q=labels(2);q['z_proxy']=[-1.,1.,-1.,1.];q.raw_forecast_variance=.5
    cal,day,risk=decision(q);r=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.)
    np.testing.assert_allclose(r['v_real'],2.,rtol=1e-14);np.testing.assert_allclose(r['v_pred'],.5,rtol=1e-14)


def test_floor_no_upper_clip_and_no_multiplication_by_slow():
    q=labels(100);q.raw_forecast_variance=1e-12;cal,day,risk=decision(q)
    r=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,2.)
    assert r['fast_ratio']>1e6 and r['effective_k']==r['fast_ratio']
    high=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1e20);assert high['effective_k']==1e20 and high['floor_active']


def test_fixed_half_lives_have_distinct_response_to_recent_shock():
    q=labels(200);q.z_proxy=0.;q.loc[q.label_day.ge(q.label_day.unique()[-20]),'z_proxy']=np.tile(np.array([-.1,.1]*10),2)
    cal,day,risk=decision(q);a=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],20,1.);b=fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],60,1.)
    assert a['fast_ratio']>b['fast_ratio'] and a['n_eff']<b['n_eff']
    with pytest.raises(ValueError):fast.estimate_fast(q,cal,day,risk,fast.ARMS[0],40,1.)


def test_covariance_sqrt_scaling_and_no_overwrite(tmp_path,monkeypatch):
    root=np.array([[.01,.02]]);d=np.array([.001,.002]);r,s=fast.scale_arrays(root,d,1.);assert r is root and s is d
    r,s=fast.scale_arrays(root,d,4.);np.testing.assert_allclose(r.T@r+np.diag(s),4*(root.T@root+np.diag(d)))
    public=tmp_path/'public';public.mkdir();(public/'frozen').write_text('same')
    monkeypatch.setattr(fast,'PUB',public);monkeypatch.setattr(fast,'OUT',tmp_path/'private')
    with pytest.raises(FileExistsError):fast.prepare()
    assert (public/'frozen').read_text()=='same'
