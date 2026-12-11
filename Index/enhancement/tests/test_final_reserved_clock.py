from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from final_reserved_clock import Feedback,ReferenceBook,observe


def book(day,arm='head'):
    return ReferenceBook(day,arm,pd.Index(['one','two']),np.array([.08,-.04]),.000002,day)


def quotes(day,x):
    return pd.DataFrame({'reference_proxy_return':[x,.01],'available_date':[day,day]},index=['one','two'])


def test_decision_day_reference_uses_strictly_earlier_complete_book():
    dates=pd.Index(pd.bdate_range('2024-12-20',periods=30).strftime('%Y-%m-%d'))
    old=book(dates[0]);clock=Feedback(dates,[],[],[old],dates[-1])
    for i in range(1,22):
        clock.close(dates[i],quotes(dates[i],.001*i))
        if i==5:clock.add(book(dates[i]))
    assert clock.daily[4]['source_decision_date']==dates[0]
    assert clock.daily[5]['source_decision_date']==dates[5]
    w=clock.windows[0]
    assert w['label_start']==dates[1] and w['label_end']==dates[20] and w['label_available_date']==dates[21]
    expected=np.arange(1,21)*.001*.08-.01*.04
    np.testing.assert_allclose(w['realized_variance_proxy'],expected.var(ddof=1),atol=1e-18)
    assert w['proxy_available']


def test_invalid_and_late_receipts_differ_from_absent_valuation_carry():
    b=book('2024-12-30')
    q=quotes('2025-01-07',.01)
    r=observe(b,q,'2025-01-02','2025-01-03','2025-02-01')
    assert r['label_known_date']=='2025-01-07'
    r=observe(b,q.iloc[:1],'2025-01-02','2025-01-03','2025-02-01')
    assert r['proxy_available'] and not r['strict_available'] and r['unknown_legs']==1 and r['z_proxy']==.08*.01
    q.loc['two','reference_proxy_return']=np.nan
    r=observe(b,q,'2025-01-02','2025-01-03','2025-02-01')
    assert not r['proxy_available'] and r['invalid_existing_row_legs']==1 and np.isnan(r['z_proxy'])


def test_future_labels_cannot_change_already_mature_fast_or_slow_multiplier():
    days=pd.Index(pd.bdate_range('2023-08-01',periods=200).strftime('%Y-%m-%d'))
    labels=[dict(label_day=day,source_arm='head',proxy_available=True,label_known_date=days[i+1],
        z_proxy=.001*(-1)**i,raw_forecast_variance=1e-7,unknown_legs=0)
        for i,day in enumerate(days[:-1])]
    windows=[dict(source_arm='head',source_decision_date=days[i],label_start=days[i+1],
        label_end=days[i+20],label_available_date=days[i+21],proxy_available=True,
        forecast_variance=1e-7,realized_variance_proxy=3e-7,unknown_leg_days=0,unknown_abs_weight_day_sum=0.)
        for i in range(0,160,4)]
    t=days[120];r=days[119]
    clock=Feedback(days,labels,windows,[book(days[110])],days[-1])
    before=clock.scales(t,r)['head']
    assert before['fast_available'] and before['slow_n']>=13 and before['effective_k']>=before['slow_k']
    for x in clock.daily:
        if x['label_known_date']>=t or x['label_day']>=r:x['z_proxy']=-99.
    for x in clock.windows:
        if x['label_available_date']>=t or x['label_end']>=r:x['realized_variance_proxy']=99.
    assert before==clock.scales(t,r)['head']


def test_single_attempt_needs_canonical_stage_and_cannot_be_consumed_twice(tmp_path,monkeypatch):
    import json
    import study_final_reserved as final
    from audit_weekly_subsets_independent import digest
    analysis=tmp_path/'analysis';public=analysis/'final-reserved';freeze=analysis/'freeze'
    config=tmp_path/'config'
    for directory in [public,freeze,config]:directory.mkdir(parents=True)
    protocol=freeze/'protocol.json';protocol.write_text('{}')
    inp=public/final.LOCK_NAME;inp.write_text('{"locked":true}')
    canonical=freeze/'attempt-001.json'
    payload=dict(candidate=final.MEAN,protocol_sha256=final.PLAN_PIN,inputs_sha256=digest(inp))
    canonical.write_text(json.dumps(payload))
    stage=dict(**payload,registered_attempt_sha256=digest(canonical),attempts_started=1,
               selected_candidate_test_access_authorized=True,test_based_model_selection_allowed=False)
    import pytest
    monkeypatch.setattr(final,'PLAN',protocol);monkeypatch.setattr(final,'OUT',public)
    monkeypatch.setattr(final,'ANALYSIS',analysis)
    monkeypatch.setattr(final,'build_lock',lambda:{'locked':True})
    calls=[];monkeypatch.setattr(final,'evaluate',lambda:calls.append(1))
    gate=config/'final-evaluation-stage.json';gate.write_text(json.dumps({**stage,'registered_attempt_sha256':'bad'}))
    with pytest.raises(ValueError,match='canonical'):final.run(freeze/'copied-attempt.json')
    with pytest.raises(ValueError,match='stage'):final.run(canonical)
    assert not (public/'consumed.json').exists()
    gate.write_text(json.dumps(stage));final.run(canonical)
    with pytest.raises(FileExistsError):final.run(canonical)
    assert calls==[1]
