import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from build_final_quote_inputs import restore_partition,adjust_year,valid_book,authorized,merge_capital_asof
from index_build.weekly_enhancement import rebalance_dates


def empty_state():
    return pd.DataFrame(columns=['mark_close','adjustment_segment','adjustment_scale','adjusted_mark_close','session'])


def raw(day,mark=10.,reference=10.,security='A',traded=True):
    return pd.DataFrame(dict(security_id=[security],instrument_id=['sz.000001'],trade_date=pd.to_datetime([day]),
        available_date=pd.to_datetime([day])+pd.Timedelta(days=1),observed_trade=[traded],execution_eligible=[traded],
        mark_close=[mark],pre_close=[reference],open=[mark],high=[mark],low=[mark],close=[mark]))


def test_restore_retains_securities_absent_entire_following_year():
    old=pd.DataFrame(dict(security_id=['EXIT','LIVE'],trade_date=pd.to_datetime(['2023-12-29']*2),
        mark_close=[4.,10.],adjustment_segment=[3,1],adjustment_scale=[2.,1.],adjusted_mark_close=[8.,10.]))
    state,n=restore_partition(old,empty_state(),0)
    live=old.loc[old.security_id.eq('LIVE')].copy();live.trade_date=pd.to_datetime(['2024-12-31'])
    last,m=restore_partition(live,state,n)
    assert set(last.index)=={'EXIT','LIVE'} and last.loc['EXIT','adjustment_segment']==3
    assert last.loc['EXIT','session']==0 and last.loc['LIVE','session']==1 and m==1


def test_crossyear_adjustment_and_code_change_preserve_known_carry():
    f,state,_=adjust_year(raw('2024-12-31',10.,10.),empty_state(),0)
    q=raw('2025-01-02',10.,999.,traded=False);q.instrument_id='sz.001001'
    g,end,_=adjust_year(q,state,1)
    assert g.reference_proxy_return.iloc[0]==0 and g.adjustment_linked.iloc[0]
    assert g.adjusted_mark_close.iloc[0]==f.adjusted_mark_close.iloc[-1]
    assert g.adjusted_open.isna().all() and g.adjustment_segment.iloc[0]==f.adjustment_segment.iloc[-1]


def test_gap_creates_new_segment_without_erasing_earlier_security_state():
    _,state,_=adjust_year(raw('2023-12-29',10.,10.),empty_state(),0)
    g,_,_=adjust_year(raw('2025-01-02',12.,10.),state,3)
    assert g.adjustment_status.iloc[0]=='calendar_gap_anchor'
    assert np.isnan(g.reference_proxy_return.iloc[0])
    assert g.adjustment_segment.iloc[0]==state.loc['A','adjustment_segment']+1
    assert g.adjusted_mark_close.iloc[0]==12.


def test_future_append_does_not_modify_original_frame_or_state():
    f,state,_=adjust_year(raw('2024-12-31',10.,10.),empty_state(),0);a=f.copy(deep=True);b=state.copy(deep=True)
    adjust_year(raw('2025-01-02',10000.,1.),state,1)
    pd.testing.assert_frame_equal(f,a,check_exact=True);pd.testing.assert_frame_equal(state,b,check_exact=True)


def test_book_nan_duplicate_and_missing_member_rejected():
    b=pd.Series(np.repeat(.001,1000),index=[str(i) for i in range(1000)]);valid_book(b)
    for bad in [b.iloc[:-1],b.set_axis(['duplicate']*1000),b.mask(b.index=='0',np.nan)]:
        with pytest.raises(ValueError):valid_book(bad)


def test_global_weekly_continuation_does_not_rebalance_jan2():
    c=pd.Index(['2020-01-02','2024-12-30','2024-12-31','2025-01-02','2025-01-06'])
    global_dates=rebalance_dates(c,'2020-01-02','2025-01-06')
    assert '2025-01-02' not in global_dates and '2025-01-06' in global_dates
    assert '2025-01-02' in rebalance_dates(c,'2025-01-02','2025-01-06')


def test_future_capital_perturbation_does_not_change_prior_asof():
    req=pd.DataFrame(dict(trade_date=pd.to_datetime(['2026-11-23']),instrument_id=['A']))
    ev=pd.DataFrame(dict(trade_date=pd.to_datetime(['2026-11-20','2026-12-08']),instrument_id=['A','A'],shares=[1.,999.]))
    ev['capital_event_date']=ev.trade_date
    a=merge_capital_asof(req,ev);ev.loc[1,'shares']=-1e100;b=merge_capital_asof(req,ev)
    pd.testing.assert_frame_equal(a,b,check_exact=True)
    assert a.shares.iloc[0]==1. and a.capital_event_date.iloc[0]<req.trade_date.iloc[0]


def test_wrong_authorization_rejected_before_any_quote_access(tmp_path):
    (tmp_path/'protocol.json').write_text('{}')
    with pytest.raises(ValueError,match='exact single-candidate'):authorized(final=tmp_path)
