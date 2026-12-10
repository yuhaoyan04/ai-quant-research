"""Regression checks for adjusted signal timing and execution decomposition."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT.parent/'replication/src'))
from study_adjusted_weekly import features, daily_market, following_session_gate


def test_adjustment_break_and_future_prefix_invariance():
    ix=pd.date_range('2019-01-01',periods=180)
    p=pd.DataFrame({'a':np.exp(np.arange(180)*.001)},index=ix)
    seg=p*0+1
    r=p.pct_change(fill_method=None)
    amount=p*0+100.
    before=features(p,seg,r,amount)
    future=p.copy();future.iloc[151:]*=5
    after=features(future,seg,future.pct_change(fill_method=None),amount)
    for key in ('momentum','reversal','lowvol','adv'):
        pd.testing.assert_frame_equal(before[key].iloc[:151],after[key].iloc[:151])
    seg.iloc[130:]=2
    broken=features(p,seg,r,amount)
    assert pd.isna(broken['momentum'].iloc[150,0])
    assert pd.isna(broken['lowvol'].iloc[150,0])
    assert pd.notna(broken['reversal'].iloc[150,0])


def test_dividend_reference_not_mistaken_for_overnight_loss():
    rows=pd.DataFrame(dict(security_id=['a','b'],instrument_id=['sz.000001','sz.000002'],
        trade_date=['2020-01-02']*2,reference_proxy_return=[.02,0.],execution_eligible=[True,False],
        open=[9.,np.nan],close=[9.18,np.nan],pre_close=[9.,9.],is_st=[0,0],
        modeled_volume_capacity=[1000.,0.]))
    over,intra,buy,sell,capacity,missing=daily_market(rows,pd.Index(['a','b']))
    np.testing.assert_allclose(over*intra,[1.02,1.])
    np.testing.assert_allclose(over,[1.,1.])
    assert buy.tolist()==[True,False]
    assert sell.tolist()==[True,False]
    assert not missing.any()
    np.testing.assert_allclose(capacity,[450.,0.])


def test_next_session_receipt_passes_but_delayed_receipt_is_excluded():
    data=pd.DataFrame(dict(trade_date=['2020-01-03','2020-01-03','2020-01-06','2020-01-07'],
        available_date=['2020-01-06','2020-01-07','2020-01-07','2020-01-08']))
    assert following_session_gate(data).tolist()==[True,False,True,False]


def test_unlisted_security_nullable_st_cannot_trade():
    rows=pd.DataFrame(dict(security_id=['a'],instrument_id=['sz.000001'],trade_date=['2020-01-02'],
        reference_proxy_return=[0.],execution_eligible=[True],open=[9.],close=[9.],pre_close=[9.],
        is_st=pd.Series([0],dtype='Int8'),modeled_volume_capacity=[1000.]))
    _,_,buys,sells,capacity,missing=daily_market(rows,pd.Index(['a','unlisted']))
    assert buys.tolist()==[True,False]
    assert sells.tolist()==[True,False]
    assert missing.tolist()==[False,True]


def test_public_ledger_checker_rejects_cash_and_return_corruption():
    import pytest
    from check_adjusted_weekly import ARMS, check_ledger
    row=dict(trade_date='2020-01-02',nav=1_009_900_000.,net_return=.0099,
        prior_stock_cny=0.,prior_cash_cny=1e9,opening_stock_cny=0.,buy_cny=5e8,sell_cny=0.,
        fees_cny=100_000.,post_trade_stock_cny=5e8,post_trade_cash_cny=499_900_000.,
        close_stock_cny=510_000_000.,overnight_pnl_cny=0.,intraday_pnl_cny=10_000_000.,
        cost_fraction=.0001,turnover_one_way=.25)
    ledger=pd.DataFrame([{**row,'strategy':arm} for arm in ARMS])
    assert check_ledger(ledger)['net_pnl_conservation']
    broken=ledger.copy();broken.loc[0,'post_trade_cash_cny']+=10.
    with pytest.raises(AssertionError,match='Cash trade conservation'):
        check_ledger(broken)
    broken=ledger.copy();broken.loc[0,'net_return']+=.001
    with pytest.raises(AssertionError,match='NAV return identity'):
        check_ledger(broken)
