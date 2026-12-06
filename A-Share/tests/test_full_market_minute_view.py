import numpy as np
import pandas as pd
from quant_research.full_market_minute_view import validate_bars


def bars():
    stamps=pd.date_range("2024-01-02 14:40",periods=4,freq="5min")
    return pd.DataFrame(dict(security_id="s",trade_date=stamps.normalize(),timestamp=stamps,
        open=10.,high=10.1,low=9.9,close=10.,shares=100,amount=1000.,quote_valid=True,trades_valid=True,qfq_multiplier=.5))


def test_bad_close_preserved_but_cannot_create_adjusted_return_or_fill_price():
    f=bars();f.loc[1,"close"]=20
    out=validate_bars(f)
    assert out.loc[1,"close"]==20 and out.loc[1,"prior_quote_valid"]
    assert not out.loc[1,"quote_valid"] and not out.loc[1,"trades_valid"]
    assert np.isnan(out.loc[1,"qfq_close"]) and np.isnan(out.loc[1,"execution_qfq_vwap"])
    assert out.loc[[1,2],"return_5m"].isna().all()
    assert out.loc[3,"return_5m"]==0


def test_quote_only_is_distinct_from_positive_trade():
    f=bars();f.loc[1,["shares","amount"]]=0
    out=validate_bars(f)
    assert out.loc[1,"quote_valid"] and not out.loc[1,"trades_valid"]
    assert out.loc[1,"qfq_close"]==5 and np.isnan(out.loc[1,"execution_qfq_vwap"])


def test_negative_and_infinite_quantities_are_unusable_without_replacing_prices():
    f=bars();f["shares"]=f.shares.astype(float);f.loc[1,"shares"]=-100;f.loc[2,"shares"]=np.inf
    out=validate_bars(f)
    assert out.loc[[1,2],"quantity_quality_invalid"].all()
    assert out.loc[[1,2],"quote_valid"].all() and not out.loc[[1,2],"trades_valid"].any()
    assert out.loc[[1,2],"execution_qfq_vwap"].isna().all()


def test_time_ambiguity_not_silently_deduplicated_or_forward_filled():
    f=bars();f.loc[1,"timestamp"]=f.loc[0,"timestamp"]
    out=validate_bars(f)
    assert len(out)==4 and not out.loc[[0,1],"quote_valid"].any()
    assert out.loc[[0,1],"qfq_close"].isna().all()


def test_daily_extrema_are_not_part_of_the_intraday_quality_decision():
    f=bars();a=validate_bars(f)
    f["daily_high"]=1.;f["daily_low"]=30.
    b=validate_bars(f)
    pd.testing.assert_series_equal(a.quote_valid,b.quote_valid)
    pd.testing.assert_series_equal(a.execution_qfq_vwap,b.execution_qfq_vwap)
