import pandas as pd
from index_build.history_market import unscaled_trade_conflicts


def test_unknown_units_cannot_hide_an_independently_observed_trade_on_a_native_halt():
    native=pd.DataFrame(dict(trade_date=['2024-01-02','2024-01-03'],observed_trade=[False,False]))
    independent=pd.DataFrame(dict(trade_date=['2024-01-02','2024-01-03'],provider_volume=[123.45,0.],provider_amount=[678.9,0.]))
    found=unscaled_trade_conflicts(native,independent)
    assert found.trade_date.tolist()==['2024-01-02']
