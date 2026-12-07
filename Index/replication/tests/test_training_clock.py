import numpy as np

from index_build.training_clock import training_mask,verified_price_history


def test_training_excludes_unmatured_labels_equal_day_labels_and_old_windows():
    dates=['2016-12-01','2019-12-02','2019-12-20','2019-12-23','2019-12-24']
    available=['2016-12-02','2019-12-03','2019-12-23','2019-12-24','2019-12-25']
    entry=['2016-12-05','2019-12-04','2019-12-24','2019-12-25','2019-12-26']
    known=['2016-12-12','2019-12-12','2020-01-01','2020-01-03','']
    result=training_mask(dates,known,available,entry,'2020-01-01')
    np.testing.assert_array_equal(result,[False,True,False,False,False])


def test_maturity_clock_rejects_impossible_ordering_and_rolls_by_calendar_year():
    dates=['2017-06-01','2018-06-01','2019-06-01']
    available=['2017-06-02','2018-06-02','2019-06-06']
    entry=['2017-06-05','2018-06-05','2019-06-05'];known=['2017-06-12','2018-06-12','2019-06-12']
    np.testing.assert_array_equal(training_mask(dates,known,available,entry,'2021-01-01'),[False,True,False])


def test_uncertain_price_links_only_affect_past_windows_never_earlier_features():
    import pandas as pd
    calendar=pd.bdate_range('2020-01-01',periods=12).strftime('%Y-%m-%d').to_numpy()
    events=pd.DataFrame({'security_id':['a'],'trade_date':[calendar[4]]})
    ids=np.array(['a']*12)
    valid=verified_price_history(ids,calendar,events,calendar,lookback=3)
    np.testing.assert_array_equal(valid,[True]*4+[False]*3+[True]*5)
    later=pd.concat([events,pd.DataFrame({'security_id':['a'],'trade_date':[calendar[10]]})])
    np.testing.assert_array_equal(verified_price_history(ids,calendar,later,calendar,3)[:10],valid[:10])
