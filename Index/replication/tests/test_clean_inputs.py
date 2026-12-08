import numpy as np
import pandas as pd
import pytest

from index_build.clean_inputs import rank_native_features,label_positions,paired_open_close_labels,known_industries


def test_native_imputation_uses_only_supplied_verified_cohort_and_preserves_ties():
    f=pd.DataFrame({'trade_date':['2020-01-02']*3,'security_id':['a','b','c'],'x':[1.,np.nan,3.],'empty':[np.nan]*3})
    ranks,audit=rank_native_features(f,['x','empty'])
    np.testing.assert_allclose(ranks.x,[-2/3,0,2/3]);np.testing.assert_allclose(ranks['empty'],0)
    assert audit.set_index('feature').at['empty','neutral_no_donor_rows']==3
    # An excluded donor of 100 cannot affect the retained cohort's median.
    f.loc[1,'x']=2.;expected,_=rank_native_features(f,['x','empty'])
    pd.testing.assert_frame_equal(ranks,expected)
    f.loc[0,'x']=np.inf
    with pytest.raises(ValueError,match='Infinite'):rank_native_features(f,['x'])


def test_calendar_labels_cross_years_and_stop_at_the_reserved_boundary():
    days=pd.bdate_range('2023-12-18','2024-01-15').strftime('%Y-%m-%d').to_numpy()
    signals=['2023-12-27','2024-01-12'];entry,end,known,complete=label_positions(days,signals)
    assert days[entry[0]]=='2023-12-29' and days[end[0]]=='2024-01-05' and days[known[0]]=='2024-01-08'
    np.testing.assert_array_equal(complete,[True,False])


def test_open_and_close_labels_use_distinct_endpoints_and_declared_halts():
    gross=np.array([[1.02],[1.03],[.99]]);overnight=np.array([[1.01],[1.01],[.98]])
    valid=np.ones_like(gross,dtype=bool);observed=valid.copy()
    op,cl=paired_open_close_labels(gross,overnight,valid,observed)
    np.testing.assert_allclose(op,1.02*1.03*.98/1.01-1);np.testing.assert_allclose(cl,1.03*.99-1)
    altered=gross.copy();altered[-1]=1.9
    op2,cl2=paired_open_close_labels(altered,overnight,valid,observed)
    np.testing.assert_array_equal(op,op2);assert cl2[0]!=cl[0]
    valid[1]=False
    assert np.isnan(paired_open_close_labels(gross,overnight,valid,observed)[0]).all()


def test_industry_requires_both_dates_and_never_reads_future_classifications():
    f=pd.DataFrame({'trade_date':['2020-01-02']*4,'industry_snapshot_date':['2019-01-01']*4,
                    'industry_update_date':['2019-01-01','2020-01-03',None,'2020-01-02'],
                    'industry_broad_code':['A','B','C','D']})
    groups,valid=known_industries(f)
    assert groups.tolist()==['A','UNKNOWN','UNKNOWN','D']
    assert valid.tolist()==[True,False,False,True]
