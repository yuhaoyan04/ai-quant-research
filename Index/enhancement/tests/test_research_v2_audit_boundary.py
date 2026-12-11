"""Regression for the audit-only IPO anchor/60-session availability boundary."""
import unittest
import numpy as np
import pandas as pd
from research_v2_signals import price_context


class SegmentAvailabilityBoundary(unittest.TestCase):
    def test_segment_identity_does_not_need_anchor_return(self):
        days=pd.bdate_range('2015-11-02',periods=62).strftime('%Y-%m-%d')
        returns=np.sin(np.arange(62)/5)*.01;returns[0]=np.nan
        q=pd.DataFrame(dict(trade_date=days,available_date=list(days[1:])+['2016-01-27'],
          security_id='s',reference_proxy_return=returns,adjustment_segment=1))
        f=pd.DataFrame(dict(trade_date=[days[61]],feature_date=[days[60]],security_id=['s'],x_eligible=[False]))
        c=price_context(f,q)
        self.assertTrue(c.price_context_eligible.iloc[0])
        self.assertAlmostEqual(c.lag_volatility_60d.iloc[0],returns[1:61].std(ddof=1))
        self.assertAlmostEqual(c.beta_raw_60d.iloc[0],1.)
        self.assertTrue(np.isnan(c.beta_rank.iloc[0]))


if __name__=='__main__':unittest.main()
