import unittest
import pandas as pd
from audit_research_v2_portfolios_v2 import validate_score_clock


class AnnualFitClockRepairTests(unittest.TestCase):
    def test_fit_after_feature_before_trade_is_valid(self):
        g=pd.DataFrame(dict(trade_date=['2020-01-02'],feature_date=['2019-12-31'],model_fit_date=['2020-01-01']))
        validate_score_clock(g,pd.Series(['2019-12-30']))

    def test_fit_on_trade_or_immature_training_is_rejected(self):
        g=pd.DataFrame(dict(trade_date=['2020-01-01'],feature_date=['2019-12-31'],model_fit_date=['2020-01-01']))
        with self.assertRaises(AssertionError):validate_score_clock(g)
        g.trade_date='2020-01-02'
        with self.assertRaises(AssertionError):validate_score_clock(g,pd.Series(['2020-01-01']))

    def test_same_day_feature_is_rejected(self):
        g=pd.DataFrame(dict(trade_date=['2020-01-02'],feature_date=['2020-01-02'],model_fit_date=['2020-01-01']))
        with self.assertRaises(AssertionError):validate_score_clock(g)


if __name__=='__main__':unittest.main()
