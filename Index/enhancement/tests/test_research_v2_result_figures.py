import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import build_research_v2_result_figures as display


class CompleteDevelopmentDisplayTests(unittest.TestCase):
    def test_partial_handoff_rejected_before_any_manifest_read(self):
        value=display.contract();value['all_results_ready']=False
        with patch.object(display,'read_manifest',side_effect=RuntimeError('must not read')):
            with self.assertRaises(AssertionError):display.require_complete(value)

    def test_float_and_missing_roundtrip_without_decimal_quantization(self):
        number=np.nextafter(1.,2.)
        rows=display.clean_records(pd.DataFrame({'number':[number,np.nan]}))
        encoded=json.dumps(rows,allow_nan=False)
        self.assertEqual(json.loads(encoded)[0]['number'],number)
        self.assertIsNone(json.loads(encoded)[1]['number'])

    def test_checkout_paths_cannot_fall_back_to_other_roots(self):
        for value in ['/tmp/original/Index/example.csv','../Index/example.csv','enhancement/../secret.csv']:
            with self.assertRaises(ValueError):display.local(value)

    def test_full_rolling_counts_and_paired_cost_population(self):
        r=np.sin(np.arange(1212)/17)*.001;fee=np.full(1212,.00001)
        d=pd.DataFrame(dict(strategy='N0',trade_date=pd.bdate_range('2020-01-02',periods=1212).strftime('%Y-%m-%d'),
            gross_active=r+fee,incremental_cost=fee,net_active=r,fees_cny=1.,missing_held_return_weight=0.,outside_weight=0.))
        q=pd.DataFrame(dict(strategy='N0',status=['Solved']*257,target_alpha=.001,postfill_alpha=.0008,
            expected_trade_cost_fraction=[.001]*256+[np.nan],filled_cost_fraction=[.002]*256+[.99],
            planned_forecast_te_used=.006,postfill_forecast_te_used=.007,
            desired_cny=100.,missing_input_cny=0.,direction_blocked_cny=0.,capacity_blocked_cny=0.,cash_blocked_cny=0.,filled_cny=100.,
            used_risk_breach=False,base_risk_breach=False,whole_share_breach=False,whole_name_breach=False,whole_industry_breach=False,whole_beta_breach=False))
        with patch.object(display,'ACTIVE',['N0']):risk,bridge,_=display.summarize_display(d,q)
        self.assertEqual(risk.nonmissing.tolist(),[1193,961])
        self.assertAlmostEqual(bridge.actual_cost_per_decision.iat[0],.002)
        self.assertGreater(bridge.actual_cost_per_decision_all.iat[0],.002)
        self.assertEqual(bridge.expected_cost_decisions.iat[0],256)
        self.assertAlmostEqual(bridge.annual_arithmetic_gross.iat[0]-bridge.annual_arithmetic_incremental_cost.iat[0],bridge.annual_arithmetic_net.iat[0])
        d.loc[4,'gross_active']+=.01
        with patch.object(display,'ACTIVE',['N0']):
            with self.assertRaises(AssertionError):display.summarize_display(d,q)


if __name__=='__main__':unittest.main()
