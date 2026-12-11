import unittest
import numpy as np
import pandas as pd
from audit_final_reserved import fee_components,fill_audit,risk_exposures


class IndependentFinalAuditTests(unittest.TestCase):
    def test_no_trade_no_fees(self):
        np.testing.assert_array_equal(fee_components(np.zeros(2),np.ones(2),np.ones(2),False,'2025-01-06'),np.zeros(5))

    def test_sell_duty_and_unscaled_impact(self):
        n=np.array([1e6]);adv=np.array([1e8]);vol=np.array([.02])
        buy=fee_components(n,adv,vol,False,'2025-01-06');sell=fee_components(n,adv,vol,True,'2025-01-06')
        self.assertEqual(sell[1]-buy[1],500.)
        self.assertAlmostEqual(buy[-1],.5*.02*1e6*np.sqrt(1e6/1e8))

    def test_directional_limits_and_cash_funding(self):
        opening=np.array([100.,0.]);adv=np.ones(2)*1e6;vol=np.zeros(2);capacity=np.ones(2)*1e6
        target=np.array([0.,100.]);allowed={'buy':np.array([True,True]),'sell':np.array([False,True])}
        buy=np.array([0.,0.]);sell=np.zeros(2)
        fees,cash,diag=fill_audit(opening,0.,target,buy,sell,adv,vol,capacity,allowed,'2025-01-06')
        self.assertEqual(fees.sum(),0.);self.assertEqual(cash,0.);self.assertEqual(diag['direction_blocked_cny'],100.)
        with self.assertRaises(AssertionError):fill_audit(opening,0.,target,np.array([0.,100.]),sell,adv,vol,capacity,allowed,'2025-01-06')

    def test_risk_k_once_and_cash_active_share(self):
        ctx={'root':np.array([[.1,.2]]),'d':np.array([.01,.02]),'h':np.eye(2),'beta_style':np.ones(2)}
        a=np.array([.02,-.03]);r=risk_exposures(ctx,np.array([0,1]),a,.01,4)
        self.assertEqual(r['used'],2*r['base']);self.assertAlmostEqual(r['share'],.03)


if __name__=='__main__':unittest.main()
