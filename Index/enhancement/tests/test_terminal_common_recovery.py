import itertools
import unittest
import numpy as np
import pandas as pd
from terminal_common_recovery import common_ratio_bounds,annualized_relative,terminal_status


class CommonRecoveryTests(unittest.TestCase):
    def test_all_small_vertices_match_fractional_roots(self):
        rng=np.random.default_rng(852)
        for n in range(1,7):
            a=rng.uniform(0,20,n);b=rng.uniform(0,20,n);kn,kr=23.,17.
            ratios=[(kn+a@v)/(kr+b@v) for v in map(np.asarray,itertools.product([0.,1.],repeat=n))]
            result=common_ratio_bounds(kn,kr,a,b)
            self.assertAlmostEqual(result['minimum'],min(ratios),places=12)
            self.assertAlmostEqual(result['maximum'],max(ratios),places=12)

    def test_same_asset_recovery_cannot_be_different_between_accounts(self):
        result=common_ratio_bounds(100.,100.,[50.],[50.])
        self.assertEqual(result['minimum'],1.);self.assertEqual(result['maximum'],1.)
        self.assertLess(100/150,result['minimum'])

    def test_proportional_accounts_and_known_only(self):
        result=common_ratio_bounds(20.,10.,[8.,16.],[4.,8.])
        self.assertAlmostEqual(result['minimum'],2.);self.assertAlmostEqual(result['maximum'],2.)
        result=common_ratio_bounds(30.,20.,[],[])
        self.assertEqual(result['minimum'],1.5);self.assertEqual(result['maximum'],1.5)

    def test_zero_numerator_and_normalization(self):
        result=common_ratio_bounds(0.,10.,[5.],[2.]);self.assertEqual(result['minimum'],0.)
        self.assertEqual(annualized_relative(1.,1.,1212),0.)
        self.assertEqual(annualized_relative(0.,1.,1212),-1.)

    def test_invalid_denominator_and_negative_assets_rejected(self):
        with self.assertRaises(ValueError):common_ratio_bounds(10.,0.,[1.],[1.])
        with self.assertRaises(ValueError):common_ratio_bounds(10.,10.,[-1.],[1.])

    def test_observed_price_can_be_execution_stress_and_categories_overlap(self):
        q=pd.DataFrame(dict(reference_proxy_return=[.01,.01,0.],execution_eligible=[True,True,False],
          observed_trade=[True,True,False],is_st=[0,np.nan,0],open=[10.,10.,10.],close=[10.1,10.1,10.]),index=['a','b','c'])
        union,parts,overlap=terminal_status(q,pd.Index(['a','b','c','absent']))
        np.testing.assert_array_equal(union,[False,True,True,True])
        self.assertFalse(parts['no_valid_reference'][1]);self.assertFalse(parts['no_observed_trade'][1])
        self.assertTrue(parts['execution_ineligible'][1]);self.assertTrue(overlap[2]);self.assertTrue(overlap[3])


if __name__=='__main__':unittest.main()
