import unittest
import numpy as np
import audit_research_v2_portfolios as base
import audit_research_v2_portfolios_v3 as repair


class NormalizationReportingRepairTests(unittest.TestCase):
    def test_zero_padding_changes_only_sum_order_last_bits(self):
        weights=np.r_[1.,np.full(16,1e-16)]
        padded=np.zeros(34);padded[::2]=weights
        self.assertNotEqual(weights.sum(),padded.sum())
        left=weights/weights.sum();right=weights/padded.sum()
        self.assertFalse(np.array_equal(left,right))
        np.testing.assert_allclose(left,right,rtol=0,atol=1e-14)
        base.close(right,left,'original independent normalization equation',1e-14,0)
        np.testing.assert_array_equal(padded[::2],weights)  # economic target unchanged

    def test_only_derived_bo_removed_from_extra_bitwise_check(self):
        self.assertEqual(set(base.CONTROL_PLAN_COLS)-set(repair.CORE_CONTROL_COLS),{'benchmark_open_weight'})
        self.assertEqual(len(repair.CORE_CONTROL_COLS),25)
        for col in ['target_weight','current_weight','postfill_weight','buy_cny','sell_cny','prior_nav_cny','postfill_cash_cny']:
            self.assertIn(col,repair.CORE_CONTROL_COLS)
        self.assertEqual(base.WEIGHT_TOL,2e-6)
        self.assertEqual(base.CNY_TOL,1e-4)


if __name__=='__main__':unittest.main()
