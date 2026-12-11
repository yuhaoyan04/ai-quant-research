import unittest
import audit_research_v2_prior_portfolios as original
import audit_research_v2_prior_portfolios_v2 as corrected
import audit_research_v2_portfolios_v3 as first_batch


class PriorDerivedReportingRepairTests(unittest.TestCase):
    def test_same_core_columns_and_unchanged_math(self):
        self.assertEqual(set(original.CONTROL_PLAN_COLS)-set(first_batch.CORE_CONTROL_COLS),{'benchmark_open_weight'})
        self.assertEqual(len(first_batch.CORE_CONTROL_COLS),25)
        self.assertEqual(original.digest(original.Path(original.__file__)),corrected.PRIOR_SOURCE_PIN)

    def test_new_output_without_economic_replay_change(self):
        self.assertNotEqual(corrected.OUT,corrected.ORIGINAL)
        self.assertEqual(original.NEW,['N9','N10','N11'])
        self.assertEqual(len(original.ARMS),5)
        self.assertEqual(original.WEIGHT_TOL,2e-6)


if __name__=='__main__':unittest.main()
