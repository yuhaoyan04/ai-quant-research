import ast
from pathlib import Path
import unittest
import pandas as pd
import audit_research_v2_ownrisk_portfolios as own
import audit_research_v2_portfolios as base


def scalar(**changes):
    values=dict(common_k=2.,slow_own=3.,fast_own20=4.,effective_k=4.,slow_n=13,
        fast_n=60,fast_available=True,risk_date='2021-01-08',trade_date='2021-01-11',
        slow_last_label_end='2021-01-07',fast_last_label_day='2021-01-07',
        slow_last_known='2021-01-08',fast_last_known='2021-01-08')
    values.update(changes)
    return pd.Series(values)


class OwnRiskFinancialAdapterTests(unittest.TestCase):
    def test_absolute_max_not_repeated_scaling(self):
        own.scale_math(scalar())
        with self.assertRaises(AssertionError):own.scale_math(scalar(effective_k=24.))
        with self.assertRaises(AssertionError):own.scale_math(scalar(effective_k=3.))

    def test_maturity_and_unavailable_fallback(self):
        own.scale_math(scalar(slow_n=12,slow_own=1.,fast_n=59,fast_available=False,fast_own20=1.,effective_k=2.))
        with self.assertRaises(AssertionError):own.scale_math(scalar(slow_last_known='2021-01-11'))
        with self.assertRaises(AssertionError):own.scale_math(scalar(fast_last_label_day='2021-01-08'))
        with self.assertRaises(AssertionError):own.scale_math(scalar(slow_n=12))

    def test_original_financial_math_and_control_columns(self):
        self.assertIs(own.check_plan,base.check_plan)
        self.assertIs(own.fill_audit,base.fill_audit)
        self.assertEqual(own.NEW,['N1_ownrisk20'])
        self.assertEqual(len(own.ARMS),3)
        self.assertEqual(len(own.CONTROL_PLAN_COLS),25)
        self.assertNotIn('benchmark_open_weight',own.CONTROL_PLAN_COLS)
        tree=ast.parse(Path(own.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
                self.assertNotIn(name,{'target','step','execute_funded','solve_guarded','solve_consensus','run_account'})


if __name__=='__main__':unittest.main()
