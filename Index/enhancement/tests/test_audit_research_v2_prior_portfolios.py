import ast
from pathlib import Path
import unittest
import pandas as pd
import audit_research_v2_prior_portfolios as prior
import audit_research_v2_portfolios as original


class PriorAuditIsolationTests(unittest.TestCase):
    def test_reuses_frozen_independent_financial_math(self):
        for name in ['check_plan','independent_market','fill_audit','risk_exposures','ledger_bridge','load_quotes']:
            self.assertIs(getattr(prior,name),getattr(original,name))
        self.assertEqual(prior.digest(Path(original.__file__)),prior.BASE_PIN)
        self.assertEqual(prior.NEW,['N9','N10','N11'])
        self.assertEqual(len(prior.ARMS)*1212,6060)
        self.assertEqual(len(prior.ARMS)*257,1285)

    def test_no_producer_account_or_optimizer_calls(self):
        tree=ast.parse(Path(prior.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
                self.assertNotIn(name,{'target','step','execute_funded','solve_guarded','solve_consensus','run_account'})
        self.assertNotEqual(prior.OUT,original.OUT)
        self.assertNotEqual(prior.DATA,original.DATA)

    def test_corrected_clock_applies_to_every_prior_head(self):
        score=pd.DataFrame(dict(trade_date=['2020-01-02'],feature_date=['2019-12-31'],model_fit_date=['2020-01-01']))
        for arm in prior.NEW:
            known=pd.Series(['2019-12-30'])
            prior.validate_score_clock(score,known)
            with self.assertRaises(AssertionError):prior.validate_score_clock(score,pd.Series(['2020-01-01']))


if __name__=='__main__':unittest.main()
