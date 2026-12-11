import ast
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

import audit_research_v2_portfolios as audit


class IndependentV2FinancialAuditTests(unittest.TestCase):
    def test_no_production_optimizer_or_execution_calls(self):
        tree=ast.parse(Path(audit.__file__).read_text())
        forbidden={'target','step','execute_funded','solve_guarded','solve_consensus','run_account'}
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
                self.assertNotIn(name,forbidden)
        self.assertEqual(audit.ARMS[:2],['passive_weekly','hgb_mean_fast20'])
        self.assertEqual(len(set(audit.ARMS)),12)

    def test_k_once_horizon_only_soft_risk(self):
        ctx={'root':np.array([[.1,.2]]),'d':np.array([.01,.02]),'h':np.eye(2),'beta_style':np.ones(2)}
        a=np.array([.02,-.03]);k=4.
        risk=audit.risk_exposures(ctx,np.array([0,1]),a,.01,k)
        self.assertEqual(risk['used'],2*risk['base'])
        self.assertAlmostEqual(risk['share'],.03)
        args=(a,a,np.zeros(2),risk['factor'],risk['specific'],k)
        rest=(np.zeros(2),np.ones(2)*1e8,np.ones(2)*.02,1e9,'2020-01-02')
        one=audit.direct_objective(*args,1,*rest);five=audit.direct_objective(*args,5,*rest)
        self.assertAlmostEqual(five['risk'],one['risk']*5)
        self.assertEqual(risk['used'],2*risk['base'])  # hard annual TE has no H5
        explicit=float(a@(ctx['root'].T@ctx['root']+np.diag(ctx['d']))@a)
        self.assertAlmostEqual(risk['variance'],explicit)

    def test_historical_stamp_offset_and_cost_once(self):
        a=np.array([.01,-.015]);cur=np.array([.02,-.03]);trade=a-cur
        args=(a,cur,np.array([.001,-.002]),1e-7,2e-7,3.,5,trade,np.ones(2)*1e8,np.ones(2)*.02,1e9)
        before=audit.direct_objective(*args,'2023-08-25')
        after=audit.direct_objective(*args,'2023-08-28')
        self.assertAlmostEqual(before['offset'],-.001*cur.sum()/2)
        self.assertAlmostEqual(after['offset'],-.0005*cur.sum()/2)
        self.assertAlmostEqual(before['economic']+before['offset'],before['solver'])
        fee=(audit.fee_components(np.maximum(trade,0)*1e9,np.ones(2)*1e8,np.ones(2)*.02,False,'2023-08-25').sum()+
             audit.fee_components(np.maximum(-trade,0)*1e9,np.ones(2)*1e8,np.ones(2)*.02,True,'2023-08-25').sum())/1e9
        self.assertAlmostEqual(before['fee'],fee)
        self.assertNotAlmostEqual(before['economic'],before['risk']-before['alpha']+5*fee)

    def test_dated_chinext_limit_and_unknown_carry(self):
        ids=pd.Index(['growth','absent','unknown_st'])
        q=pd.DataFrame(dict(security_id=['growth','unknown_st'],reference_proxy_return=[.1,0.],
            open=[11.,10.],close=[11.,10.],pre_close=[10.,10.],execution_eligible=[True,True],
            is_st=[0,np.nan],instrument_id=['sz.300001','sh.600001'],modeled_volume_capacity=[1e6,1e6])).set_index('security_id')
        old=audit.independent_market(q,ids,'2020-08-21');new=audit.independent_market(q,ids,'2020-08-24')
        self.assertFalse(old['buy'][0]);self.assertTrue(new['buy'][0])
        self.assertFalse(new['buy'][2]);self.assertTrue(new['st_unknown'][2])
        self.assertTrue(new['absent'][1]);self.assertTrue(new['missing'][1])
        self.assertEqual(new['over'][1]*new['intra'][1],1.)

    def test_funded_direction_capacity_and_cash(self):
        op=np.array([100.,0.]);adv=np.ones(2)*1e6;vol=np.zeros(2);cap=np.ones(2)*1e6
        allowed={'buy':np.array([True,True]),'sell':np.array([False,True])}
        fees,cash,partition=audit.fill_audit(op,0.,np.array([0.,100.]),np.zeros(2),np.zeros(2),adv,vol,cap,allowed,'2020-01-02')
        self.assertEqual(cash,0.);self.assertEqual(fees.sum(),0.);self.assertEqual(partition['direction_blocked_cny'],100.)
        with self.assertRaises(AssertionError):
            audit.fill_audit(op,0.,np.array([0.,100.]),np.array([0.,100.]),np.zeros(2),adv,vol,cap,allowed,'2020-01-02')

    def test_bridge_is_arithmetic_not_counterfactual_costless_strategy(self):
        passive=pd.DataFrame(dict(trade_date=['2020-01-02'],prior_stock_cny=[100.],prior_cash_cny=[0.],
            overnight_pnl_cny=[1.],intraday_pnl_cny=[1.],fees_cny=[.1],net_return=[.019]))
        new=passive.copy();new['intraday_pnl_cny']=2.;new['fees_cny']=.3;new['net_return']=.027
        new['gross_active']=.01;new['incremental_cost']=.002;new['net_active']=.008
        self.assertLess(audit.ledger_bridge(new,passive),1e-15)
        new['gross_active']=.012
        with self.assertRaises(AssertionError):audit.ledger_bridge(new,passive)

    def test_checkout_relocation_never_falls_back_to_original_root(self):
        p=audit.relocated('/unavailable/original/Index/enhancement/scripts/example.py')
        self.assertEqual(p,audit.INDEX/'enhancement/scripts/example.py')
        with self.assertRaises(ValueError):audit.relocated('/unavailable/other-project/example.py')


if __name__=='__main__':unittest.main()
