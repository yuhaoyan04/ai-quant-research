import unittest
import numpy as np
import pandas as pd
from audit_research_v2_statistics import annual_ir,step_down,measure,rolling_te,paired_statistics,scalar_check,gate_record,FLAGS,PASSIVE,OLD


def ledger(returns):
    r=np.asarray(returns,float);n=len(r)
    return pd.DataFrame(dict(trade_date=pd.bdate_range('2020-01-02',periods=n).strftime('%Y-%m-%d'),net_return=r,
      nav=1e9*np.cumprod(1+r),fees_cny=np.arange(n,dtype=float),cost_fraction=np.full(n,1e-5),turnover_one_way=np.full(n,.01)))


class StatisticsAudit(unittest.TestCase):
    def test_IR_zero_and_manual_moments(self):
        self.assertEqual(float(annual_ir(np.zeros(10))),0.)
        x=np.array([.01,-.01,.02,-.005])
        self.assertAlmostEqual(float(annual_ir(x)),np.sqrt(252)*x.mean()/x.std(ddof=1))

    def test_Holm_ties_mapping_and_missing_family_fields(self):
        np.testing.assert_array_equal(step_down([.01,.04,.03]),[.03,.06,.06])
        np.testing.assert_array_equal(step_down([.02,.02,.9]),[.06,.06,.9])
        self.assertEqual(scalar_check(np.nan,np.nan,'paired:holm16_net'),0.)
        with self.assertRaises(AssertionError):scalar_check(.01,.02,'paired:holm20_net')

    def test_top5_stable_ties_fees_and_stress(self):
        p=ledger(np.zeros(8));s=ledger([.01]*6+[-.01,-.02]);m=measure(s,p)
        self.assertEqual(m['top5_days'],s.trade_date.iloc[:5].tolist())
        self.assertEqual(m['strategy_fees_cny'],28.)
        self.assertAlmostEqual(m['annual_strategy_cost_fraction'],252e-5)
        expected=np.expm1(252*(np.log(1.01)+np.log(.99)+np.log(.98))/8)
        self.assertAlmostEqual(m['top5_log_relative_neutralized_geometric_net_active'],expected)
        self.assertAlmostEqual(m['geometric_net_active'],np.expm1(252*np.log1p(s.net_return).mean()))

    def test_complete252_no_year_reset(self):
        x=np.linspace(-.01,.02,300);out=rolling_te(x,252)
        self.assertTrue(np.isnan(out[:251]).all());self.assertEqual(np.isfinite(out).sum(),49)
        self.assertAlmostEqual(out[251],np.std(x[:252],ddof=1)*np.sqrt(252))
        self.assertAlmostEqual(out[-1],np.std(x[-252:],ddof=1)*np.sqrt(252))

    def test_paired_identity_and_seed_reproducibility(self):
        rng=np.random.default_rng(852);p=rng.normal(0,.01,80);c=p+rng.normal(.0001,.001,80)
        r=pd.DataFrame({PASSIVE:p,'c':c,'ref':c.copy()})
        a=paired_statistics(r,20,['c'],['ref'],{1:['c']},draws=80)
        self.assertEqual(a,paired_statistics(r,20,['c'],['ref'],{1:['c']},draws=80))
        for field in ['delta_active_ir','delta_ir_ci_low','delta_ir_ci_high','geometric_net_increment','net_increment_ci_low','net_increment_ci_high']:
            self.assertEqual(a[0][field],0.)
        self.assertEqual(a[0]['net_centered_one_sided_p'],1.)

    def test_IR_difference_is_not_incremental_series_IR(self):
        rng=np.random.default_rng(12);p=rng.normal(0,.01,90);a=rng.normal(.0002,.001,90);b=rng.normal(.0001,.002,90)
        returns=pd.DataFrame({PASSIVE:p,'c':p+a,'ref':p+b})
        result=paired_statistics(returns,20,['c'],['ref'],{1:['c']},draws=30)[0]
        expected=float(annual_ir(a)-annual_ir(b))
        self.assertAlmostEqual(result['delta_active_ir'],expected)
        self.assertGreater(abs(expected-float(annual_ir(a-b))),.1)

    def test_gate_keeps_base_flag_and_annual_negativity(self):
        metrics={('c','full'):dict(active_ir=2.1,geometric_net_active=.01,realized_annual_te=.007)}
        for y in range(2020,2025):metrics['c',str(y)]=dict(geometric_net_active=.01 if y!=2023 else -.001)
        risk={('c',252):np.array([np.nan,.0075])}
        dec=pd.DataFrame(dict(strategy=['c']*257,**{f:[False]*257 for f in FLAGS}))
        dec.loc[0,'base_risk_breach']=True
        pairs=[dict(candidate='c',reference=OLD,net_increment_ci_low=.001,holm28_net=.01,geometric_net_increment=.002)]
        g=gate_record('c',metrics,risk,dec,pairs,28,'complete')
        self.assertFalse(g['all_years_positive']);self.assertFalse(g['no_outer_flags']);self.assertFalse(g['numeric_target_met'])


if __name__=='__main__':unittest.main()
