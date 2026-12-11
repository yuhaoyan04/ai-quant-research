import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import research_v2_signals as s


class ResearchSignalTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(trade_date=['2018-01-08']*6,feature_date=['2018-01-05']*6,security_id=list('abcdef'),
          target=[.01,.03,-.02,.04,-.01,.02],label_known=['2018-01-17']*6,is_train_anchor=True,x_eligible=True,
          lag_volatility_60d=[.01,.02,.03,.04,.015,.02],beta_rank=[-1.,-.6,-.2,.2,.6,1.],
          x07=[-.7,.3,.1,-.4,.6,.8],x14=[.1,.2,-.4,.9,-.6,.5],price_context_eligible=[True]*5+[False],price_context_date='2018-01-05'))

    def test_projection_orthogonal_on_same_matched_training_pool(self):
        q=self.frame();a=s.target_values(q,'raw_matched_price');e=s.target_values(q,'price_residual')
        np.testing.assert_array_equal(np.isfinite(a),np.isfinite(e));np.testing.assert_array_equal(a.iloc[:5],q.target.iloc[:5])
        z=np.column_stack([np.ones(5),q.beta_rank.iloc[:5],q.x07.iloc[:5],q.x14.iloc[:5]])
        np.testing.assert_allclose(z.T@e.iloc[:5],0,atol=1e-15);self.assertGreater(np.linalg.norm(e.iloc[:5]),1e-5)

    def test_risk_whitening_is_inverted(self):
        q=self.frame();e=s.target_values(q,'price_residual');scaled=s.target_values(q,'price_residual_risk')
        np.testing.assert_allclose(s.return_units(scaled,q,'price_residual_risk'),e,equal_nan=True)

    def test_label_known_equal_fit_excluded(self):
        q=self.frame();self.assertFalse(s.training_mask(q,'2018-01-01').any())
        q=q.assign(trade_date='2017-01-09',feature_date='2017-01-06',label_known='2018-01-01')
        self.assertFalse(s.training_mask(q,'2018-01-01').any())

    def quotes(self):
        d=pd.bdate_range('2015-09-01',periods=95).strftime('%Y-%m-%d');r=np.sin(np.arange(95)/7)*.01+np.arange(95)*.00001
        available=list(d[1:])+['2016-01-12']
        a=pd.DataFrame(dict(trade_date=d,available_date=available,security_id='a',reference_proxy_return=r,adjustment_segment=1))
        b=pd.DataFrame(dict(trade_date=d[:80],available_date=available[:80],security_id='old_delisted',reference_proxy_return=-.5*r[:80]+np.cos(np.arange(80)/11)*.02,adjustment_segment=1))
        f=pd.DataFrame(dict(trade_date=[d[-1]],feature_date=[d[-2]],security_id=['a'],x_eligible=[True],target=[np.nan]))
        return f,pd.concat([a,b],ignore_index=True)

    def test_market_proxy_keeps_past_securities_outside_feature_year(self):
        f,q=self.quotes();market,_=s.market_proxy(q)
        day=q.trade_date.iloc[40];self.assertAlmostEqual(market.loc[day],q.loc[q.trade_date.eq(day),'reference_proxy_return'].mean())
        c=s.price_context(f,q);self.assertTrue(c.price_context_eligible.iloc[0]);self.assertGreater(abs(c.beta_raw_60d.iloc[0]-1),.01)
        self.assertEqual(c.beta_rank.iloc[0],0.)

    def test_future_labels_do_not_screen_context_or_prediction_x(self):
        f,q=self.quotes();a=s.price_context(f,q);b=s.price_context(f.assign(target=999.,label_known='2099-01-01'),q)
        pd.testing.assert_frame_equal(a,b,check_exact=True)

    def test_no_registry_no_training(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'registry.json';p.write_text('{}')
            with self.assertRaises(PermissionError):s.fit_annual(self.frame(),'N0',2020,p,'bad')

    def test_native_units_and_zero_fallback(self):
        alpha,fallback=s.basket_alpha([.01,.03,np.nan],[True,True,False])
        np.testing.assert_array_equal(alpha,[.01,.03,0]);np.testing.assert_array_equal(fallback,[False,False,True])

    def test_holdout_rejected(self):
        with self.assertRaises(ValueError):s.development_only(self.frame().assign(trade_date='2025-01-06'))

    def test_nonfinite_eligible_prediction_hard_fails(self):
        with self.assertRaises(FloatingPointError):s.basket_alpha([np.nan],[True])
        class BadModel:
            def predict(self,x):return np.full(len(x),np.nan)
        fitted=s.AnnualSignal(BadModel(),'N1',['x01'],'raw','2018-01-01','2016-01-04','2017-12-25','2017-12-29',10,'synthetic')
        with self.assertRaises(FloatingPointError):s.predict_annual(fitted,self.frame().assign(x01=0.))

    def test_simplex_uses_forward_mature_oof_only(self):
        q=pd.concat([self.frame(),self.frame().assign(trade_date='2019-01-07',feature_date='2019-01-04',price_context_date='2019-01-04',label_known='2019-01-16')],ignore_index=True)
        o=q[['trade_date','security_id']].copy();o['feature_date']=q.feature_date;o['model_fit_date']=o.trade_date.str[:4]+'-01-01'
        o['training_label_known_max']=np.where(o.trade_date.str.startswith('2018'),'2017-12-29','2018-12-28')
        o['p_hgb']=s.target_values(q,'price_residual');o['p_ridge']=-o.p_hgb
        registry=dict(training_authorized=True,scope_first='2016-01-01',scope_last='2024-12-31',hgb_parameters=s.HGB_PARAMETERS,
          ridge_alpha_per_row=.001,candidates=s.CANDIDATES,feature_sets={'base':s.BASE_COLUMNS,'rich':s.BASE_COLUMNS})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'registry.json';p.write_text(json.dumps(registry));sha=s.digest(p)
            weights=s.simplex_from_oof(o,q,'2020-01-01',p,sha)
            self.assertAlmostEqual(weights['hgb_weight'],1.);self.assertLess(weights['label_known_max'],'2020-01-01')
            o['training_label_known_max']=o.model_fit_date
            with self.assertRaises(ValueError):s.simplex_from_oof(o,q,'2020-01-01',p,sha)


if __name__=='__main__':unittest.main()
