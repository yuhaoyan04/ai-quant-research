import unittest
import numpy as np
import pandas as pd
from build_research_v2_prior import prior_value,fit_positive_slope,fit_nonnegative,clock_mask,validate_oof


class PriorTests(unittest.TestCase):
    def test_fixed_formula_and_nonnegative_slope(self):
        f=pd.DataFrame(dict(x04=[.6,-.6],x01=[.3,-.3],x07=[-.3,.3]))
        p=prior_value(f);np.testing.assert_allclose(p,[.4,-.4])
        self.assertAlmostEqual(fit_positive_slope(p,.02*p,np.ones(2))['coefficients'][0],.02)
        self.assertEqual(fit_positive_slope(p,-p,np.ones(2))['coefficients'][0],0.)

    def test_scaled_nnls_inverse_and_kkt(self):
        rng=np.random.default_rng(852);x=rng.normal(size=(80,3));x*=np.array([1e-6,1.,1e6]);coef=np.array([2e4,.03,1e-8]);y=x@coef
        result=fit_nonnegative(x,y,np.ones(80))
        np.testing.assert_allclose(x@result['coefficients'],y,atol=1e-12)
        self.assertLessEqual(result['normalized_kkt_violation'],result['kkt_tolerance'])

    def test_zero_norm_columns_and_no_negative_sign_flip(self):
        x=np.column_stack([np.arange(5.),np.zeros(5)])
        fit=fit_nonnegative(x,-np.arange(5.),np.ones(5))
        np.testing.assert_array_equal(fit['coefficients'],[0.,0.]);self.assertEqual(fit['zero_norm_columns'],1)

    def test_same_raw_target_extra_column_training_loss_not_worse(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,3));y=x@np.array([.02,.01,.03])
        two=fit_nonnegative(x[:,:2],y,np.ones(100));three=fit_nonnegative(x,y,np.ones(100))
        self.assertLessEqual(np.square(x@three['coefficients']-y).sum(),np.square(x[:,:2]@two['coefficients']-y).sum()+1e-12)

    def test_mature_clock_and_forward_not_in_sample(self):
        f=pd.DataFrame(dict(trade_date=['2019-12-23'],feature_date=['2019-12-20'],label_known=['2020-01-01'],is_train_anchor=True,x_eligible=True,price_context_eligible=True,target=.02,x01=.1,x04=.2,x07=.3))
        self.assertFalse(clock_mask(f,2020).iloc[0])
        o=pd.DataFrame(dict(trade_date=['2018-01-08'],security_id=['s'],model_fit_date=['2018-01-01'],training_label_known_max=['2017-12-29']))
        validate_oof(o)
        with self.assertRaises(ValueError):validate_oof(o.assign(training_label_known_max='2018-01-01'))


if __name__=='__main__':unittest.main()
