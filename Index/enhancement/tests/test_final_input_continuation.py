import unittest
import numpy as np
import pandas as pd
from build_final_model_inputs import matured_training_view
from build_final_quote_models import training_mask,date_weights,HGB
from build_alpha_shapes import cardinal_book,cubic_book
from build_final_risk_inputs import assert_exact,extend_columns


class FinalContinuationTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame(dict(trade_date=['2024-12-30'],security_id=['s'],feature_date=['2024-12-27'],is_train_anchor=[True],x_eligible=[True],label_known=[None],label_exit=[None],target=[np.nan],x01=[.123]))

    def test_newly_matured_overlay_does_not_mutate_or_change_features(self):
        original=self.fixture();saved=original.copy(deep=True)
        overlay=original.assign(label_known='2025-01-08',label_exit='2025-01-07',target=.02,x01=999.,x_eligible=False)
        view=matured_training_view(original,overlay)
        pd.testing.assert_frame_equal(original,saved,check_exact=True)
        self.assertEqual(view.x01.iloc[0],.123);self.assertTrue(view.x_eligible.iloc[0])
        self.assertFalse(training_mask(view,'2025-01-01').iloc[0]);self.assertTrue(training_mask(view,'2026-01-01').iloc[0])

    def test_label_known_equal_fit_is_excluded(self):
        q=self.fixture().assign(label_known='2025-01-01',target=.01)
        self.assertFalse(training_mask(q,'2025-01-01').iloc[0])

    def test_equal_date_weights_and_parameters(self):
        d=pd.Series(['a','a','b']);w=date_weights(d)
        self.assertEqual(w[:2].sum(),w[2]);self.assertEqual(w.mean(),1)
        self.assertEqual(HGB['random_state'],42);self.assertFalse(HGB['early_stopping'])

    def test_heads_mean_has_no_extra_normalization(self):
        old=np.array([-.2,-.1,.1,.2]);pred=np.array([0.,1.,3.,20.]);ok=np.ones(4,bool)
        a=cardinal_book(pred,ok,old)[0];b=cubic_book(old,old)[0]
        mu=.5*(.0025*a+.0025*b)
        np.testing.assert_allclose(mu,.00125*(a+b),rtol=0,atol=1e-18)
        self.assertLess(np.std(mu),.0025*np.std(old))

    def test_context_exact_comparison_rejects_single_ulp(self):
        a=dict(ids=pd.Index(['s']),d=np.array([.1]),root=np.array([[.2]]),nested={'date':'2024-12-30'})
        b=dict(ids=pd.Index(['s']),d=np.array([np.nextafter(.1,1.)]),root=np.array([[.2]]),nested={'date':'2024-12-30'})
        assert_exact(a,a)
        with self.assertRaises(AssertionError):assert_exact(a,b)

    def test_future_security_extension_preserves_old_state(self):
        ids=pd.Index(['b','d']);expanded=pd.Index(['a','b','c','d'])
        x=np.array([[.1,.2],[.3,.4]])
        z=extend_columns(x,ids,expanded,np.nan)
        np.testing.assert_array_equal(z[[1,3]],x)
        self.assertTrue(np.isnan(z[[0,2]]).all())


if __name__=='__main__':unittest.main()
