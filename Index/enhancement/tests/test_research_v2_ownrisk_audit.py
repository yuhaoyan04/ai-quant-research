import unittest
import numpy as np
import pandas as pd
from audit_research_v2_ownrisk import independent_scale,independent_label,equal


class IndependentRiskMath(unittest.TestCase):
    def setUp(self):
        self.calendar=pd.Index(pd.bdate_range('2019-01-01','2021-01-11').strftime('%Y-%m-%d'))
        self.day='2021-01-11';self.rd='2021-01-08'

    def test_mature_pool_and_boundary_exclusion(self):
        windows=[dict(source_arm='N1',source_decision_date=d,proxy_available=True,label_available_date=self.rd,
          label_end='2021-01-07',realized_variance_proxy=.04,forecast_variance=.01,unknown_leg_days=0,unknown_abs_weight_day_sum=0.)
          for d in self.calendar[-120:-55:5]]
        r=independent_scale(windows,[],self.calendar,self.day,self.rd,1.)
        self.assertEqual(r['slow_n'],13);self.assertAlmostEqual(r['effective_k'],2.)
        for field,value in [('label_end',self.rd),('label_available_date',self.day),('source_arm','OTHER')]:
            q=[dict(x,**{field:value}) for x in windows]
            self.assertEqual(independent_scale(q,[],self.calendar,self.day,self.rd,1.)['slow_n'],0)

    def test_EWMA_direct_formula_and_strict_clock(self):
        at=self.calendar.get_loc(self.rd);days=self.calendar[at-60:at]
        labels=[dict(source_arm='N1',proxy_available=True,label_day=d,label_known_date=self.calendar[self.calendar.get_loc(d)+1],
          z_proxy=(-1)**i*.01,raw_forecast_variance=.0001,unknown_legs=0) for i,d in enumerate(days)]
        r=independent_scale([],labels,self.calendar,self.day,self.rd,.8)
        w=2.**(-np.arange(59,-1,-1)/20);w/=w.sum();z=np.array([a['z_proxy'] for a in labels])
        self.assertAlmostEqual(r['fast_ratio'],(np.sum(w*(z-np.sum(w*z))**2)/(1-np.sum(w*w)))/.0001)
        changed=[dict(x) for x in labels];changed[-1]['label_known_date']=self.day
        q=independent_scale([],changed,self.calendar,self.day,self.rd,.8)
        self.assertEqual(q['fast_n'],59);self.assertEqual(q['fast_own20'],1.)

    def test_label_absence_is_explicit_proxy_invalid_row_is_not(self):
        ids=pd.Index(['a','b']);a=np.array([.2,-.2])
        quote=pd.DataFrame(dict(reference_proxy_return=[.01],available_date=['2020-01-07']),index=['a'])
        r=independent_label('2020-01-06','2020-01-07',ids,a,quote,.001,'2020-01-03','2020-01-02')
        self.assertAlmostEqual(r['z_proxy'],.002);self.assertEqual(r['unknown_legs'],1);self.assertFalse(r['strict_available'])
        quote.loc['b']=[np.nan,'2020-01-07']
        r=independent_label('2020-01-06','2020-01-07',ids,a,quote,.001,'2020-01-03','2020-01-02')
        self.assertFalse(r['proxy_available']);self.assertTrue(np.isnan(r['z_proxy']))

    def test_comparator_has_explicit_array_boundary(self):
        self.assertEqual(equal(pd.Series([.1,np.nan]),np.array([.1,np.nan]),'synthetic'),0.)


if __name__=='__main__':unittest.main()
