import unittest
import numpy as np
import pandas as pd
from build_research_v2_ownrisk import estimate_own,raw_variance,final_windows,ARM
from final_reserved_clock import ReferenceBook,Feedback,observe


class OwnRisk(unittest.TestCase):
    def setUp(self):
        self.calendar=pd.Index(pd.bdate_range('2019-01-01','2021-01-11').strftime('%Y-%m-%d'))
        self.day='2021-01-11';self.rd='2021-01-08'

    def daily(self,n):
        rp=self.calendar.get_loc(self.rd);days=self.calendar[rp-n:rp]
        return [dict(source_arm=ARM,label_day=d,label_known_date=str(self.calendar[self.calendar.get_loc(d)+1]),
          proxy_available=True,strict_available=True,z_proxy=.01*(-1)**i,raw_forecast_variance=.00001,unknown_legs=0)
          for i,d in enumerate(days)]

    def test_empty_typed_warmup_and_common_floor(self):
        r=estimate_own([],[],self.calendar,self.day,self.rd,2.5)
        self.assertEqual((r['slow_own'],r['fast_own20'],r['effective_k']),(1.,1.,2.5))
        self.assertEqual((r['slow_n'],r['fast_n']),(0,0))

    def test_slow_maturity_and_strict_dual_clock(self):
        days=self.calendar[self.calendar.get_loc(self.day)-120:self.calendar.get_loc(self.day)-55:5]
        windows=[dict(source_arm=ARM,source_decision_date=d,label_end='2021-01-07',label_available_date=self.rd,
          proxy_available=True,strict_available=True,forecast_variance=.0001,realized_variance_proxy=.0004,
          unknown_leg_days=0,unknown_abs_weight_day_sum=0.) for d in days]
        r=estimate_own(windows,[],self.calendar,self.day,self.rd,1.5)
        self.assertEqual(r['slow_n'],13);self.assertAlmostEqual(r['slow_own'],2.)
        for field,value in [('label_end',self.rd),('label_available_date',self.day)]:
            bad=[dict(x,**{field:value}) for x in windows]
            self.assertEqual(estimate_own(bad,[],self.calendar,self.day,self.rd,1.)['slow_n'],0)
        self.assertEqual(estimate_own(windows[:12],[],self.calendar,self.day,self.rd,1.)['slow_own'],1.)

    def test_fast_weight_correction_minimum_and_future_invariance(self):
        labels=self.daily(60);r=estimate_own([],labels,self.calendar,self.day,self.rd,1.)
        w=np.exp2(-np.arange(59,-1,-1)/20);w/=w.sum();z=np.array([v['z_proxy'] for v in labels])
        expected=(w@((z-w@z)**2)/(1-w@w))/.00001
        self.assertAlmostEqual(r['fast_own20'],expected)
        self.assertEqual(r['effective_k'],max(1.,expected))
        self.assertEqual(estimate_own([],labels[:59],self.calendar,self.day,self.rd,1.)['fast_own20'],1.)
        future=dict(labels[-1],label_day=self.rd,z_proxy=1e6)
        late=dict(labels[-1],label_known_date=self.day,z_proxy=1e6)
        other=dict(labels[-1],source_arm='OTHER',z_proxy=1e6)
        result=estimate_own([],labels+[future,late,other],self.calendar,self.day,self.rd,1.)
        self.assertEqual(result['effective_k'],r['effective_k'])

    def test_unknown_absent_proxy_differs_from_invalid_existing_row(self):
        book=ReferenceBook('2020-01-03',ARM,pd.Index(['a','b']),np.array([.5,-.5]),.0001,'2020-01-02')
        quote=pd.DataFrame(dict(reference_proxy_return=[.01],available_date=['2020-01-07']),index=['a'])
        r=observe(book,quote,'2020-01-06','2020-01-07','2024-12-31')
        self.assertAlmostEqual(r['z_proxy'],.005);self.assertTrue(r['proxy_available'])
        self.assertFalse(r['strict_available']);self.assertEqual(r['unknown_legs'],1)
        quote.loc['b']=[np.nan,'2020-01-07'];bad=observe(book,quote,'2020-01-06','2020-01-07','2024-12-31')
        self.assertFalse(bad['proxy_available']);self.assertTrue(np.isnan(bad['z_proxy']))

    def test_next20_and_latest_strict_prior_source(self):
        calendar=pd.Index(pd.bdate_range('2020-01-02',periods=25).strftime('%Y-%m-%d'))
        fb=Feedback(calendar,[],[],[],str(calendar[-1]));all_books={}
        for i,day in enumerate(calendar):
            q=pd.DataFrame(dict(reference_proxy_return=[.001*(-1)**i],available_date=[str(calendar[min(i+1,len(calendar)-1)])]),index=['a'])
            fb.close(day,q)
            if i in [0,5]:
                b=ReferenceBook(day,ARM,pd.Index(['a']),np.array([.1]),.00001,day)
                fb.add(b);all_books[day]=b
        self.assertEqual(fb.daily[4]['source_decision_date'],calendar[0])
        self.assertEqual(fb.daily[5]['source_decision_date'],calendar[5])
        first=all_books[calendar[0]]
        self.assertEqual(first.observations[0]['label_day'],calendar[1])
        self.assertEqual(first.observations[-1]['label_day'],calendar[20])
        windows=final_windows(all_books,fb.windows)
        self.assertEqual(windows.available_sessions.tolist(),[20,19])
        self.assertEqual(windows.right_censored.tolist(),[False,True])

    def test_raw_covariance_full_support_and_missing_id_failure(self):
        ctx=dict(ids=pd.Index(['a','b']),root=np.array([[.01,.02]]),d=np.array([.0001,.0002]))
        a=np.array([.1,-.1]);expected=float((.01*.1-.02*.1)**2+.0001*.01+.0002*.01)
        self.assertAlmostEqual(raw_variance(ctx,pd.Index(['a','b']),a),expected)
        with self.assertRaises(ValueError):raw_variance(ctx,pd.Index(['c']),np.array([.1]))


if __name__=='__main__':unittest.main()
