from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
from build_old_alpha_refinement import refine, standard_dates


def fixture():
    rows=[('2020-01-02','2019-12-31','a',-1.),('2020-01-06','2020-01-03','a',1.),
          ('2020-01-08','2020-01-07','a',-.5),('2020-01-08','2020-01-07','b',.5),
          ('2020-01-13','2020-01-10','a',0.),('2020-01-13','2020-01-10','b',.4),
          ('2020-01-20','2020-01-17','a',.5)]
    anchors=sorted({(day,stamp) for day,stamp,_,_ in rows})
    rows.extend((day,stamp,'control',-.75) for day,stamp in anchors)
    return pd.DataFrame(rows,columns=['trade_date','signal_date','security_id','legacy_blend'])


def test_partial_week_and_optional_event_never_replace_weekly_state():
    days=['2019-12-30','2019-12-31','2020-01-02','2020-01-03','2020-01-06',
          '2020-01-07','2020-01-08','2020-01-10','2020-01-13','2020-01-20']
    standard=standard_dates(days,'2020-01-02','2020-01-20')
    assert standard=={'2020-01-06','2020-01-13','2020-01-20'}
    table,_=refine(fixture(),standard)
    g=table.set_index(['trade_date','security_id'])
    assert g.loc[('2020-01-06','a'),'alpha_smooth']==.0025
    assert g.loc[('2020-01-08','a'),'smoothed']==.25
    assert g.loc[('2020-01-13','a'),'smoothed']==.5
    assert g.loc[('2020-01-13','b'),'fallback_current']
    assert g.loc[('2020-01-13','b'),'alpha_smooth']==pytest.approx(.001)


def test_future_score_and_membership_perturbations_do_not_change_prefix():
    base=fixture();standard={'2020-01-06','2020-01-13','2020-01-20'}
    changed=base.copy()
    late=changed.trade_date>'2020-01-08'
    changed.loc[late,'legacy_blend'] *= -2
    changed.loc[late,'security_id']='alt_'+changed.loc[late,'security_id']
    for a,b in zip(refine(base,standard),refine(changed,standard)):
        pd.testing.assert_frame_equal(a[a.trade_date<='2020-01-08'],b[b.trade_date<='2020-01-08'])
