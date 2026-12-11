import pandas as pd
import pytest
from development_v2_execution import Decision
import study_research_v2_ownrisk_portfolios as study


def example():
    day='2020-06-08'
    ctx=Decision(None,{},None,None,None,None,.8)
    alpha=pd.Series([0.,.004]);fallback=pd.Series([True,False])
    source={day:('2020-06-05',ctx,{'N1':alpha,study.parent.HORIZON:pd.Series([-.002,.001])},{'N1':fallback})}
    row=dict(trade_date=day,risk_date='2020-06-05',source_arm='N1',variant=study.OWN,
        common_k=.8,slow_own=1.1,fast_own20=1.3,effective_k=1.3,slow_last_label_end='2020-06-03',
        fast_last_label_day='2020-06-04',slow_last_known='2020-06-04',fast_last_known='2020-06-05')
    return pd.DataFrame([row]),source,ctx,alpha,fallback


def test_exact_original_alpha_only_covariance_scalar_changed():
    frame,contexts,old,alpha,fallback=example()
    study.install_scales(frame,contexts)
    _,ctx,scores,flags=next(iter(contexts.values()))
    assert ctx.k==1.3 and old.k==.8 and scores[study.OWN] is alpha and flags[study.OWN] is fallback
    assert ctx.risk is old.risk and study.PRIVATE!=study.parent.PRIVATE


@pytest.mark.parametrize('field,bad',[('common_k',1.),('effective_k',.8*1.3),('fast_last_label_day','2020-06-05'),
                                     ('slow_last_known','2020-06-08')])
def test_scale_checks(field,bad):
    frame,contexts,*_=example();frame.loc[0,field]=bad
    with pytest.raises(ValueError):study.install_scales(frame,contexts)
