from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import study_research_v2_prior_portfolios as study


def fixture():
    days=pd.bdate_range('2021-01-04', periods=257)
    ids=pd.Index([f'id{i:04d}' for i in range(1000)],name='security_id')
    basket=pd.Series(.001,index=ids);ctx=SimpleNamespace(basket=basket)
    current={};rows=[]
    for day in days:
        stamp=(day-pd.offsets.BDay(1)).strftime('%Y-%m-%d')
        d=day.strftime('%Y-%m-%d')
        f=pd.DataFrame(dict(trade_date=d,feature_date=stamp,model_fit_date=d[:4]+'-01-01',security_id=ids))
        f['training_label_known_max']='2020-12-24'
        for arm in study.NEW:
            f['training_label_known_max_'+arm]='2020-12-24'
            f['alpha_'+arm]=np.arange(1000)*.000001;f['fallback_'+arm]=False
        current[d]=(stamp,ctx,{study.parent.HORIZON:basket,'old':basket},{})
        rows.append(f)
    return pd.concat(rows,ignore_index=True),current


def test_isolated_actions_and_exact_current_basket():
    frame,contexts=fixture()
    study.install_scores(frame,contexts)
    _,_,scores,flags=next(iter(contexts.values()))
    assert set(scores)=={study.parent.HORIZON,*study.NEW} and set(flags)==set(study.NEW)
    assert study.OUT!=study.parent.OUT and study.PRIVATE!=study.parent.PRIVATE
    assert study.protocol()['arms']==[study.parent.PASSIVE,study.parent.MEAN,*study.NEW]


def test_source_gate_rejects_future_or_unlabeled_fallback():
    frame,contexts=fixture()
    frame.loc[100,'feature_date']=frame.trade_date.iat[100]
    with pytest.raises(ValueError,match='cutoff'):
        study.install_scores(frame,contexts)
    frame.loc[100,'feature_date']=frame.feature_date.iat[0]
    frame.loc[100,'fallback_N10']=True
    with pytest.raises(ValueError,match='neutral'):
        study.install_scores(frame,contexts)
