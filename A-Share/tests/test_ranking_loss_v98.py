import numpy as np
import pytest
from catboost import CatBoostRanker,Pool
from quant_research.ranking_loss_v98 import build_pairs,audit_pairs


@pytest.mark.parametrize('method',['uniform','top_profit'])
def test_pairs_equal_date_weights_and_prefix_invariance(method):
    dates=np.array(['2020-01-02']*8+['2020-01-03']*40,dtype='datetime64[ns]');y=np.random.default_rng(3).normal(0,.04,len(dates));y[1]=y[2]
    p,w,g,s=build_pairs(dates,y,method=method,max_pairs=80);a=audit_pairs(dates,y,p,w,method=method,max_pairs=80)
    assert a['weighted_days']==2 and (y[p[:,0]]>y[p[:,1]]).all()
    pp,ww,_,_=build_pairs(dates[:8],y[:8],method=method,max_pairs=80)
    old=g[p[:,0]]==g[0];np.testing.assert_array_equal(p[old],pp);np.testing.assert_allclose(w[old],ww)
    assert s.weight.sub(80).abs().max()<1e-9


def test_tied_group_has_no_fake_pairs():
    d=np.array(['2020-01-02']*10,dtype='datetime64[ns]');p,w,g,s=build_pairs(d,np.zeros(10))
    assert p.shape==(0,2) and len(w)==0 and s.pairs.iloc[0]==0


def test_cross_query_pair_rejected():
    dates=np.array(['2020-01-02','2020-01-03'],dtype='datetime64[ns]')
    with pytest.raises(ValueError):audit_pairs(dates,[1,0],np.array([[0,1]]),[1000.])


def test_catboost_actually_uses_pair_weights_not_object_weights():
    x=np.array([[0],[1],[0],[1]],dtype='float32');group=[1,1,2,2];pairs=[[1,0],[2,3]];label=[0,1,1,0]
    results=[]
    for weight in [[9.,1.],[1.,9.]]:
        pool=Pool(x,label=label,group_id=group,pairs=pairs,pairs_weight=weight,thread_count=1)
        model=CatBoostRanker(iterations=30,depth=1,learning_rate=.1,l2_leaf_reg=3,loss_function='PairLogit',
            bootstrap_type='No',thread_count=1,random_seed=42,verbose=False,allow_writing_files=False)
        model.fit(pool);pred=model.predict(np.array([[0],[1]],dtype='float32'),thread_count=1);results.append(pred[1]-pred[0])
    assert results[0]>0 and results[1]<0
