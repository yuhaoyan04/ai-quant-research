import pandas as pd
import pytest
from index_build.history_bar_repair import apply_certified_bars,reconcile_ordinary_references,BAR_COLUMNS


def test_false_halt_restoration_preserves_original_and_does_not_create_intraday_capacity():
    f=pd.DataFrame(dict(security_id=['old']*3,instrument_id=['old']*3,trade_date=pd.to_datetime(['2007-04-19','2007-04-20','2007-04-23']),
        session_id=[0,1,2],open=[7.7,7.72,8.3],high=[8.3,7.72,8.7],low=[7.5,7.72,8.2],close=[7.72,7.72,8.65],
        pre_close=[7.7,7.72,8.23],pct_chg=[100*(7.72/7.7-1),0.,100*(8.65/8.23-1)],volume=[100.,0.,100.],amount=[770.,0.,860.],
        observed_trade=[True,False,True],trade_status=[1,0,1],turnover_ratio=[.01,0.,.01],action_evidence=['ordinary',None,'unconfirmed_break']))
    patch=dict(security_id='old',instrument_id='alias',trade_date='2007-04-20',kind='independent_ordinary_reference')
    for k in BAR_COLUMNS:patch['old_'+k]=f.loc[1,k];patch['new_'+k]=f.loc[1,k]
    patch.update(new_open=7.73,new_high=8.29,new_low=7.73,new_close=8.23,new_volume=10848559.,new_amount=87860400.,new_observed_trade=True,new_trade_status=1,new_pct_chg=100*(8.23/7.72-1))
    links=pd.DataFrame([dict(prior_instrument_id='old',new_instrument_id='alias',effective_date='2010-03-05',primary_code_change_verified=True)])
    out,ledger=apply_certified_bars(f,pd.DataFrame([patch]),links)
    assert out.loc[1,'reported_close']==7.72 and out.loc[1,'close']==8.23
    assert out.loc[1,'observed_trade'] and pd.isna(out.loc[1,'turnover_ratio'])
    fixed,connections=reconcile_ordinary_references(out)
    assert fixed.loc[2,'action_evidence']=='dated_quote_identity_reference'
    assert len(connections)==1 and ledger.provider_instrument_id.item()=='alias'
    patch['old_close']=0.
    with pytest.raises(ValueError,match='Original close'):apply_certified_bars(f,pd.DataFrame([patch]),links)
