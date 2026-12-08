import numpy as np
import pandas as pd
import pytest

from index_build.history_repair import rebuild_reference_chain


def fixture():
    return pd.DataFrame(dict(security_id=['sh.1']*6,session_id=range(6),observed_trade=[True,True,False,True,True,True],
        trade_status=[1,1,0,1,1,1],close=[10,10.5,10.5,10.4,9.8,9.9],pre_close=[np.nan,10,10.5,10.5,9.4,9.8],
        pct_chg=[np.nan,5,0,100*(10.4/10.5-1),100*(9.8/9.4-1),100*(9.9/9.8-1)],
        action_evidence=['unconfirmed_break','ordinary',None,'ordinary','unconfirmed_break','ordinary']))


def test_initial_observation_is_a_seed_halts_do_not_fake_fills_unknown_action_breaks():
    f=rebuild_reference_chain(fixture())
    assert f.qfq_status.tolist()==['segment_start','linked','no_trade','linked','unconfirmed_action_break','linked']
    assert f.action_evidence.iloc[0]=='initial_observation' and np.isnan(f.qfq_return_1d.iloc[0])
    assert f.qfq_return_1d.iloc[3]==pytest.approx(10.4/10.5-1)
    assert f.qfq_log_scale.iloc[4]==0 and np.isnan(f.qfq_return_1d.iloc[4])


def test_only_proved_terms_connect_a_nonidentity_reference_and_missing_sessions_break():
    f=fixture();f.loc[4,'action_evidence']='actual_rights_primary_document'
    result=rebuild_reference_chain(f)
    assert result.qfq_history_multiplier.iloc[4]==pytest.approx(9.4/10.4)
    assert result.qfq_return_1d.iloc[4]==pytest.approx(9.8/9.4-1)
    f=f.drop(index=2)
    assert rebuild_reference_chain(f).qfq_status.iloc[2]=='segment_start'
