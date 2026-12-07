import pytest

from index_build.development_gate import CHECKS, access_decision


def example():
    summary=dict(holdout_accessed=False,test_data_remain_sealed=True,
        acceptance_covers_entire_retained_family=True,current_unique_candidates=1,development_gate_passed=False)
    row=dict(strategy='candidate',**dict.fromkeys(CHECKS,True),active_sharpe=2.2,
             geometric_net_excess=.015,old_holm_p=.07,previous_holm_p=.2,
             historical_checks_passed=False)
    row['incremental_old']=False;row['incremental_previous']=False
    return summary,row


def test_sharpe_above_two_does_not_open_test_when_incremental_checks_fail():
    summary,row=example();result=access_decision(summary,[row])
    assert result['state']=='DEVELOPMENT_ONLY'
    assert not result['test_access_authorized'] and result['test_data_remain_sealed']


def test_passing_development_permits_freeze_but_is_not_itself_access_authorization():
    summary,row=example();row.update(dict.fromkeys(CHECKS,True))
    row.update(old_holm_p=.02,previous_holm_p=.04,historical_checks_passed=True)
    summary['development_gate_passed']=True
    result=access_decision(summary,[row])
    assert result['may_prepare_reserved_protocol']
    assert not result['test_access_authorized']
    assert result['independent_evaluation_required_after_freeze']


def test_partial_family_or_fabricated_pass_fails_closed():
    summary,row=example();summary['current_unique_candidates']=2
    with pytest.raises(ValueError,match='every distinct'):access_decision(summary,[row])
    summary['current_unique_candidates']=1;row['historical_checks_passed']=True
    with pytest.raises(ValueError,match='contradicts'):access_decision(summary,[row])
