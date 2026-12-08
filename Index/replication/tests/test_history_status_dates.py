import pytest
from index_build.history_status_dates import adjudicate_exchange_effective_dates


def example():
    event=dict(instrument_id='sh.600301',effective_date='2013-05-02',article_code='CNI1',is_st=1,notice_date='2013-05-02')
    proof=dict(instrument_id='sh.600301',original_declared_effective_date='2013-05-02',effective_date='2013-05-03',
        is_st=1,source_original_notice_date='2013-05-02',source_article_codes='CNI1',source_id='sse-factbook-2014',source_pdf_sha256='a'*64,
        source_table='delisting_risk_warning_implementation',effective_date_from_explicit_implementation_column=True,
        may_use_as_contemporaneous_signal_proof=False,historical_order_receipt_proved=False)
    return event,proof


def test_official_implementation_date_changes_no_flag_and_retains_original_interpretation():
    event,proof=example();before=dict(event)
    revised,ledger=adjudicate_exchange_effective_dates([event],[proof])
    assert event==before and revised[0]['effective_date']=='2013-05-03' and revised[0]['is_st']==event['is_st']
    assert revised[0]['original_unadjudicated_effective_date']=='2013-05-02'
    assert ledger[0]['old_interpretation_retained'] and not ledger[0]['native_flag_consulted']


@pytest.mark.parametrize('mutation',[
    {'source_table':'generic_name_change'}, {'may_use_as_contemporaneous_signal_proof':True},
    {'historical_order_receipt_proved':None}, {'source_article_codes':'OTHER'},
    {'is_st':0}, {'effective_date':'2025-01-01'},
])
def test_incomplete_wrong_scope_or_future_date_proof_cannot_adjudicate(mutation):
    event,proof=example();proof.update(mutation)
    with pytest.raises(ValueError):adjudicate_exchange_effective_dates([event],[proof])


def test_competing_official_dates_are_not_chosen_by_native_flag():
    event,proof=example();alternative=dict(proof,effective_date='2013-05-06')
    with pytest.raises(ValueError):adjudicate_exchange_effective_dates([event],[proof,alternative])
