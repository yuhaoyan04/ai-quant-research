from index_build.history_seal import full_history_decision


def test_arithmetic_pass_cannot_hide_unresolved_references_or_dates():
    a=dict(arithmetic_passed=True,remaining_unknown_connections=365)
    i=dict(internal_missing_sessions=88,source_instruments_absent_native=0,missing_status_rows=0)
    result=full_history_decision(a,i,{})
    assert not result['pre2025_history_complete'] and not result['complete_global_history_sealed']
    assert {'all_required_connections_proved','all_internal_sessions_explained'}<=set(result['blocked_by'])


def test_reserved_checksums_are_not_market_quality_and_never_unlock_final_testing():
    a=dict(arithmetic_passed=True,remaining_unknown_connections=0)
    i=dict(internal_missing_sessions=0,source_instruments_absent_native=0,missing_status_rows=0)
    m=dict(files=[dict(status='METADATA_AND_BYTES_VERIFIED')],market_data_quality_certified=False)
    r=full_history_decision(a,i,m)
    assert r['pre2025_history_complete'] and r['reserved_metadata_passed']
    assert not r['complete_global_history_sealed'] and not r['final_strategy_test_access_authorized']


def test_non_boolean_arithmetic_and_boolean_gap_counts_are_rejected():
    a=dict(arithmetic_passed='True',remaining_unknown_connections=False)
    i=dict(internal_missing_sessions=False,source_instruments_absent_native=0,missing_status_rows=0)
    assert not full_history_decision(a,i,dict(market_data_quality_certified=True))['pre2025_history_complete']
