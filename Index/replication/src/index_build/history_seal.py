"""Separate full-history acceptance from arithmetic checks and reserved-file receipts."""


def full_history_decision(arithmetic,inventory,reserved):
    arithmetic_ok=arithmetic.get('arithmetic_passed') is True
    unknown=arithmetic.get('remaining_unknown_connections')
    gaps=inventory.get('internal_missing_sessions')
    def zero_count(value):return type(value) is int and value==0
    checks={
        'historical_arithmetic':arithmetic_ok,
        'all_required_connections_proved':zero_count(unknown),
        'all_internal_sessions_explained':zero_count(gaps),
        'all_local_source_securities_present':zero_count(inventory.get('source_instruments_absent_native')),
        'historical_risk_warning_status':zero_count(inventory.get('missing_status_rows')),
        'reserved_market_quality':reserved.get('market_data_quality_certified') is True,
    }
    if 'independent_status_census_open_cases' in inventory:
        checks['independent_stock_status_census']=zero_count(inventory['independent_status_census_open_cases'])
    if 'unresolved_prior_bar_source_conflicts' in inventory:
        checks['historical_bar_sources_reconciled'] = zero_count(inventory['unresolved_prior_bar_source_conflicts'])
    return dict(scope='complete_local_historical_stock_inputs',checks=checks,
        complete_global_history_sealed=all(checks.values()),
        pre2025_history_complete=all(v for k,v in checks.items() if k!='reserved_market_quality'),
        reserved_metadata_passed=bool(reserved.get('files')) and all(r.get('status')=='METADATA_AND_BYTES_VERIFIED' for r in reserved.get('files',[])),
        blocked_by=[key for key,value in checks.items() if not value],
        final_strategy_test_access_authorized=False,test_data_remain_sealed=True,
        formal_trading_admission=False)
