"""Bind model fitting and reserved-test prerequisites to an audited native data version."""

import json

from .sources import digest


def require_native_release(dataset,inputs):
    path=dataset.parent/'release.json'
    if not path.is_file():raise ValueError('Native inputs require a completed data seal before fitting')
    receipt=json.loads(path.read_text())
    if (receipt.get('research_inputs_sealed') is not True or receipt.get('holdout_accessed') is not False
            or receipt.get('strategy_outcomes_read') is not False):
        raise ValueError('Native training inputs lack a sealed, outcome-free data audit')
    expected=receipt['component_manifests']
    for name,folder in [('features',dataset),('portfolio',inputs)]:
        if expected[name]!=digest(folder/'manifest.json'):raise ValueError(f'{name} differs from the accepted release')
        manifest=json.loads((folder/'manifest.json').read_text())
        if (manifest.get('holdout_accessed') is not False
                or manifest['source_release_sha256']!=receipt['source_release_sha256']):
            raise ValueError('Mixed or unsealed source data')
    return receipt


def final_test_decision(data,development,frozen_orders=None):
    """Development order coverage precedes testing; no test outcome is a prerequisite."""
    orders=frozen_orders or {};components=data.get('component_manifests')
    data_ok=(data.get('research_inputs_sealed') is True and data.get('holdout_accessed') is False
             and isinstance(components,dict) and set(components)=={'features','risk','benchmark','portfolio'})
    development_ok=(data_ok and development.get('development_gate_passed') is True
                    and bool(development.get('passing_candidates'))
                    and development.get('data_component_manifests')==components)
    orders_ok=(data_ok and orders.get('data_component_manifests')==components
               and orders.get('carried_valuations_verified') is True
               and orders.get('order_clock_verified') is True
               and orders.get('unverified_held_marks')==0 and orders.get('holdout_accessed') is False
               and bool(orders.get('last_development_date')) and orders['last_development_date']<='2024-12-31')
    passing_covered=(development_ok and (orders.get('candidate') in development['passing_candidates']
        or any(name in orders.get('frozen_variants',[]) for name in development['passing_candidates'])))
    development_reason=('current data version strategy acceptance failed'
        if data_ok and development.get('data_component_manifests')==components
        else 'development acceptance missing or based on a different data version')
    return dict(data_release_passed=data_ok,current_version_development_passed=development_ok,
        frozen_development_orders_passed=orders_ok,
        may_prepare_final_test_protocol=bool(data_ok and development_ok and orders_ok and passing_covered),
        test_data_remain_sealed=True,test_access_authorized=False,
        blocking_reasons=[reason for ok,reason in [
            (data_ok,'static data release not sealed'),
            (development_ok,development_reason),
            (orders_ok,'frozen development order and carried-position valuation audit missing'),
            (not development_ok or passing_covered,'passing candidate not included in the frozen data-coverage audit')] if not ok])
