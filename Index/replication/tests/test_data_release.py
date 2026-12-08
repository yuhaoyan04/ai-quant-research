import json

import pytest

from index_build.data_release import require_native_release,final_test_decision
from index_build.sources import digest


def test_native_fit_rejects_absent_seal_and_a_replaced_portfolio_manifest(tmp_path):
    features=tmp_path/'features';inputs=tmp_path/'inputs';features.mkdir();inputs.mkdir()
    for folder in [features,inputs]:
        (folder/'manifest.json').write_text(json.dumps(dict(holdout_accessed=False,source_release_sha256='source')))
    with pytest.raises(ValueError,match='completed data seal'):require_native_release(features,inputs)
    receipt=dict(research_inputs_sealed=True,holdout_accessed=False,strategy_outcomes_read=False,
                 source_release_sha256='source',component_manifests={
                     'features':digest(features/'manifest.json'),'portfolio':digest(inputs/'manifest.json')})
    (tmp_path/'release.json').write_text(json.dumps(receipt))
    assert require_native_release(features,inputs)==receipt
    (inputs/'manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='differs'):require_native_release(features,inputs)


def test_old_development_performance_cannot_unlock_a_new_data_version():
    components=dict.fromkeys(['features','risk','benchmark','portfolio'],'current')
    data=dict(research_inputs_sealed=True,holdout_accessed=False,component_manifests=components)
    old=dict(development_gate_passed=True,passing_candidates=['x'],data_component_manifests=dict.fromkeys(components,'old'))
    result=final_test_decision(data,old)
    assert result['data_release_passed'] and not result['current_version_development_passed']
    assert result['test_data_remain_sealed'] and not result['may_prepare_final_test_protocol']


def test_complete_development_prerequisites_do_not_imply_test_access_authorization():
    components=dict.fromkeys(['features','risk','benchmark','portfolio'],'current')
    data=dict(research_inputs_sealed=True,holdout_accessed=False,component_manifests=components)
    development=dict(development_gate_passed=True,passing_candidates=['x'],data_component_manifests=components)
    orders=dict(candidate='x',data_component_manifests=components,carried_valuations_verified=True,
                order_clock_verified=True,unverified_held_marks=0,holdout_accessed=False,last_development_date='2024-12-31')
    result=final_test_decision(data,development,orders)
    assert result['may_prepare_final_test_protocol'] and not result['test_access_authorized']
    orders['last_development_date']='2025-01-02'
    assert not final_test_decision(data,development,orders)['frozen_development_orders_passed']
    data['research_inputs_sealed']='True'
    assert not final_test_decision(data,development,orders)['data_release_passed']
