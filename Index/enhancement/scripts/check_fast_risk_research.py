"""Public-only binding of fast risk coefficients, accounts and paired inference."""
import json
from pathlib import Path
import subprocess
import sys

from index_build.sources import digest
from index_paths import ENHANCEMENT
from check_fast_shape_risk_v2 import check as check_scales
from summarize_fast_risk import run as check_primary
from check_fast_risk_block60 import run as check_sensitivity


def main():
    scripts = Path(__file__).parent
    analysis = ENHANCEMENT / 'analysis'
    scales = analysis / 'csi1000-fast-shape-risk-scales-20261211-v1'
    study = analysis / 'csi1000-fast-risk-portfolios-20261211-v1'
    audit = analysis / 'csi1000-fast-risk-independent-audit-20261211-v1'
    primary = analysis / 'csi1000-fast-risk-comparisons-20261211-v1'
    sensitivity = analysis / 'csi1000-fast-risk-block60-20261211-v1'
    plan = ENHANCEMENT / 'config/fast-risk-evaluation-20261211-v1.json'
    assert digest(plan) == '6b963b4c468ab87d33d141d6e27c393fd7a5663f59b7d8279629f3e9a0f1054f'
    assert json.loads(plan.read_text())['source_code_sha256'] == digest(scripts / 'summarize_fast_risk.py')
    longer_plan = ENHANCEMENT / 'config/fast-risk-block60-sensitivity-20261211-v1.json'
    assert digest(longer_plan) == 'be4bb8f90b321f52b719bdab6483deaf7439b63a137b6f16a8351c28ec9857a5'
    subprocess.run([sys.executable, str(scripts / 'render_fast_risk_figures.py'), '--check'], check=True)
    check_scales(scales)
    subprocess.run([sys.executable, str(scripts / 'check_fast_risk_portfolios.py'), str(study)], check=True)
    subprocess.run([sys.executable, str(scripts / 'audit_fast_risk.py'), 'check'], check=True)
    check_primary(primary, check=True)
    check_sensitivity(sensitivity, check=True)
    sm = json.loads((scales / 'manifest.json').read_text())
    sr = json.loads((scales / 'receipt.json').read_text())
    sc = json.loads((audit / 'scales.json').read_text())
    account = json.loads((audit / 'accounts.json').read_text())
    summary = json.loads((study / 'summary.json').read_text())
    gate = json.loads((study / 'expected_calibration.json').read_text())
    assert sm['scales_sha256'] == sr['scales_sha256'] == gate['scales_sha256']
    assert gate['manifest_sha256'] == sc['source_manifest_sha256'] == digest(scales / 'manifest.json')
    assert gate['receipt_sha256'] == digest(scales / 'receipt.json')
    assert sm['original_builtin_check_failed'] and sm['numerical_payload_accepted_by_independent_check']
    assert sr['original_builtin_check_failed'] and sr['public_arithmetic_recomputed']
    assert sc['passed'] and not sc['holdout_accessed']
    assert sc['verified_scalar_rows'] == 1028 and sc['forward_summary_cells'] == 56
    assert sc['eligible_proxy_rows'] == 2420 and sc['strict_observed_rows'] == 298
    assert account['study_manifest_sha256'] == digest(study / 'manifest.json')
    assert account['source_scale_receipt_sha256'] == gate['private_audit_receipt_sha256'] == digest(audit / 'scales.json')
    assert gate['private_audit_source_sha256'] == digest(scripts / 'audit_fast_risk.py')
    assert account['private_parts_sha256'] == summary['private_parts_sha256']
    assert len(account['private_parts_sha256']) == 40
    assert account['control_exact_daily_cells'] == 96960 and len(account['control_exact_stock_rows']) == 4
    assert account['optimized_security_rows'] == 1120913 and account['decision_groups'] == 1028
    assert len(account['by_strategy']) == len(account['warm_control_match']) == 4
    for arm in account['by_strategy'].values():
        assert sum(arm['statuses'].values()) == 257 and arm['retains'] == arm['outer_breaches'] == 0
    for arm in account['warm_control_match'].values():
        assert arm['prior_decisions'] == 14 and arm['prior_days'] == 65
    assert account['passed'] and not account['holdout_accessed']
    stage = json.loads((ENHANCEMENT / 'config/research-stage.json').read_text())
    current = stage.get('latest_fast_risk_research')
    if current:
        for key, folder in [('manifest_sha256', study), ('scales_manifest_sha256', scales),
                            ('comparisons_manifest_sha256', primary), ('audit_manifest_sha256', audit),
                            ('sensitivity_manifest_sha256', sensitivity),
                            ('figures_manifest_sha256', analysis / 'csi1000-fast-risk-figures-20261211-v2')]:
            assert current[key] == digest(folder / 'manifest.json'), key
        assert current['active_candidates_in_family'] == 31
        assert not current['strategy_promoted'] and not current['final_test_access_authorized']
    assert stage['test_data_remain_sealed'] and not stage['test_access_authorized']
    print('Fast risk research verified: lossless coefficient check, full-stock audit receipts, 31-candidate primary inference and predeclared block60 sensitivity; final test remains sealed')


if __name__ == '__main__':
    main()
