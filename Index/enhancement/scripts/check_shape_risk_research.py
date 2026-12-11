"""Public-only binding of mature risk calibration, execution and paired diagnostics."""
import json
from pathlib import Path
import subprocess
import sys

from index_build.sources import digest
from index_paths import ENHANCEMENT
from check_shape_risk_scales import check as check_scales
from summarize_shape_risk import run as check_comparisons, NAME, STUDY


def main():
    scripts = Path(__file__).parent
    analysis = ENHANCEMENT / 'analysis'
    scale = analysis / 'csi1000-shape-risk-scales-20261211-v1'
    inventory = analysis / 'csi1000-shape-risk-scale-gap-inventory-20261211-v1'
    study = analysis / STUDY
    audit = analysis / 'csi1000-shape-risk-independent-audit-20261211-v1'
    comparison = analysis / NAME
    plan = ENHANCEMENT / 'config/shape-risk-evaluation-20261211-v1.json'
    assert digest(plan) == 'd8dd9d23bc40c0127237a7bb12b2c433d0303d5af2b01c6a5639b9ce52c9a7df'
    assert json.loads(plan.read_text())['source_code_sha256'] == digest(scripts / 'summarize_shape_risk.py')
    inv = json.loads((inventory / 'manifest.json').read_text())
    assert inv['code_sha256'] == digest(scripts / 'inspect_shape_reference_gaps.py')
    assert not inv['holdout_accessed']
    for name, sha in inv['files_sha256'].items():
        assert digest(inventory / name) == sha, name
    check_scales(scale)
    subprocess.run([sys.executable, str(scripts / 'check_shape_risk_portfolios.py'), str(study)], check=True)
    subprocess.run([sys.executable, str(scripts / 'audit_shape_risk_scaling.py'), 'check'], check=True)
    check_comparisons(comparison, check=True)
    sm = json.loads((scale / 'manifest.json').read_text())
    sr = json.loads((scale / 'receipt.json').read_text())
    sc = json.loads((audit / 'scales.json').read_text())
    account = json.loads((audit / 'accounts.json').read_text())
    summary = json.loads((study / 'summary.json').read_text())
    assert sm['source_pins']['gap_inventory_manifest_sha256'] == digest(inventory / 'manifest.json')
    assert sr['risk_scale_sha256'] == sm['risk_scale_sha256'] == sc['risk_scale_sha256']
    assert sc['source_manifest_sha256'] == digest(scale / 'manifest.json')
    assert sc['scales_checked'] == sc['reference_windows'] == 1028 and sc['forward_diagnostic_cells'] == 56
    assert sc['passed'] and not sc['holdout_accessed']
    assert account['source_manifest_sha256'] == digest(study / 'manifest.json')
    assert account['source_scale_check_sha256'] == digest(audit / 'scales.json')
    assert account['private_parts_sha256'] == summary['private_parts_sha256']
    assert len(account['private_parts_sha256']) == 50 and account['exact_control_daily_cells'] == 145440
    assert len(account['by_arm']) == 4 and sum(v['decisions'] for v in account['by_arm'].values()) == 1028
    assert account['passed'] and not account['holdout_accessed']
    stage = json.loads((ENHANCEMENT / 'config/research-stage.json').read_text())
    current = stage.get('latest_shape_risk_research')
    if current:
        for key, folder in [('manifest_sha256', study), ('scales_manifest_sha256', scale),
                            ('comparisons_manifest_sha256', comparison), ('audit_manifest_sha256', audit)]:
            assert current[key] == digest(folder / 'manifest.json'), key
        assert not current['strategy_promoted'] and not current['final_test_access_authorized']
    assert stage['test_data_remain_sealed'] and not stage['test_access_authorized']
    print('Mature risk research verified: proxy scale clocks, executed accounts, forward/rolling risk, and 27-candidate inference; no private payloads or final test opened')


if __name__ == '__main__':
    main()
