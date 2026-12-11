"""Bind public common-risk controls, whole-head audit receipts and locked paired inference."""
import json
from pathlib import Path
import subprocess
import sys

from index_build.sources import digest
from index_paths import ENHANCEMENT
from summarize_coherent import run as check_comparisons

FINANCIAL = '5133800aec0849191b0c9082d4043bfd5c71630f766e5c5700339b63724b25a3'
STATISTICAL = '03b24a03098adae7e9edd537837e4accf11533f3dae6ed48eb20953542c73f4b'


def main():
    scripts = Path(__file__).parent
    analysis = ENHANCEMENT / 'analysis'
    study = analysis / 'csi1000-coherent-portfolios-20261211-v1'
    audit = analysis / 'csi1000-coherent-independent-audit-20261211-v1'
    comparison = analysis / 'csi1000-coherent-comparisons-20261211-v1'
    assert digest(ENHANCEMENT / 'config/coherent-evaluation-20261211-v1.json') == FINANCIAL
    assert digest(ENHANCEMENT / 'config/coherent-statistics-20261211-v1.json') == STATISTICAL
    assert digest(scripts / 'coherent_impact_optimizer.py') == '0b107867df3cbe9873e7fc376ab34c7d88155e82f5754541609f9472588f70a1'
    for script, args in [('check_coherent_portfolios.py', [str(study)]),
                         ('audit_coherent_portfolios.py', ['--check'])]:
        subprocess.run([sys.executable, str(scripts / script), *args], check=True)
    check_comparisons(comparison, check=True)
    accounts = json.loads((audit / 'accounts.json').read_text())
    summary = json.loads((study / 'summary.json').read_text())
    assert accounts['passed'] and not accounts['holdout_accessed']
    assert accounts['study_manifest_sha256'] == digest(study / 'manifest.json')
    assert accounts['financial_plan_sha256'] == FINANCIAL and accounts['statistical_plan_sha256'] == STATISTICAL
    assert accounts['private_parts_sha256'] == summary['private_parts_sha256']
    assert len(accounts['private_parts_sha256']) == 60 and accounts['decision_groups'] == 1542
    assert accounts['control_exact_daily_cells'] == 145440 and len(accounts['control_exact_stock_rows']) == 6
    assert accounts['source_scale_receipt_sha256'] == digest(analysis / 'csi1000-fast-risk-independent-audit-20261211-v1/scales.json')
    assert accounts['source_parent_manifest_sha256'] == digest(analysis / 'csi1000-consensus-portfolios-20261211-v1/manifest.json')
    by_arm = accounts['by_strategy']
    assert len(by_arm) == 6
    for arm, evidence in by_arm.items():
        assert evidence['decisions'] == 257 and evidence['accepted'] + evidence['retains'] == 257
        assert evidence['max_objective_error_nav'] < 1e-8
    assert accounts['parent_postfill_outer_breach_20241008_preserved']
    assert len(accounts['matched_single_source_prefix']) == 4
    stage = json.loads((ENHANCEMENT / 'config/research-stage.json').read_text())
    current = stage.get('latest_coherent_research')
    if current:
        for key, folder in [('manifest_sha256', study), ('audit_manifest_sha256', audit),
                            ('comparisons_manifest_sha256', comparison)]:
            assert current[key] == digest(folder / 'manifest.json'), key
        assert current['active_candidates_in_family'] == 41
        assert current['primary_ir_contrasts'] == 36 and current['cumulative_candidate_window_tests'] == 82
        assert not current['strategy_promoted'] and not current['final_test_access_authorized']
    assert stage['test_data_remain_sealed'] and not stage['test_access_authorized']
    print('Common-risk attribution and coherent research verified: controls and prefixes, whole-head stock audit, both36-test families and cumulative82; final test sealed')


if __name__ == '__main__':
    main()
