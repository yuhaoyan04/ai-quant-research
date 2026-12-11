"""Public binding of frozen consensus economics, stock-audit receipts and locked inference."""
import json
from pathlib import Path
import subprocess
import sys

from index_build.sources import digest
from index_paths import ENHANCEMENT
from summarize_consensus import run as check_comparisons

FINANCIAL = 'de6ca3feb58d159b7155a5949321cd50b15f9102cfb23dd02a21702644b1607f'
STATISTICAL = 'd38eb67b8fef23ce6518d3e91ad4ec7c413a5ad8359f9c9f947944e6370101ab'


def main():
    scripts = Path(__file__).parent
    analysis = ENHANCEMENT / 'analysis'
    study = analysis / 'csi1000-consensus-portfolios-20261211-v1'
    audit = analysis / 'csi1000-consensus-independent-audit-20261211-v1'
    comparison = analysis / 'csi1000-consensus-comparisons-20261211-v1'
    mechanism = analysis / 'csi1000-fast-risk-mechanism-20261211-v1'
    note = analysis / 'csi1000-consensus-audit-support-note-20261211-v1'
    assert digest(ENHANCEMENT / 'config/consensus-evaluation-20261211-v1.json') == FINANCIAL
    assert digest(ENHANCEMENT / 'config/consensus-statistics-20261211-v1.json') == STATISTICAL
    for script, args in [('audit_fast_risk_mechanism.py', ['--check']),
                         ('check_consensus_portfolios.py', [str(study)]),
                         ('audit_consensus_portfolios.py', ['--check'])]:
        subprocess.run([sys.executable, str(scripts / script), *args], check=True)
    check_comparisons(comparison, check=True)
    accounts = json.loads((audit / 'accounts.json').read_text())
    summary = json.loads((study / 'summary.json').read_text())
    assert accounts['passed'] and not accounts['holdout_accessed']
    assert accounts['study_manifest_sha256'] == digest(study / 'manifest.json')
    assert accounts['financial_plan_sha256'] == FINANCIAL and accounts['statistical_plan_sha256'] == STATISTICAL
    assert accounts['private_parts_sha256'] == summary['private_parts_sha256']
    assert len(accounts['private_parts_sha256']) == 50
    assert accounts['decision_groups'] == 1028 and accounts['optimized_security_rows'] == 1137117
    assert accounts['control_exact_daily_cells'] == 145440 and len(accounts['control_exact_stock_rows']) == 6
    assert accounts['source_scale_receipt_sha256'] == digest(analysis / 'csi1000-fast-risk-independent-audit-20261211-v1/scales.json')
    for source, folder in [('source_parent_manifest_sha256', 'csi1000-fast-risk-portfolios-20261211-v1'),
                           ('source_alpha_manifest_sha256', 'csi1000-alpha-shapes-20261211-v1'),
                           ('source_scales_manifest_sha256', 'csi1000-fast-shape-risk-scales-20261211-v1')]:
        assert accounts[source] == digest(analysis / folder / 'manifest.json')
    by_arm = accounts['by_strategy']
    assert len(by_arm) == 4
    for arm, evidence in by_arm.items():
        assert evidence['decisions'] == evidence['accepted'] == 257 and evidence['retains'] == 0
        assert evidence['max_objective_error_nav'] < 1e-8
        # Actual partial-fill risk breach remains an audited result, never silently repaired.
        assert evidence['postfill_outer_breaches'] == int(arm == 'hgb_box_fast20')
    correction = json.loads((note / 'manifest.json').read_text())
    assert correction['passed_after_fix']
    assert correction['first_failure_log_sha256'] == digest(note / 'first_audit_failure.log')
    assert correction['corrected_audit_source_sha256'] == digest(scripts / 'audit_consensus_portfolios.py')
    assert correction['final_independent_manifest_sha256'] == digest(audit / 'manifest.json')
    assert correction['unchanged_portfolio_manifest_sha256'] == digest(study / 'manifest.json')
    assert digest(study / 'metadata_addendum.json') == accounts['indexed_metadata_addendum_sha256']
    stage = json.loads((ENHANCEMENT / 'config/research-stage.json').read_text())
    current = stage.get('latest_consensus_research')
    if current:
        for key, folder in [('manifest_sha256', study), ('audit_manifest_sha256', audit),
                            ('comparisons_manifest_sha256', comparison), ('mechanism_manifest_sha256', mechanism),
                            ('audit_support_note_manifest_sha256', note)]:
            assert current[key] == digest(folder / 'manifest.json'), key
        assert current['active_candidates_in_family'] == 35
        assert current['primary_ir_contrasts'] == 28 and current['cumulative_candidate_window_tests'] == 70
        assert not current['strategy_promoted'] and not current['final_test_access_authorized']
    assert stage['test_data_remain_sealed'] and not stage['test_access_authorized']
    print('Consensus research verified: exact controls, signed box objective and stock audit, preserved fill breach, both28-test families and cumulative70; final test sealed')


if __name__ == '__main__':
    main()
