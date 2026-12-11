"""Read-only public verification of shape scores, accounts and paired inference."""
import json
from pathlib import Path
import subprocess
import sys

from index_build.sources import digest
from index_paths import ENHANCEMENT
from check_alpha_shapes import check_audit
from summarize_alpha_shapes import run as check_comparisons, NAME, STUDY


def main():
    scripts = Path(__file__).parent
    analysis = ENHANCEMENT / 'analysis'
    shapes = analysis / 'csi1000-alpha-shapes-20261211-v1'
    validation = analysis / 'csi1000-alpha-shape-validation-20261211-v1'
    study = analysis / STUDY
    audit = analysis / 'csi1000-alpha-shape-independent-audit-20261211-v1'
    comparisons = analysis / NAME
    plan = ENHANCEMENT / 'config/alpha-shape-evaluation-20261211-v1.json'
    assert digest(plan) == 'cf11cbb9e0ef6101f90ae05865345e2930abcbc21df62400424f5cc5bd965442'
    assert json.loads(plan.read_text())['source_code_sha256'] == digest(scripts / 'summarize_alpha_shapes.py')
    check_audit(shapes, validation)
    subprocess.run([sys.executable, str(scripts / 'check_alpha_shape_portfolios.py'), str(study)], check=True)
    subprocess.run([sys.executable, str(scripts / 'audit_alpha_shapes.py'), 'check'], check=True)
    check_comparisons(comparisons, check=True)
    q = json.loads((shapes / 'manifest.json').read_text())
    score = json.loads((audit / 'scores.json').read_text())
    account = json.loads((audit / 'accounts.json').read_text())
    summary = json.loads((study / 'summary.json').read_text())
    am = json.loads((audit / 'manifest.json').read_text())
    assert score['source_manifest_sha256'] == digest(shapes / 'manifest.json')
    assert score['scores_sha256'] == q['scores_sha256']
    assert score['score_cells'] == 1028000 and score['max_score_absolute_difference'] == 0
    assert not score['future_labels_read'] and not score['holdout_accessed']
    assert account['study_manifest_sha256'] == digest(study / 'manifest.json')
    assert account['scores_receipt_sha256'] == digest(audit / 'scores.json')
    assert account['private_parts_sha256'] == summary['private_parts_sha256']
    assert account['new_decisions'] == 1028 and len(account['private_parts_sha256']) == 45
    assert account['passed'] and not account['holdout_accessed']
    assert am['upstream_original_builtin_check_failed']
    assert am['upstream_independent_validation_manifest_sha256'] == digest(validation / 'manifest.json')
    stage = json.loads((ENHANCEMENT / 'config/research-stage.json').read_text())
    current = stage.get('latest_alpha_shape_research')
    if current:
        for key, folder in [('manifest_sha256', study), ('scores_manifest_sha256', shapes),
                            ('validation_manifest_sha256', validation), ('comparisons_manifest_sha256', comparisons),
                            ('audit_manifest_sha256', audit)]:
            assert current[key] == digest(folder / 'manifest.json'), key
        assert not current['strategy_promoted'] and not current['final_test_access_authorized']
    assert stage['test_data_remain_sealed'] and not stage['test_access_authorized']
    print('Alpha shapes verified: original check failure retained, independent score/account audit bound, no private inputs or final test opened')


if __name__ == '__main__':
    main()
