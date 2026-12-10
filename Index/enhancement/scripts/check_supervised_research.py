"""Verify public supervised-research evidence without opening private market payloads."""
import json
from pathlib import Path
import subprocess
import sys

from index_build.sources import digest
from index_paths import ENHANCEMENT
from build_final_quote_supervised_features import check as check_features
from build_final_quote_models import check as check_models
from summarize_supervised_enhancement import run as check_comparisons, NAME, STUDY


def main():
    analysis = ENHANCEMENT / 'analysis'
    scripts = Path(__file__).parent
    features = analysis / 'final-quote-supervised-features-20261210-v1'
    models = analysis / 'csi1000-final-quote-models-20261210-v1'
    study = analysis / STUDY
    audit = analysis / 'csi1000-supervised-independent-audit-20261210-v1'
    comparison = analysis / NAME
    plan = ENHANCEMENT / 'config/supervised-evaluation-20261210-v1.json'
    pre = json.loads(plan.read_text())
    assert digest(plan) == 'f54b61d8f014faf90b75b06961133b5ed2cb7541fadd76bda39a0ee369c70c4b'
    assert pre['source_code_sha256'] == digest(scripts / 'summarize_supervised_enhancement.py')
    check_features()
    check_models(models)
    subprocess.run([sys.executable, str(scripts / 'check_supervised_enhancement.py'), str(study)], check=True)
    subprocess.run([sys.executable, str(scripts / 'audit_supervised_quote_study.py'), 'check'], check=True)
    check_comparisons(comparison, check=True)
    model_receipt = json.loads((audit / 'models.json').read_text())
    account_receipt = json.loads((audit / 'accounts.json').read_text())
    summary = json.loads((study / 'summary.json').read_text())
    model_manifest = json.loads((models / 'manifest.json').read_text())
    assert model_receipt['source_model_manifest'] == digest(models / 'manifest.json')
    assert model_receipt['feature_manifest_sha256'] == digest(features / 'manifest.json')
    assert model_receipt['scores_sha256'] == model_manifest['scores_sha256']
    assert model_receipt['all_predictions_recomputed'] and model_receipt['models'] == 10
    assert account_receipt['source_models_receipt_sha256'] == digest(audit / 'models.json')
    assert account_receipt['study_summary_sha256'] == digest(study / 'summary.json')
    assert account_receipt['private_partition_hashes'] == summary['private_parts_sha256']
    assert len(summary['private_parts_sha256']) == 30 and account_receipt['optimized_decisions'] == 1028
    assert account_receipt['passed'] and not account_receipt['holdout_accessed']
    stage = json.loads((ENHANCEMENT / 'config/research-stage.json').read_text())
    current = stage.get('latest_supervised_research')
    if current:
        for key, folder in [('manifest_sha256', study), ('model_manifest_sha256', models),
                            ('comparisons_manifest_sha256', comparison), ('audit_manifest_sha256', audit)]:
            assert current[key] == digest(folder / 'manifest.json'), key
        assert not current['strategy_promoted'] and not current['final_test_access_authorized']
    assert stage['test_data_remain_sealed'] and not stage['test_access_authorized']
    print('Supervised research verified: public aggregates and private-audit bindings; no private payloads or final test opened')


if __name__ == '__main__':
    main()
