"""Read-only verification of old-signal smoothing, mature scales and portfolio evidence."""
import json
from pathlib import Path

import pandas as pd
from index_build.sources import digest
from index_paths import ENHANCEMENT
from build_mature_oldsignal_risk_scale import check as check_scale
from check_oldsignal_refinement import check as check_study
from summarize_oldsignal_refinement import run as check_comparisons


def verified_files(folder,key):
    meta=json.loads((folder/'manifest.json').read_text())
    for name,expected in meta[key].items():
        if digest(folder/name)!=expected:raise ValueError('Changed public evidence: '+str(folder/name))
    return meta


def main():
    analysis=ENHANCEMENT/'analysis'
    signal=analysis/'old-alpha-refinement-20261210-v1'
    scalar=analysis/'mature-oldsignal-risk-scale-20261210-v1'
    study=analysis/'csi1000-oldsignal-refinement-20261210-v2'
    comparisons=analysis/'csi1000-oldsignal-refinement-comparisons-20261210-v1'
    audit=analysis/'csi1000-oldsignal-refinement-audit-20261210-v1'
    sm=verified_files(signal,'files_sha256')
    if sm['reserved_partitions_opened']!=0 or sm['builder_sha256']!=digest(Path(__file__).with_name('build_old_alpha_refinement.py')):
        raise ValueError('Signal builder or held-out boundary changed')
    if digest(analysis/'csi1000-causal-alpha-20261210-v1/manifest.json')!=sm['source_manifest_sha256']:
        raise ValueError('Original score release binding differs')
    counts=pd.read_csv(signal/'decisionstats.csv')
    if len(counts)!=257 or counts.trade_date.max()>'2024-12-31':raise ValueError('Signal decision boundary differs')
    check_scale(scalar)
    km=json.loads((scalar/'manifest.json').read_text())
    if km['source_sha256']!=digest(Path(__file__).with_name('build_mature_oldsignal_risk_scale.py')):
        raise ValueError('Risk scalar builder changed')
    check_study(study)
    check_comparisons(comparisons,check=True)
    am=verified_files(audit,'files_sha256')
    for name,expected in am['code_sha256'].items():
        if digest(Path(__file__).with_name(name))!=expected:raise ValueError('Independent audit code changed: '+name)
    receipt=json.loads((audit/'audit.json').read_text())
    if not receipt['passed'] or receipt['holdout_accessed'] or receipt['decision_groups']!=1285 or receipt['score_checks']!=257000:
        raise ValueError('Independent stock-level audit incomplete')
    for name,expected in receipt['source_sha256'].items():
        if name.startswith('data/'):
            continue  # Recorded private hashes, not a claim to rebuild private matrices publicly.
        if digest(ENHANCEMENT/name)!=expected:raise ValueError('Audit input binding changed: '+name)
    summary=json.loads((study/'summary.json').read_text())
    if receipt['source_sha256']['data/csi1000-oldsignal-refinement-20261210-v2/plans.parquet']!=summary['private_plan_sha256']:
        raise ValueError('Audited holdings differ from the executed study')
    active=json.loads((ENHANCEMENT/'config/research-stage.json').read_text()).get('latest_oldsignal_refinement')
    if active:
        if (active['manifest_sha256']!=digest(study/'manifest.json')
                or active['comparisons_manifest_sha256']!=digest(comparisons/'manifest.json')
                or active['audit_manifest_sha256']!=digest(audit/'manifest.json')
                or active['strategy_promoted'] or active['final_test_access_authorized']):
            raise ValueError('Old-signal release binding or test boundary differs')
    print('Old-signal refinements verified; public checks opened no private stock payloads or final-test data')


if __name__=='__main__':
    main()
