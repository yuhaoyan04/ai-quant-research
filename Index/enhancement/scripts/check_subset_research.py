"""Read-only public checks for industry selection, execution and matched comparisons."""
import json
from pathlib import Path

import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from summarize_subset_allocation import check as compare_check


def checked_manifest(root, file_key):
    meta = json.loads((root/'manifest.json').read_text())
    for name, expected in meta[file_key].items():
        if digest(root/name) != expected:
            raise ValueError('Changed public evidence: '+str(root/name))
    return meta


def main():
    analysis = ENHANCEMENT/'analysis'
    study = analysis/'csi1000-weekly-subsets-20261210-v1'
    prior = analysis/'csi1000-newrank-guarded-20261210-v2'
    selection = analysis/'csi1000-industry-subsets-20261210-v1'
    meta = checked_manifest(selection, 'public_files')
    if not meta['no_reserved_access'] or digest(Path(__file__).with_name('build_industry_subsets.py')) != meta['builder_sha256']:
        raise ValueError('Selection builder or test boundary changed')
    for name, expected in meta['source_protocol_sha256'].items():
        file = analysis/name/('adjusted_panel_manifest.json' if name.startswith('causal-adjusted') else 'manifest.json')
        if digest(file) != expected:
            raise ValueError('Selection source manifest changed: '+str(file))
    counts = pd.read_csv(selection/'industry_counts.csv')
    if not counts.selected.eq((counts.valid+4)//5).all():
        raise ValueError('Industry selection quota differs')
    totals = counts.groupby(['trade_date', 'signal'])[['valid', 'selected']].sum().reset_index()
    pd.testing.assert_frame_equal(totals, pd.read_csv(selection/'decision_counts.csv'))
    if totals.trade_date.nunique() != 257 or totals.trade_date.max() > '2024-12-31':
        raise ValueError('Selection calendar changed')
    from check_weekly_subsets import check
    check(study)
    compare_check(study, prior, analysis/'csi1000-subset-comparisons-20261210-v1')
    audit = analysis/'csi1000-subset-independent-audit-20261210-v1'
    a = checked_manifest(audit, 'files_sha256')
    if (a['source_study_receipt_name'] != 'manifest.json'
            or a['source_study_receipt_sha256'] != digest(study/'manifest.json')
            or a['reference_manifest_sha256'] != digest(prior/'manifest.json')):
        raise ValueError('Independent audit source binding differs')
    report = json.loads((audit/'summary.json').read_text())
    risk_meta = json.loads((analysis/'fresh-adjusted-risk-20261210-v5/manifest.json').read_text())
    study_summary = json.loads((study/'summary.json').read_text())
    if a['private_inputs_sha256'] != {'plans': study_summary['private_plan_sha256'],
                                     'signals': meta['scores_sha256'],
                                     'risk_contexts': risk_meta['private_interfaces']['risk_contexts']['sha256']}:
        raise ValueError('Independent private-input hash bindings differ')
    for key in ['ledger_and_pnl_verified', 'causal_diffuse_exact', 'private_plan_mask_checks', 'all_postfill_risk_independently_verified']:
        if not report[key]:
            raise ValueError('Independent audit incomplete: '+key)
    if report['holdout_accessed'] or report['private_plan_groups'] != 257*7:
        raise ValueError('Independent audit boundary or group count differs')
    if report['causal_diffuse_exact']['daily.csv']['comparison'] != 'exact all fields':
        raise ValueError('Control daily fields were not checked exactly')
    if report['source_sha256'] != digest(Path(__file__).with_name('audit_weekly_subsets_independent.py')):
        raise ValueError('Independent auditor changed')
    active = json.loads((ENHANCEMENT/'config/research-stage.json').read_text()).get('latest_subset_research')
    if active and (active['manifest_sha256'] != digest(study/'manifest.json')
                   or active['comparisons_manifest_sha256'] != digest(analysis/'csi1000-subset-comparisons-20261210-v1/manifest.json')
                   or active['independent_audit_manifest_sha256'] != digest(audit/'manifest.json')
                   or active['final_test_access_authorized'] or active['strategy_promoted']):
        raise ValueError('Subset release binding or final-test boundary changed')
    print('Industry quotas, funded subset replay, exact controls and independent risk audit verified')


if __name__ == '__main__':
    main()
