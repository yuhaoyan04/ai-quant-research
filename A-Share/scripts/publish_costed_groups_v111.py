"""Seal all 22 costed comparisons, retaining failures and the prior release."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, source_migrations, verify_files

B = ROOT / 'data/processed/a_share_costed_groups_v111'
EXPERIMENT = ROOT / 'data/processed/a_share_factor_group_execution_v107'
PARENT = ROOT / 'data/processed/a_share_reader_report_v106/delivery_release.json'
ALIASES = ('PROJECT.md', 'README.md', 'config/current_research.yaml', 'docs/PROJECT.html')
SOURCES = (
    'scripts/run_factor_group_execution_v107.py',
    'scripts/repair_factor_group_numerics_v108.py',
    'scripts/repair_factor_group_presolve_v110.py',
    'scripts/analyze_factor_group_execution_v109.py',
    'scripts/publish_costed_groups_v111.py',
    'scripts/verify_costed_groups_v111.py',
    'scripts/render_reader_report_v111.js',
    'scripts/export_reader_report_v111.py',
    'scripts/run_current_research.py',
    'src/quant_research/factor_group_signals_v107.py',
    'src/quant_research/factor_group_figures_v107.py',
    'src/quant_research/dated_cost_conditioned_v108.py',
    'src/quant_research/dated_cost_presolve_v110.py',
    'src/quant_research/strict_integrity.py',
    'tests/test_factor_group_signals_v107.py',
    'tests/test_dated_cost_conditioned_v108.py',
    'tests/test_dated_cost_presolve_v110.py',
    'tests/test_costed_group_entry_v111.py',
    'config/factor_group_execution_v107.yaml',
    'config/source_migrations_v111.yaml',
)


def read(path):
    return json.loads(path.read_text())


def validate():
    parent = read(PARENT)
    for live, archive in parent['publication'].items():
        require(sha256(ROOT / archive) == parent['files'][live], 'Prior publication changed')
    old = yaml.safe_load((ROOT / parent['publication']['config/current_research.yaml']).read_text())
    current = yaml.safe_load((ROOT / 'config/current_research.yaml').read_text())
    editable = {'version', 'active_research_entry', 'active_evaluation_entry', 'delivery_release',
                'report_evidence', 'report_publisher', 'report_renderer'}
    require(set(old) == set(current) and all(current[k] == v for k, v in old.items()
                                            if k not in editable), 'Main economic recipe changed')
    analysis = read(EXPERIMENT / 'final_analysis/acceptance.json')
    require(analysis['status'] == 'PASS' and analysis['accounts'] == 22
            and analysis['per_account_optimizer_audits'] == 458
            and analysis['per_account_nav_days'] == 459
            and not analysis['winner_selected'], 'Incomplete costed account comparison')
    require(analysis['source_sha256'] == sha256(ROOT / 'scripts/analyze_factor_group_execution_v109.py'),
            'Analysis source changed')
    for part, key in [('development/acceptance_controls.json', 'controls_sha256'),
                      ('development/acceptance_groups.json', 'groups_sha256'),
                      ('numerical_repair_v108/acceptance.json', 'v108_sha256'),
                      ('numerical_repair_v110/acceptance.json', 'v110_sha256')]:
        require(sha256(EXPERIMENT / part) == analysis[key], 'Account selection changed')
    for relative in ['plan.json', 'numerical_repair_v108/plan.json', 'numerical_repair_v110/plan.json']:
        verify_files(ROOT, read(EXPERIMENT / relative)['files'])
    plan = read(EXPERIMENT / 'plan.json')
    require(plan['parent_sha256'] == sha256(PARENT) and not plan['evaluation_y_used']
            and plan['no_winner_selection'], 'Frozen signal protocol changed')
    audits = read(EXPERIMENT / 'final_analysis/independent_audits.json')['audits']
    require(len(audits) == 22, 'Missing independent objective audits')
    for audit in audits:
        folder = ROOT / audit['folder']
        require(audit['status'] == 'PASS' and len(audit['execution_groups']) == 458,
                'Incomplete original objective certification')
        require(sha256(folder / 'receipt.json') == audit['receipt_sha256'], 'Audited receipt changed')
        receipt = read(folder / 'receipt.json')
        verify_files(folder, receipt['files'])
    controls = read(EXPERIMENT / 'development/acceptance_controls.json')['rows']
    require(len(controls) == 2 and all(r['reference_maximum_error'] == 0 for r in controls),
            'Reference main strategy did not reproduce exactly')
    metrics = pd.read_csv(EXPERIMENT / 'final_analysis/final_metrics.csv')
    require(len(metrics) == 22 and set(zip(metrics.label, metrics.group))
            == {(label, g) for label in ['close5d', 'open5d'] for g in range(11)},
            'Missing group results')
    public = pd.read_csv(ROOT / 'docs/results/factor_group_metrics_v111.csv')
    pd.testing.assert_frame_equal(metrics.drop(columns=['id', 'folder']), public)
    require(sha256(EXPERIMENT / 'final_analysis/normalized_curves.csv')
            == sha256(ROOT / 'docs/results/factor_group_nav_v111.csv'), 'Published NAVs differ')
    text = (ROOT / 'PROJECT.md').read_text()
    html = (ROOT / 'docs/PROJECT.html').read_text()
    for forbidden in ['公开代码版', '本地归档', '原冻结', r'\operatorname', 'The following macros are not allowed']:
        require(forbidden not in text and forbidden not in html, 'Unwanted report expression')
    require('docs/figures/costed_groups_v109/factor_groups.png' in text
            and 'docs/figures/reader_v106/factor_groups.png' not in text,
            'Report still presents the gross synthetic diagnostic')
    require('1.083/1.073' in text and '开发评估期' in text, 'Economic status changed')
    render = read(B / 'render_validation.json')
    require(render['katex_errors'] == 0 and render['figures'] == 6 and render['tables'] == 9
            and render['editable_diagrams'] == 2, 'Report rendering failed')
    require(render['source_sha256'] == sha256(ROOT / 'PROJECT.md')
            and render['html_sha256'] == sha256(ROOT / 'docs/PROJECT.html'), 'Rendered report stale')
    require(read(B / 'browser_validation.json')['status'] == 'PASS', 'Browser check failed')
    require(read(B / 'test_acceptance.json')['status'] == 'PASS', 'Code tests failed')
    return parent, analysis


def main():
    require(not (B / 'delivery_release.json').exists(), 'Costed comparison already sealed')
    parent, analysis = validate()
    moves = source_migrations(ROOT)
    files = {moves.get((n, h), n): h for n, h in parent['files'].items()
             if n not in parent['publication']}

    def add(path):
        n = str(path.relative_to(ROOT))
        h = sha256(path)
        require(n not in files or files[n] == h, 'Inherited artifact modified: ' + n)
        files[n] = h

    add(PARENT)
    for relative in SOURCES:
        add(ROOT / relative)
    publication = {}
    for live in ALIASES:
        archive = B / 'publication' / live
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / live, archive)
        publication[live] = str(archive.relative_to(ROOT))
        add(ROOT / live)
    for folder in [EXPERIMENT, B, ROOT / 'scripts/legacy/v106',
                   ROOT / 'docs/figures/costed_groups_v109']:
        for path in folder.rglob('*'):
            if path.is_file() and path.name != 'delivery_release.json':
                add(path)
    for name in ['factor_group_metrics_v111.csv', 'factor_group_nav_v111.csv']:
        add(ROOT / 'docs/results' / name)
    delta = {n: h for n, h in files.items() if parent['files'].get(n) != h}
    checked = verify_files(ROOT, delta)
    result = dict(
        status='AUDITED_COSTED_FACTOR_COMPARISON', files=files, publication=publication,
        parent_sha256=sha256(PARENT), economic_status=parent['economic_status'],
        development_goal_reached=False, strategy_promoted=False, production_approved=False,
        pristine_independent_validation=False, main_strategy_unchanged=True,
        original_data_and_models_unchanged=True, new_comparison_accounts=22,
        optimizer_date_audits=22 * 458, account_nav_days=459,
        comparison_acceptance_sha256=sha256(EXPERIMENT / 'final_analysis/acceptance.json'),
        all_failures_retained=True, numerical_change_only='Exact minimum-beta affine presolve',
        winner_selected=False, independent_test=False,
        changes=['Replace gross conditional spread with costed long-only accounts',
                 'Same dates, capital, portfolio and execution rules as main strategy',
                 'Publish complete aggregate NAVs, turnover, fees, slippage and beta relaxations'],
        delta_files=delta, verification=dict(changed_and_new=checked, parent_graph_inherited=True))
    (B / 'delivery_release.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], accounts=22, files=len(files),
                         delta_files=len(delta)), ensure_ascii=False))


if __name__ == '__main__':
    main()
