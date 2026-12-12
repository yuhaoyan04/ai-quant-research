"""Reproduce the public validation path without licensed market inputs."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
from subprocess import run
import sys

import pandas as pd
from index_build.governance import audit_archive


ROOT = Path(__file__).resolve().parent
SYNTHETIC = ROOT / "enhancement/analysis/csi1000-weekly-cost-aware-v2/synthetic.csv"
CAPACITY = ROOT / "enhancement/analysis/csi1000-opening-capacity-v1/synthetic_capacity.csv"
PHYSICAL = ROOT / "enhancement/analysis/csi1000-physical-weekly-v1/synthetic_weekly.csv"
READINESS = ROOT / "enhancement/analysis/csi1000-readiness-repair-v2/readiness_calendar.csv"


def verify_research_v2(output, env):
    """A separate development release; no permission to rerun any reserved account."""
    env = {**env, 'MKL_NUM_THREADS': '1', 'BLIS_NUM_THREADS': '1'}
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'replication/src'), str(ROOT/'enhancement/scripts')])
    tests = sorted(set((ROOT/'enhancement/tests').glob('test_research_v2*.py')) |
                   set((ROOT/'enhancement/tests').glob('test_audit_research_v2*.py')))
    tests += [ROOT/'enhancement/tests/test_development_v2_execution.py',
              ROOT/'enhancement/tests/test_terminal_common_recovery.py',
              ROOT/'enhancement/tests/test_reader_publication.py',
              ROOT/'enhancement/tests/test_reader_workflows.py',
              ROOT/'enhancement/tests/test_check_reader_math.py']
    run([sys.executable, '-m', 'pytest', '-q', *map(str, tests)], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_research_v2.py'], cwd=ROOT, check=True, env=env)
    # Presentation revisions use a new release; historical financial evidence
    # and the original publication contract are not overwritten.
    from check_research_v2 import current_release
    release_path = current_release()
    release = json.loads(release_path.read_text())
    if release.get('presentation_only'):
        run([sys.executable, 'enhancement/scripts/check_reader_report.py'], cwd=ROOT, check=True, env=env)
    with release_path.open('rb') as handle:
        release_digest = file_digest(handle, 'sha256').hexdigest()
    names = {**release['public_files_sha256'], str(release_path.relative_to(ROOT)): release_digest}
    pointer = ROOT/'enhancement/config/publication.json'
    if pointer.exists():
        with pointer.open('rb') as handle:
            names[str(pointer.relative_to(ROOT))] = file_digest(handle, 'sha256').hexdigest()
    result = dict(status='passed', scope='V2 public development release and synthetic tests',
                  sha256=names, private_inputs_opened=0, economic_runs_started=0,
                  independent_holdout_validated=False, old_v1_seal_preserved=True)
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')


def verify_final(output, env):
    """Verify the sealed final release without reopening private data or backtesting."""
    env = {**env, 'MKL_NUM_THREADS': '1', 'BLIS_NUM_THREADS': '1'}
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'replication/src'), str(ROOT/'enhancement/scripts'), env.get('PYTHONPATH', '')])
    tests = ['test_final_quote_inputs', 'test_final_input_continuation', 'test_final_reserved_clock',
             'test_final_reserved_statistics', 'test_audit_final_reserved', 'test_final_gross_reference']
    run([sys.executable, '-m', 'pytest', '-q', *[f'enhancement/tests/{t}.py' for t in tests]],
        cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_final_evaluation.py', '--require-seal'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/diagnose_final_gross_reference.py', '--check'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'dashboard/build_final_figures.py', '--check'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'dashboard/build.py', '--check'], cwd=ROOT, check=True, env=env)
    packet = json.loads((ROOT/'enhancement/analysis/csi1000-final-freeze-20261211-v1/pretest-packet.json').read_text())
    names = set(packet['files_sha256'])
    names.update(['PROJECT.md', 'FINAL_EVALUATION.md', 'README.md', 'VALIDATION.md', 'STRATEGY_CATALOG.md',
                  'verify_public.py', 'enhancement/config/final-evaluation-stage.json', 'dashboard/build.py',
                  'dashboard/index.html', 'dashboard/app.js', 'dashboard/evidence.json', 'dashboard/build_final_figures.py',
                  'dashboard/final_figures.json', 'dashboard/final_chart_data.json'])
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'enhancement/analysis').glob('csi1000-final-*20261211-v*/*')
                 if p.is_file() and p.suffix in {'.csv', '.json', '.png', '.md', '.log', '.py'})
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'dashboard').glob('final_*.png'))
    names.update(str(p.relative_to(ROOT)) for p in (ROOT/'enhancement/scripts').glob('*final*reserved*.py'))
    names.update(['enhancement/scripts/check_final_evaluation.py', 'enhancement/scripts/seal_final_evaluation.py',
                  'enhancement/scripts/render_final_evaluation.py', 'dashboard/check_final_browser.py'])
    hashes = {}
    for name in sorted(names):
        with (ROOT/name).open('rb') as f:
            hashes[name] = file_digest(f, 'sha256').hexdigest()
    sealed = json.loads((ROOT/'enhancement/analysis/csi1000-final-evaluation-20261211-v1/seal.json').read_text())
    result = dict(status='passed', scope='Final sealed public evidence, synthetic tests and independent statistics; no economic rerun',
        sha256=hashes, private_inputs_opened=0, economic_runs_started=0,
        research_conclusion_sealed=sealed['research_conclusion_sealed'], strategy_target_validated=sealed['strategy_target_validated'],
        note='Validation of the archived evidence is distinct from passing the IR target. Private stock audit is hash-bound, not rerun here.')
    (output/'verification.json').write_text(json.dumps(result, indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--final-only', action='store_true', help='Read-only final evidence plus targeted tests; no private data or backtest')
    mode.add_argument('--research-v2-only', '--public-only', dest='research_v2_only', action='store_true',
                      help='Latest public development/report evidence and synthetic tests; no strategy replay')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    synthetic = output / "synthetic.csv"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if args.research_v2_only:
        verify_research_v2(output, env)
        return
    if args.final_only:
        verify_final(output, env)
        return
    a_share_src = str(ROOT.parent / "A-Share/src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (a_share_src, env.get("PYTHONPATH"))))
    release_tests=["enhancement/tests/test_audit_retrospective_price_panel.py",
                   "enhancement/tests/test_research_quote_release.py",
                   "enhancement/tests/test_adjusted_weekly.py",
                   "enhancement/tests/test_fresh_adjusted_risk.py",
                   "enhancement/tests/test_price_only_adjusted_risk.py",
                   "enhancement/tests/test_guarded_impact_optimizer.py",
                   "enhancement/tests/test_mature_risk_calibration.py",
                   "enhancement/tests/test_subset_impact_optimizer.py",
                   "enhancement/tests/test_subset_independent_audit.py",
                   "enhancement/tests/test_mature_oldsignal_risk_scale.py",
                   "enhancement/tests/test_oldsignal_refinement.py",
                   "enhancement/tests/test_final_quote_models.py",
                   "enhancement/tests/test_supervised_enhancement.py",
                   "enhancement/tests/test_prepare_supervised_run.py",
                   "enhancement/tests/test_alpha_shapes.py",
                   "enhancement/tests/test_alpha_shape_check.py",
                   "enhancement/tests/test_alpha_shape_portfolios.py",
                   "enhancement/tests/test_shape_risk_scales.py",
                   "enhancement/tests/test_shape_risk_portfolios.py",
                   "enhancement/tests/test_fast_shape_risk.py",
                   "enhancement/tests/test_fast_risk_parser.py",
                   "enhancement/tests/test_fast_risk_portfolios.py",
                   "enhancement/tests/test_consensus_impact_optimizer.py",
                   "enhancement/tests/test_consensus_portfolios.py",
                   "enhancement/tests/test_coherent_impact_optimizer.py",
                   "enhancement/tests/test_coherent_portfolios.py"]
    run([sys.executable, "-m", "pytest", "-q", "replication/tests", *release_tests], cwd=ROOT, check=True, env=env)
    run([sys.executable, "enhancement/scripts/check_cost_aware_execution.py", "--output", str(synthetic)],
        cwd=ROOT, check=True, env=env)
    pd.testing.assert_frame_equal(pd.read_csv(synthetic), pd.read_csv(SYNTHETIC), rtol=0, atol=1e-7)
    capacity = output / "synthetic_capacity.csv"
    run([sys.executable, "enhancement/scripts/check_opening_capacity.py", "--output", str(capacity)],
        cwd=ROOT, check=True, env=env)
    pd.testing.assert_frame_equal(pd.read_csv(capacity), pd.read_csv(CAPACITY), rtol=1e-11, atol=1e-7)
    physical = output / "synthetic_physical.csv"
    run([sys.executable, "enhancement/scripts/check_physical_weekly.py", "--output", str(physical)],
        cwd=ROOT, check=True, env=env)
    pd.testing.assert_frame_equal(pd.read_csv(physical), pd.read_csv(PHYSICAL), rtol=1e-11, atol=1e-7)
    if audit_archive(READINESS) != json.loads((ROOT / "dashboard/readiness.json").read_bytes()):
        raise ValueError("Dashboard readiness differs from the published archive ledger")
    run([sys.executable, "dashboard/build.py", "--check"], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_retrospective_results.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_targeted_results.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_stability_results.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_development_results.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_clean_evidence.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_native_development.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_full_history_evidence.py'], cwd=ROOT, check=True, env=env)
    monthly = ROOT/'enhancement/analysis/000616-monthly-reconciliation-v1'
    run([sys.executable,str(monthly/'reconcile.py'),'--no-source-check','--self-test'],cwd=ROOT,check=True,env=env)
    inputs = [
        "requirements.lock", "PROJECT.md", "TECHNICAL_DESIGN.md", "DATA_ADMISSION.md", "dashboard/evidence.json",
        'RETROSPECTIVE_RESEARCH.md', 'AGENTS.md', 'VALIDATION.md',
        'replication/src/index_build/retrospective.py', 'replication/src/index_build/csi1000_history.py',
        'enhancement/scripts/study_retrospective_index.py', 'enhancement/scripts/study_retrospective_enhancement.py',
        'enhancement/scripts/render_retrospective_research.py', 'enhancement/scripts/check_retrospective_results.py',
        'dashboard/index.html', 'dashboard/app.js', 'dashboard/style.css', 'dashboard/build.py',
        "enhancement/scripts/check_cost_aware_execution.py", "enhancement/scripts/study_index_execution.py",
        "enhancement/scripts/check_opening_capacity.py", "replication/src/index_build/opening_research.py",
        "enhancement/scripts/build_opening_auction.py", "enhancement/scripts/study_physical_weekly.py",
        "enhancement/scripts/download_opening_tapes.py", "enhancement/scripts/audit_physical_coverage.py",
        "enhancement/scripts/audit_csi_opening_delivery.py", "enhancement/scripts/bind_opening_roster.py",
        "replication/src/index_build/csi_opening_delivery.py",
        "enhancement/scripts/audit_admission_blockers.py",
        "enhancement/scripts/check_data_seal.py",
        "enhancement/scripts/recover_weekly_auctions.py", "enhancement/scripts/summarize_auction_recovery.py",
        "enhancement/scripts/fetch_review_amendments.py",
        "enhancement/scripts/repair_csi1000_readiness.py", "replication/src/index_build/archive_download.py",
        "enhancement/scripts/check_physical_weekly.py", "replication/src/index_build/physical_weekly.py",
        "replication/src/index_build/execution_costs.py", "replication/src/index_build/decision_ledger.py",
        "enhancement/analysis/csi1000-paired-evidence-v1/paired_sensitivity.csv",
        "enhancement/analysis/csi1000-signal-clock-v1/summary.json",
        SYNTHETIC.relative_to(ROOT).as_posix(),
        CAPACITY.relative_to(ROOT).as_posix(),
        PHYSICAL.relative_to(ROOT).as_posix(),
        READINESS.relative_to(ROOT).as_posix(),
        "enhancement/analysis/csi1000-native-opening-v1/summary.json",
        "enhancement/analysis/csi1000-native-opening-v1/requested_deliveries.csv",
        "enhancement/analysis/csi1000-admission-blockers-v1/summary.json",
        "enhancement/analysis/csi1000-admission-blockers-v1/period_blockers.csv",
        "enhancement/analysis/csi1000-admission-explained-v1/summary.json",
        "enhancement/analysis/csi1000-admission-explained-v1/source_search.json",
        "enhancement/analysis/csi1000-admission-explained-v1/public_version_probe.json",
        "enhancement/analysis/csi1000-admission-explained-v1/manifest-2026-10-30.json",
        "enhancement/analysis/csi1000-admission-explained-v1/dolt-pinned-target-count.json",
        "enhancement/analysis/csi1000-admission-explained-v1/dolt-current-target-count.json",
        "enhancement/analysis/csi1000-admission-explained-v1/dolt-pinned-control.json",
        "enhancement/analysis/csi1000-admission-explained-v1/dolt-pinned-any-csi1000.json",
        "replication/queries/juyuan_csi1000_evidence.sql",
        "enhancement/analysis/csi1000-seal-preflight-v1/preflight.json",
        "enhancement/analysis/csi1000-physical-weekly-v1/auction_coverage.json",
        "enhancement/analysis/csi1000-readiness-repair-v2/summary.json",
        "enhancement/analysis/csi1000-readiness-repair-v2/official_membership_events.csv",
        "enhancement/analysis/csi1000-readiness-repair-v2/supersession_audit.json",
        "enhancement/analysis/csi1000-data-recovery-v2/snapshot/auction_coverage.json",
        "enhancement/analysis/csi1000-data-recovery-v2/snapshot/preflight.json",
        "../A-Share/config/intraday_backtest.yaml", "../A-Share/src/quant_research/intraday_backtest.py",
        "../A-Share/src/quant_research/physical_entitlements.py", "../A-Share/src/quant_research/rights_subscriptions.py",
    ]
    for folder in ('csi1000-retrospective-v1', 'csi1000-retrospective-enhancement-v6'):
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / 'enhancement/analysis' / folder).glob('*'))
                   if p.is_file()]
    inputs += [f'enhancement/figures/retrospective_{name}.png' for name in ('replication', 'enhancement')]
    inputs += ['TARGETED_RESEARCH.md', 'replication/src/index_build/early_membership.py']
    inputs += [f'enhancement/scripts/{name}.py' for name in (
        'fetch_early_membership', 'study_targeted_iteration', 'audit_targeted_risk',
        'diagnose_targeted_results', 'export_targeted_report', 'render_targeted_iteration',
        'check_targeted_results')]
    inputs += [f'enhancement/config/{name}.json' for name in (
        'targeted-20261207', 'targeted-risk-calibration-20261207', 'targeted-factorial-20261207')]
    inputs += [p.relative_to(ROOT).as_posix() for p in sorted(
        (ROOT/'enhancement/analysis/csi1000-targeted-iteration-v2').rglob('*')) if p.is_file()]
    inputs += [f'enhancement/figures/targeted_{name}.png' for name in ('replication','enhancement','risk')]
    inputs += ['STABILITY_RESEARCH.md', 'replication/src/index_build/online_blend.py',
               'replication/tests/test_online_blend.py', 'enhancement/figures/stability_mechanisms.png']
    inputs += [f'enhancement/scripts/{name}.py' for name in (
        'prepare_online_stability','evaluate_stability','finalize_stability_evidence',
        'check_stability_results','render_stability')]
    inputs += [f'enhancement/config/{name}.json' for name in (
        'stability-20261207','stability-ablation-20261207','frozen-stability-challenger-20261207')]
    inputs += [p.relative_to(ROOT).as_posix() for p in sorted(
        (ROOT/'enhancement/analysis/csi1000-stability-evidence-v2').rglob('*')) if p.is_file()]
    inputs += ['DEVELOPMENT_RESEARCH.md','enhancement/config/research-stage.json','ci/index-public.yml','ci/README.md']
    for name in ['signal_transforms','training_clock','risk_direction','development_gate']:
        inputs += [f'replication/src/index_build/{name}.py',f'replication/tests/test_{name}.py']
    inputs += ['replication/tests/test_exact_impact.py','replication/tests/test_joint_risk_projection.py']
    inputs += [f'enhancement/scripts/{name}.py' for name in (
        'prepare_signal_alignment','prepare_price_sleeves','fit_open_aligned_models','prepare_risk_allocation',
        'check_development_results','finalize_development','render_development','reproduce_development')]
    inputs += [f'enhancement/config/{name}-20261207.json' for name in (
        'signal-alignment','price-impact','open-aligned-models','open-aligned-verified','joint-projection','risk-allocation')]
    inputs += [p.relative_to(ROOT).as_posix() for p in sorted(
        (ROOT/'enhancement/analysis/csi1000-development-evidence-v3').rglob('*')) if p.is_file()]
    inputs += [f'enhancement/figures/development_{name}.png' for name in ('all_candidates','mechanisms')]
    inputs += ['DATA_RELEASE.md','README.md','enhancement/figures/native_development.png',
               'dashboard/native_development.png','replication/tests/test_native_fit_targets.py']
    for name in ['clean_inputs','data_release']:
        inputs += [f'replication/src/index_build/{name}.py',f'replication/tests/test_{name}.py']
    inputs += [f'enhancement/scripts/{name}.py' for name in (
        'build_clean_features','build_clean_risk','build_clean_benchmark','bind_clean_inputs',
        'check_clean_data','audit_clean_execution_data','export_execution_input_blocks',
        'finalize_clean_data','check_clean_evidence','reproduce_clean_data',
        'evaluate_clean_development','finalize_clean_development','check_native_development','render_native_development')]
    inputs += [f'enhancement/config/{name}-20261208.json' for name in (
        'data-integrity','data-integrity-price-risk','native-execution-data-audit','native-development-evaluation')]
    for folder in ['csi1000-clean-data-seal-20261208-v2','csi1000-native-development-20261208-v2']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/folder).rglob('*')) if p.is_file()]
    inputs += ['FULL_HISTORY_DATA.md','enhancement/config/full-history-data-20261208.json','enhancement/config/history-scan-review-20261208.json','enhancement/config/remaining-history-data-20261208.json']
    for name in ['history_quality','history_repair','history_seal','history_keys','history_terms','history_status']:
        inputs += [f'replication/src/index_build/{name}.py',f'replication/tests/test_{name}.py']
    inputs += [f'enhancement/scripts/{name}.py' for name in (
        'collect_full_history_evidence','audit_full_history','build_full_history_candidate','check_full_history_candidate',
        'collect_reference_crosschecks','catalog_primary_references','audit_reserved_file_metadata','audit_reserved_keys',
        'collect_rights_result_proofs','merge_history_repairs','finalize_full_history_audit','check_full_history_evidence',
        'audit_native_foundation','reproduce_full_history_data','collect_remaining_history_notices','audit_history_status_proofs')]
    run([sys.executable, 'enhancement/scripts/check_research_quote_release.py', '--require-release'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_adjusted_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_alpha_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_subset_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_holdings_diagnostics.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_oldsignal_refinement_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_supervised_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_alpha_shape_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_shape_risk_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_fast_risk_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_consensus_research.py'], cwd=ROOT, check=True, env=env)
    run([sys.executable, 'enhancement/scripts/check_coherent_research.py'], cwd=ROOT, check=True, env=env)
    full_stage=json.loads((ROOT/'enhancement/config/research-stage.json').read_text())
    release_dir=ROOT/full_stage['research_quote_release']['bundle']
    inputs += [p.relative_to(ROOT).as_posix() for p in sorted(release_dir.glob('*.json'))]
    inputs += ['requirements-sources.lock','enhancement/config/data-source-environment-20261208.json']
    inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/full_stage['full_history_evidence_bundle']).rglob('*')) if p.is_file()]
    for folder in ['replication/src/index_build','replication/tests','enhancement/scripts']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/folder).rglob('*.py'))]
    inputs += release_tests
    inputs += [(monthly/name).relative_to(ROOT).as_posix() for name in
               ['README.md','manifest.json','reconcile.py','reconciliation.json']]
    inputs += ['enhancement/config/historical-reorganization-exclusions-20261209.json',
               'enhancement/config/actual_holder_stock_dividend_five_sources.json',
               'enhancement/config/actual_holder_stock_dividend_five_overlay.json']
    inputs += ['ADJUSTED_RESEARCH.md']
    for name in ['causal-adjusted-quotes-20261210-v1','csi1000-adjusted-baseline-20261210-v7','csi1000-adjusted-weekly-20261210-v3']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).glob('*')) if p.is_file()]
    inputs += ['enhancement/tests/test_adjusted_weekly.py']
    inputs += ['ALPHA_ALLOCATION_RESEARCH.md']
    for name in ['csi1000-causal-alpha-20261210-v1','csi1000-causal-alpha-20261210-v1-audit',
                 'fresh-adjusted-risk-20261210-v5','price-only-adjusted-risk-calibration-20261210-v1',
                 'mature-price-only-risk-calibration-20261210-v1','csi1000-guarded-numerical-audit-20261210-v4',
                 'csi1000-guarded-soc-equivalence-20261210-v1','csi1000-alpha-allocation-20261210-v3',
                 'csi1000-alpha-incremental-20261210-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).glob('*')) if p.is_file()]
    inputs += release_tests
    for name in ['csi1000-newrank-guarded-20261210-v2','csi1000-rank-alpha-fixedscale-20261210-v2']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).glob('*')) if p.is_file()]
    inputs += ['STOCK_SELECTION_RESEARCH.md', 'dashboard/subset_comparison.png',
               'replication/tests/test_industry_subsets.py']
    for name in ['build_industry_subsets','subset_impact_optimizer','study_weekly_subsets',
                 'check_weekly_subsets','audit_weekly_subsets_independent',
                 'summarize_subset_allocation','check_subset_research']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['csi1000-industry-subsets-20261210-v1', 'csi1000-weekly-subsets-20261210-v1',
                 'csi1000-subset-independent-audit-20261210-v1','csi1000-subset-comparisons-20261210-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).glob('*')) if p.is_file()]
    inputs += ['HOLDINGS_COMPARISON.md', 'replication/tests/test_compare_frozen_holdings.py']
    for name in ['replay_frozen_holdings','check_frozen_holdings_replay','compare_frozen_holdings',
                 'audit_alpha_input_changes','check_holdings_diagnostics']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['csi1000-holdings-replay-20261210-v1','csi1000-holdings-comparison-20261210-v1',
                 'csi1000-alpha-input-changes-20261210-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).glob('*')) if p.is_file()]
    inputs += ['OLDSIGNAL_REFINEMENT.md','dashboard/oldsignal_refinement.png',
               'replication/tests/test_old_alpha_refinement.py']
    for name in ['build_old_alpha_refinement','build_mature_oldsignal_risk_scale','study_oldsignal_refinement',
                 'check_oldsignal_refinement','audit_oldsignal_refinement','summarize_oldsignal_refinement',
                 'check_oldsignal_refinement_research']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['old-alpha-refinement-20261210-v1','mature-oldsignal-risk-scale-20261210-v1',
                 'csi1000-oldsignal-refinement-20261210-v1','csi1000-oldsignal-refinement-20261210-v2',
                 'csi1000-oldsignal-refinement-audit-20261210-v1','csi1000-oldsignal-refinement-comparisons-20261210-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).glob('*')) if p.is_file()]
    inputs += ['SUPERVISED_RESEARCH.md', 'dashboard/supervised_comparison.png',
               'enhancement/config/supervised-evaluation-20261210-v1.json',
               'replication/tests/test_final_quote_supervised_features.py']
    for name in ['build_final_quote_supervised_features', 'build_final_quote_models',
                 'study_supervised_enhancement', 'check_supervised_enhancement',
                 'audit_supervised_quote_study', 'summarize_supervised_enhancement', 'check_supervised_research',
                 'prepare_supervised_run']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['final-quote-supervised-features-20261210-v1', 'csi1000-final-quote-models-20261210-v1',
                 'csi1000-supervised-enhancement-20261210-v1', 'csi1000-supervised-independent-audit-20261210-v1',
                 'csi1000-supervised-comparisons-20261210-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).rglob('*')) if p.is_file()]
    inputs += ['ALPHA_SHAPE_RESEARCH.md', 'dashboard/alpha_shape_comparison.png',
               'enhancement/config/alpha-shape-evaluation-20261211-v1.json']
    for name in ['build_alpha_shapes', 'check_alpha_shapes', 'study_alpha_shapes',
                 'check_alpha_shape_portfolios', 'audit_alpha_shapes', 'summarize_alpha_shapes',
                 'check_alpha_shape_research']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['csi1000-alpha-shapes-20261211-v1', 'csi1000-alpha-shape-validation-20261211-v1',
                 'csi1000-alpha-shape-portfolios-20261211-v1', 'csi1000-alpha-shape-independent-audit-20261211-v1',
                 'csi1000-alpha-shape-comparisons-20261211-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).rglob('*')) if p.is_file()]
    inputs += ['SHAPE_RISK_RESEARCH.md', 'dashboard/shape_risk_comparison.png',
               'enhancement/config/shape-risk-evaluation-20261211-v1.json']
    for name in ['inspect_shape_reference_gaps', 'build_shape_risk_scales', 'check_shape_risk_scales',
                 'study_shape_risk_portfolios', 'check_shape_risk_portfolios', 'audit_shape_risk_scaling',
                 'summarize_shape_risk', 'check_shape_risk_research', 'prepare_shape_risk_run']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['csi1000-shape-risk-scale-gap-inventory-20261211-v1', 'csi1000-shape-risk-scales-20261211-v1',
                 'csi1000-shape-risk-portfolios-20261211-v1', 'csi1000-shape-risk-independent-audit-20261211-v1',
                 'csi1000-shape-risk-comparisons-20261211-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).rglob('*')) if p.is_file()]
    inputs += ['FAST_RISK_RESEARCH.md', 'dashboard/fast_risk_wealth.png', 'dashboard/fast_risk_paths.png',
               'enhancement/config/fast-risk-evaluation-20261211-v1.json',
               'enhancement/config/fast-risk-block60-sensitivity-20261211-v1.json']
    for name in ['build_fast_shape_risk', 'check_fast_shape_risk', 'check_fast_shape_risk_v2',
                 'seal_fast_shape_risk', 'study_fast_risk_portfolios', 'check_fast_risk_portfolios',
                 'audit_fast_risk', 'summarize_fast_risk', 'check_fast_risk_block60',
                 'check_fast_risk_research', 'prepare_fast_risk_run', 'render_fast_risk_figures']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['csi1000-fast-shape-risk-scales-20261211-v1', 'csi1000-fast-risk-portfolios-20261211-v1',
                 'csi1000-fast-risk-independent-audit-20261211-v1', 'csi1000-fast-risk-comparisons-20261211-v1',
                 'csi1000-fast-risk-block60-20261211-v1', 'csi1000-fast-risk-figures-20261211-v2']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).rglob('*')) if p.is_file()]
    inputs += ['CONSENSUS_RESEARCH.md', 'dashboard/check_consensus_browser.py', 'dashboard/consensus_wealth.png', 'dashboard/consensus_risk.png',
               'enhancement/config/consensus-evaluation-20261211-v1.json',
               'enhancement/config/consensus-statistics-20261211-v1.json']
    for name in ['audit_fast_risk_mechanism', 'consensus_impact_optimizer', 'study_consensus_portfolios',
                 'check_consensus_portfolios', 'audit_consensus_portfolios', 'summarize_consensus',
                 'check_consensus_research', 'prepare_consensus_run']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['csi1000-fast-risk-mechanism-20261211-v1', 'csi1000-consensus-portfolios-20261211-v1',
                 'csi1000-consensus-independent-audit-20261211-v1', 'csi1000-consensus-comparisons-20261211-v1',
                 'csi1000-consensus-audit-support-note-20261211-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).rglob('*')) if p.is_file()]
    inputs += ['COHERENT_RESEARCH.md', 'dashboard/coherent_wealth.png', 'dashboard/coherent_risk.png',
               'dashboard/coherent_attribution.png', 'dashboard/check_coherent_browser.py',
               'enhancement/config/coherent-evaluation-20261211-v1.json',
               'enhancement/config/coherent-statistics-20261211-v1.json']
    for name in ['coherent_impact_optimizer', 'study_coherent_portfolios', 'check_coherent_portfolios',
                 'audit_coherent_portfolios', 'summarize_coherent', 'check_coherent_research', 'prepare_coherent_run']:
        inputs += [f'enhancement/scripts/{name}.py']
    for name in ['csi1000-coherent-portfolios-20261211-v1', 'csi1000-coherent-independent-audit-20261211-v1',
                 'csi1000-coherent-comparisons-20261211-v1']:
        inputs += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'enhancement/analysis'/name).rglob('*')) if p.is_file()]
    # Keep the complete historical path and also validate the authoritative final state.
    run([sys.executable, 'enhancement/scripts/check_final_evaluation.py', '--require-seal'], cwd=ROOT, check=True, env=env)
    inputs += ['FINAL_EVALUATION.md', 'enhancement/config/active-research-stage.json',
               'enhancement/config/final-evaluation-stage.json', 'enhancement/analysis/csi1000-final-evaluation-20261211-v1/seal.json']
    digests = {}
    for name in inputs:
        with (ROOT / name).open("rb") as file:
            digests[name] = file_digest(file, "sha256").hexdigest()
    result = {"scope": "public_synthetic_and_report_artifacts", "python": sys.version.split()[0],
              "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow")},
              "synthetic_absolute_tolerance": 1e-7, "sha256": digests, "status": "passed"}
    (output / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
