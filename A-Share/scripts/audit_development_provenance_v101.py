"""Resolve reused controls and retained failed attempts without rewriting them."""
import json
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files, source_migrations
from build_factors_v82 import save

B = ROOT / 'data/processed/a_share_strategy_development_v101'
A = ROOT / 'data/processed/a_share_development_v89'
D = ROOT / 'data/processed/a_share_conditional_domain_v91'
R = ROOT / 'data/processed/a_share_conditional_rules_v94'


def main():
    rows = pd.read_csv(B / 'collection/all_accounts.csv')
    require(rows.accounting_audited.all(), 'Unaudited completed account')
    moves = source_migrations(ROOT)
    reuse = []
    plan = json.loads((R / 'execution_plan.json').read_text())
    require(plan['registered_control_reuses'] == 24, 'Unexpected reuse design')
    unchanged = ['cut', 'label', 'direction', 'names_total', 'retain_multiple', 'resize_band', 'resize_basis',
                 'cost_reference', 'turnover_cost', 'stock_cap', 'beta_cap', 'adv_floor_cny', 'participation',
                 'impact_coefficient', 'opening_basis', 'weights', 'x', 'y', 'model_weight', 'cov', 'local_rank']
    for s in plan['specs']:
        if s['name'] not in ['control', 'pool_reference']:
            continue
        name = 'control' if s['name'] == 'control' else 'pool_reference_global_rank'
        year = str(s['cut'])[:4]; stage = 'development' if year == '2025' else 'research'
        path = D / stage / 'physical/accounts' / f'domain91__{s["label"]}__{year}__{name}'
        receipt = json.loads((path / 'receipt.json').read_text()); original = receipt['spec']
        for field in unchanged:
            require(s[field] == original[field], f'Reused-control setting differs: {field}')
        require(s['pool'] == original['pool'] and not s['retrain'] and not original['retrain'], 'Wrong pool or fit reuse')
        found = rows.loc[rows.folder == str(path.relative_to(ROOT))]
        require(len(found) == 1 and found.iloc[0].accounting_audited, 'Reused control has no current accounting audit')
        require(found.iloc[0].receipt_sha256 == sha256(path / 'receipt.json'), 'Reused receipt changed')
        verify_files(path, receipt['files'])
        reuse.append(dict(design_id=s['id'], resolved_folder=str(path.relative_to(ROOT)),
                          receipt_sha256=sha256(path / 'receipt.json'), identical_recipe_fields=unchanged,
                          signal='Same original global CatBoost ranks and quality/risk/beta formula; pool reference additionally restricts identical precomputed ex-ante600 mask.',
                          historical_control_exact_replay=year != '2025'))
    require(len(reuse) == 24, 'Not all reused controls resolved')
    for name in ['research_domain.npy', 'development_domain.npy']:
        require(sha256(R / name) == sha256(D / name), 'Reuse domain differs')
    save(B / 'reused_controls_acceptance.json', dict(status='PASS', controls=reuse, original_receipts_unchanged=True))
    incomplete = json.loads((B / 'collection/incomplete_attempts.json').read_text())
    resolutions = []
    for attempt in incomplete:
        old = ROOT / attempt['folder']; cohort = attempt['source_cohort']
        if cohort == 'development_v89':
            target = ROOT / 'data/processed/a_share_development_v90/physical/accounts' / old.name.replace('dev89__', 'dev90__')
            reason = 'Explicit V90 Clarabel numerical continuation plus completed calendar source registry; original failed attempt retained.'
        elif cohort == 'nested_research_v90':
            target = ROOT / 'data/processed/a_share_development_v90/numerical_repair/physical/accounts' / (old.name + '__certificate_retry')
            reason = 'Explicit certificate retry: AlmostSolved accepted only with unchanged independent KKT/cone residual tolerances; original attempt retained.'
        elif cohort == 'dated_costs_v100_development':
            target = ROOT / 'data/processed/a_share_dated_cost_repair_v102/development/physical/accounts' / (old.name + '__scaled_retry')
            reason = 'Explicit numerical retry with solver objective scaled100 and dual divided100; same economic objective/constraints and unchanged independent2e-7 residual threshold.'
        else:
            raise ValueError('Unresolved active attempt: ' + str(old))
        found = rows.loc[rows.folder == str(target.relative_to(ROOT))]
        require(len(found) == 1 and found.iloc[0].accounting_audited, 'Missing audited successor ' + str(target))
        resolutions.append(dict(failed_folder=attempt['folder'], successor_folder=str(target.relative_to(ROOT)),
                                successor_receipt_sha256=sha256(target / 'receipt.json'), resolution=reason,
                                failed_attempt_performance_used=False))
    cost_failures = json.loads((ROOT / 'data/processed/a_share_dated_costs_v100/development/accounts_acceptance.json').read_text())['failures']
    require(len(resolutions) == 19+len(cost_failures), 'Not all retained failed attempts were resolved')
    save(B / 'retained_attempts_acceptance.json', dict(status='PASS', rows=resolutions, active_unresolved_attempts=0,
        archived_incomplete_attempts=len(resolutions), failures_deleted=False))
    # Check every explicitly named source/input mapping in newly registered plans.
    roots = [ROOT / 'data/processed' / name for name in [
        'a_share_development_v89', 'a_share_development_v90', 'a_share_conditional_domain_v91',
        'a_share_conditional_ridge_v92', 'a_share_conditional_rules_v94', 'a_share_soft_selection_v95',
        'a_share_capacity_universe_v96', 'a_share_price_only_v97', 'a_share_ranking_loss_v98', 'a_share_dated_costs_v100', 'a_share_dated_cost_repair_v102']]
    checked = []
    for root in roots:
        for path in sorted(root.rglob('*plan.json')):
            record = json.loads(path.read_text())
            for field in ['files', 'implementation', 'inputs', 'implementation_and_forecast_files']:
                mapping = record.get(field)
                if not isinstance(mapping, dict) or not mapping:
                    continue
                if not all(isinstance(v, str) and len(v) == 64 for v in mapping.values()):
                    continue
                result = verify_files(ROOT, mapping, migrations=moves)
                checked.append(dict(plan=str(path.relative_to(ROOT)), field=field, **result))
    save(B / 'provenance_acceptance.json', dict(status='PASS', source_sha256=sha256(__file__),
        reused_controls=24, archived_incomplete_attempts=len(resolutions), active_unresolved_attempts=0, verified_plan_maps=checked,
        no_fitting_or_trading=True))
    print('Provenance passed:', len(checked), 'plan mappings;24 controls;',len(resolutions),'retained superseded attempts', flush=True)


if __name__ == '__main__':
    main()
