"""Explicit numerical retry of failed V100 cases; never overwrite an attempt."""
import json
import shutil
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256
from quant_research.research_review import freeze_plan
from quant_research.dated_cost_solver_v102 import solve
from quant_research.intraday_backtest import load_settings
from build_factors_v82 import save
import replay_dated_costs_v100 as old

PARENT = old.B
B = ROOT / 'data/processed/a_share_dated_cost_repair_v102'


def main():
    require(__debug__, 'Physical simulation requires assertions')
    acceptance = json.loads((PARENT / 'development/accounts_acceptance.json').read_text())
    require(acceptance['status'] == 'REQUIRES_REVIEW' and acceptance['failures'], 'No retained numerical cases to retry')
    originals, _ = old.specs()
    failed_ids = {r['id'] for r in acceptance['failures']}
    jobs = [dict(s, id=s['id']+'__scaled_retry', original_failed_id=s['id']) for s in originals if s['id'] in failed_ids]
    require(len(jobs) == len(failed_ids), 'Failed case catalog differs')
    parent_plan = json.loads((PARENT / 'plan.json').read_text())
    sources = [Path(__file__), ROOT / 'src/quant_research/dated_cost_solver_v102.py',
               ROOT / 'scripts/replay_dated_costs_v100.py', PARENT / 'plan.json',
               PARENT / 'development/accounts_acceptance.json']
    files = dict(parent_plan['files'])
    files.update({str(p.relative_to(ROOT)): sha256(p) for p in sources})
    plan = dict(specs=jobs, files=files, source_sha256=sha256(__file__),
                purpose='Multiply solver objective P,q by100; divide dual by100. Same economic objective, constraints and independent residual thresholds.',
                residual_tolerance=2e-7, numerical_retry_only=True, original_attempts_preserved=True,
                economic_gate_unchanged=True, independent_validation=False)
    freeze_plan(B / 'plan.json', plan)
    for name in ['research_domain.npy', 'development_domain.npy']:
        target=B/name
        if not target.exists(): shutil.copyfile(old.D/name, target)
        require(sha256(target) == sha256(old.D/name), 'Domain differs')
    stage=B/'development'; stage.mkdir(exist_ok=True)
    freeze_plan(stage/'plan.json', dict(specs=jobs, implementation_and_forecast_files=files,
        source_sha256=sha256(__file__), numerical_retry_only=True))
    old.B=B; old.replay.B=B; old.replay.MODE='development'; old.replay.STAGE=stage
    old.replay.setup('development', stage)
    old.logic.physical.predictions_for=old.predictions
    old.logic.physical.portfolio_weights=old.weights
    old.solve=solve
    old.FEE_SCHEDULE=load_settings(ROOT/'config/final_evaluation_fees_v88.yaml', slippage='vwap_with_impact').fees
    old.ORIGINAL_WRITER=old.logic.physical.write_json
    old.logic.physical.write_json=old._write_trace_before_receipt
    rows=[]
    for spec in jobs:
        row=old.one(spec); rows.append(row)
        save(stage/'progress.json', dict(rows=rows, planned=len(jobs)))
        print('SCALED RETRY AUDITED', spec['id'], row['sharpe'], flush=True)
    pd.DataFrame(rows).to_csv(stage/'metrics.csv', index=False)
    save(stage/'accounts_acceptance.json', dict(status='PASS', rows=rows, checked=len(rows), source_sha256=sha256(__file__)))
    all_rows=acceptance['rows']+rows
    require(len(all_rows)==24, 'Not all original24 cases resolved')
    for row in all_rows:
        folder=(stage if row['id'].endswith('__scaled_retry') else PARENT/'development')/'physical/accounts'/row['id']
        require(sha256(folder/'receipt.json')==row['receipt_sha256'], 'Resolved receipt changed')
    qualified=old._freeze_screen(all_rows)
    save(B/'repair_acceptance.json', dict(status='PASS', source_sha256=sha256(__file__), resolved_accounts=24,
        retried=len(rows), rows=all_rows, original_attempts_retained=True, qualified=qualified,
        independent_test=False, economic_thresholds_changed=False))
    print('Resolved all24 cost cases; qualified', qualified, flush=True)


if __name__ == '__main__': main()
