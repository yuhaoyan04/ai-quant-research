"""Apply bounded audit to already saved accounts without repeating any trades."""
import json
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.research_review import freeze_plan
from audit_authorized_final_v88 import audit
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_final_evaluation_v88'


def main():
    plan=json.loads((B/'execution_plan.json').read_text());verify_files(ROOT,plan['implementation'])
    receipts={s['id']:sha256(B/'physical/accounts'/s['id']/'receipt.json') for s in plan['specs']}
    freeze_plan(B/'authorized_audit_plan.json',dict(source_sha256=sha256(__file__),original_execution_plan_sha256=sha256(B/'execution_plan.json'),
        saved_receipt_sha256=receipts,implementation={name:sha256(ROOT/name) for name in ['scripts/authorize_existing_accounts_v88.py',
            'scripts/audit_authorized_final_v88.py','src/quant_research/account_audit_v88.py']},
        date_guard_adaptation_only=True,simulation_repeated=False,strategy_changed=False,economic_gate_changed=False))
    rows=[]
    for spec in plan['specs']:
        folder=B/'physical/accounts'/spec['id'];rows.append(audit(spec,folder))
        require(sha256(folder/'receipt.json')==receipts[spec['id']],'Auditing changed the simulated account')
    save(B/'accounts_acceptance.json',dict(status='PASS',checked=2,rows=rows,holdout_accessed=True,
        source_sha256=sha256(__file__),simulation_repeated=False,date_scope_fix_only=True))


if __name__=='__main__':main()
