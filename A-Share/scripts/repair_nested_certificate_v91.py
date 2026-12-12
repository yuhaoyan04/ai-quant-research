"""One explicit numerical retry. Preserve the original incomplete account.

The interior-point status AlmostSolved is accepted only if the SAME primal,
dual, complementarity, budget, cap and beta checks all pass at <=2e-7.
"""
import json
import pandas as pd
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.portfolio_solver_v91 import solve
from build_factors_v82 import save
import research_nested_portfolios_v90 as nested
import run_development_v89 as logic


def main():
    old=ROOT/'data/processed/a_share_development_v90/nested_research';dest=ROOT/'data/processed/a_share_development_v90/numerical_repair'
    original='nested90__open5d__2021__cal_model_full';source=json.loads((old/'plan.json').read_text())
    s=next(s for s in source['specs'] if s['id']==original);s=dict(s,id=original+'__certificate_retry')
    files=dict(source['implementation_and_forecast_files']);files.update({str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'src/quant_research/portfolio_solver_v91.py']})
    plan=dict(specs=[s],implementation_and_forecast_files=files,original_plan_sha256=sha256(old/'plan.json'),original_id=original,
        preserved_failure_sha256=sha256(old/'physical/accounts'/original/'pending_review.json'),economic_changes=False,
        solver_status_adaptation='AlmostSolved requires same independent<=2e-7 KKT certificate. No financial constraint relaxation.')
    freeze_plan(dest/'plan.json',plan);nested.B=dest;nested.setup(plan);logic.solve=solve;logic.SPEC=s;logic.DIAGNOSTICS.clear()
    r=logic.physical.attempt(s)
    if r['status']!='REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT':
        save(dest/'failure.json',r);raise ValueError('Numerical retry retained '+str(r))
    folder=logic.physical.P/'accounts'/s['id'];receipt=json.loads((folder/'receipt.json').read_text())
    if 'portfolio_diagnostics.parquet' not in receipt['files']:
        pd.DataFrame(logic.DIAGNOSTICS).to_parquet(folder/'portfolio_diagnostics.parquet',index=False)
        receipt['files']['portfolio_diagnostics.parquet']=sha256(folder/'portfolio_diagnostics.parquet');save(folder/'receipt.json',receipt)
    from audit_strategy_account_v63 import audit
    from stress_execution_v82 import audit_case
    audit(folder);a=audit_case(s,folder);d=pd.read_parquet(folder/'portfolio_diagnostics.parquet')
    require(d.kkt_stationarity.le(2e-7).all() and d.kkt_primal.le(2e-7).all(),'Retry KKT failed')
    record=dict(status='PASS',original_id=original,spec=s,folder=str(folder.relative_to(ROOT)),receipt_sha256=sha256(folder/'receipt.json'),
        source_sha256=sha256(__file__),same_economic_objective=True,original_failure_preserved=True,result=a['result'],
        solver_status_counts=d.solver_status.value_counts().to_dict())
    save(old/'numerical_repair_acceptance.json',record);save(dest/'acceptance.json',record)
    print('Numerical retry independently accepted',record['solver_status_counts'],flush=True)


if __name__=='__main__':main()
