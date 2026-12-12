"""Repair result-table assembly only; never rerun a saved trade/account.

The first assembler passed 'cut' twice to dict after the ledger had already
passed raw accounting. Preserve that failed attempt and audit existing files.
"""
import json,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from stress_execution_v82 import audit_case
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_development_v90/nested_research';F=ROOT/'data/processed/a_share_research_v82'


def one(s):
    original_id=s['id'];folder=B/'physical/accounts'/s['id']
    if not (folder/'receipt.json').exists():
        repair=json.loads((B/'numerical_repair_acceptance.json').read_text())
        require(repair['status']=='PASS' and repair['original_id']==s['id'] and repair['same_economic_objective'],'Unapproved account replacement')
        s=repair['spec'];folder=ROOT/repair['folder'];require(sha256(folder/'receipt.json')==repair['receipt_sha256'],'Retry receipt changed')
    require((folder/'receipt.json').exists(),'Incomplete physical case retained '+s['id'])
    a=audit_case(s,folder);diag=pd.read_parquet(folder/'portfolio_diagnostics.parquet')
    require((diag.feature_date<diag.execution_date).all() and diag.kkt_stationarity.le(2e-7).all(),'Optimizer audit failed')
    require(diag.sum_weight.sub(1).abs().max()<1e-8 and (diag.portfolio_beta<=diag.enforced_beta_cap+2e-7).all(),'Portfolio constraints failed')
    receipt=json.loads((folder/'receipt.json').read_text());holder=json.loads((folder/'physical_accounting_acceptance.json').read_text())
    require(holder['receipt_sha256']==sha256(folder/'receipt.json'),'Holder audit not linked to receipt')
    shadow=None
    if s['name']=='control':
        n=pd.read_parquet(folder/'nav.parquet');old=pd.read_parquet(F/f'physical/accounts/modular82__{s["label"]}__{s["cut"][:4]}__full_catboost/nav.parquet')
        cols=['nav','cash','return','fees','slippage','overnight_pnl','intraday_pnl','corporate_action_pnl']
        require(n.trade_date.equals(old.trade_date),'Shadow dates differ');shadow=float(np.max(abs(n[cols].to_numpy()-old[cols].to_numpy())))
        require(shadow==0,'Control failed exact replay')
    out=dict(a['result']);out.update(id=original_id,actual_account_id=s['id'],folder=str(folder.relative_to(ROOT)),variant=s['name'],label=s['label'],cut=s['cut'],shadow_error=shadow,
        receipt_sha256=sha256(folder/'receipt.json'),ledger_max_error=a['ledger_max_error'])
    save(folder/'nested_repaired_acceptance.json',dict(status='PASS',**out));return out


def main():
    while not (B/'numerical_repair_acceptance.json').exists():
        failure=B.parent/'numerical_repair/failure.json'
        require(not failure.exists(),'Numerical retry requires review');time.sleep(10)
    source=json.loads((B/'plan.json').read_text());freeze_plan(B/'assembly_audit_plan.json',dict(source_sha256=sha256(__file__),
        original_plan_sha256=sha256(B/'plan.json'),audits_saved_accounts_only=True,assembly_executes_no_trades=True,
        original_failure='dict() received duplicate cut key while assembling already audited metrics.',financial_code_changed=False,
        separate_numerical_retry_sha256=sha256(B/'numerical_repair_acceptance.json'),original_failed_account_preserved=True))
    rows=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(one,s) for s in source['specs']]):rows.append(f.result())
    frame=pd.DataFrame(rows).sort_values(['label','variant','cut']);frame.to_csv(B/'audited_metrics.csv',index=False)
    groups=[]
    for (label,variant),g in frame.groupby(['label','variant']):
        groups.append(dict(label=label,variant=variant,folds=len(g),sharpe_median=g.sharpe.median(),sharpe_min=g.sharpe.min(),sharpe_max=g.sharpe.max(),
            cagr_median=g.cagr.median(),max_drawdown_worst=g.max_drawdown.max(),mean_gross_min=g.mean_gross.min()))
    pd.DataFrame(groups).to_csv(B/'summary.csv',index=False)
    save(B/'audit_acceptance.json',dict(status='PASS',accounts=len(rows),rows=rows,source_sha256=sha256(__file__),assembly_executes_no_trades=True,
        separately_registered_numerical_retry=1,original_incomplete_account_preserved=True))
    print('All nested ledgers accepted; metadata assembly repaired',len(rows),flush=True)


if __name__=='__main__':main()
