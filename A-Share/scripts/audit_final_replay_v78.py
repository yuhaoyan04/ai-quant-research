"""Independent fresh-ledger checks and dated-contract audit before final analysis."""
import ast,json,types
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.evaluation_audit_v78 import reconcile,metrics,close
from final_replay_v78 import B,OLD,CONFIG,save,original,active_snapshot
from audit_detail_v77 import ExplicitAssertions
from audit_execution_v77 import quote


def explicit_module(name):
    p=ROOT/'scripts'/name;t=ExplicitAssertions().visit(ast.parse(p.read_text()));ast.fix_missing_locations(t)
    m=types.ModuleType(name[:-3]+'_v78_explicit');m.__file__=str(p);exec(compile(t,str(p),'exec',optimize=0),m.__dict__);return m


def main():
    require(not (B/'delivery_release.json').exists(),'Final evaluation audit sealed')
    plan=json.loads((B/'preregistration.json').read_text());require(sha256(CONFIG)==plan['protocol_sha256'],'Final protocol changed')
    status=json.loads((B/('dated_replay_status.json' if (B/'active_snapshot.json').exists() else 'replay_status.json')).read_text());require(len(status['results'])==4 and all(r['status']=='REPLAY_COMPLETE' for r in status['results']),'Four fresh accounts not complete')
    accounting=explicit_module('audit_holdout_accounting_v66.py');capacity=explicit_module('audit_holdout_capacity_v66.py');final=explicit_module('audit_final_holdout_v66.py')
    capacity.account_audit=accounting.audit;capacity.load_raw_context=accounting.load_raw_context;final.base_audit=capacity.audit
    accounting.load_raw_context();capacity.load_market();rows=[]
    for spec in plan['specs']:
        folder=active_snapshot()/'accounts'/spec['id'];r=json.loads((folder/'receipt.json').read_text());require(r['spec']==spec,'Fresh account deviated from preregistration')
        verify_files(folder,r['files']);require(r['holdout_accessed'],'Missing evaluation disclosure')
        n=pd.read_parquet(folder/'nav.parquet');pos=pd.read_parquet(folder/'positions.parquet');fills=pd.read_parquet(folder/'fills.parquet');claims=pd.read_parquet(folder/'claims.parquet');sleeves=pd.read_parquet(folder/'sleeves.parquet')
        frames=[pd.read_parquet(folder/(k+'.parquet')) for k in ['actions','rights']];frames=[f for f in frames if not f.empty];flows=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
        if not flows.empty:
            for key in ['cash_delta','inventory_delta']:
                if key not in flows:flows[key]=0
                flows[key]=flows[key].fillna(0)
        errors=reconcile(n,pos,fills,claims,flows,sleeves);stat=metrics(n.nav,n.trade_date)
        for key,value in stat.items():require(value is not None and abs(value-r['result'][key])<1e-9,'Fresh metric mismatch '+key)
        require(n.nav.iloc[0]==1e8 and n.holdings.iloc[0]==0 and n.overnight_pnl.iloc[0]==0,'Inception must start with cash')
        require(pd.to_datetime(fills.trade_date).min()>pd.to_datetime(n.trade_date).min(),'First signal traded before next session')
        aggregate=fills.groupby(['trade_date','security_id']).agg(q=('shares','sum'),v=('window_volume','first'));require((aggregate.q<=np.floor(.05*aggregate.v)).all(),'Window participation exceeded')
        if spec['direction']=='long':require(n.short_weight.eq(0).all() and n.borrow_fee.eq(0).all() and n.margin_deficit.le(.02).all(),'Unexpected long leverage or borrowing')
        detailed=final.audit(folder);require(detailed['receipt_sha256']==sha256(folder/'receipt.json'),'Dated audit receipt mismatch')
        # Compare only after fresh calculation and independent accounting checks.
        prior=pd.read_parquet(original()/'accounts'/spec['id']/'nav.parquet');require(n.trade_date.equals(prior.trade_date),'Historical replay dates differ')
        columns=['nav','cash','return','fees','slippage','borrow_fee','overnight_pnl','intraday_pnl','corporate_action_pnl','margin_deficit']
        if (B/'active_snapshot.json').exists():
            require(json.loads((B/'legacy_rule_reproduction/account_acceptance.json').read_text())['status']=='PASS','Original reproduction reference unaccepted')
            replay_error=float(np.max(abs(n[columns].to_numpy()-prior[columns].to_numpy())))
            before=pd.to_datetime(n.trade_date)<pd.Timestamp('2026-07-06')
            close(n.loc[before,columns].to_numpy(),prior.loc[before,columns].to_numpy(),'No change before dated rule became effective',1e-5)
        else:replay_error=close(n[columns].to_numpy(),prior[columns].to_numpy(),'Frozen historical replay',1e-5)
        rows.append(dict(id=spec['id'],status='PASS',days=len(n),fills=len(fills),positions=len(pos),errors=errors,metrics=stat,max_historical_replay_difference=replay_error,
            dated_accounting=detailed,receipt_sha256=sha256(folder/'receipt.json'),accounting_audit_sha256=sha256(folder/'physical_accounting_acceptance.json'),
            conditional_short=spec['direction']!='long',production_approved=False))
    save(B/'account_acceptance.json',dict(status='PASS',accounts=4,results=rows,snapshot=str(active_snapshot().relative_to(ROOT)),dated_rules_applied=(B/'active_snapshot.json').exists(),all_freshly_computed=True,old_accounts_overwritten=False,models_retrained=0,no_retuning=True,source_sha256=sha256(__file__)))
    print('Four fresh final accounts passed independent accounting and historical reproduction.',flush=True)


if __name__=='__main__':main()
