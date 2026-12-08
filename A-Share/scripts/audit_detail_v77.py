"""Secondary dated-entitlement audit, with all legacy assertions made explicit.

The independent vector audit covers all accounts. This secondary implementation
rechecks record ownership, pay/listing dates, rights, exchange and borrow flows.
Its only output writer is redirected outside historical account directories.
"""
import ast,json,multiprocessing,types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from audit_remaining_v77 import B,save,inventory

MODULE=None


class ExplicitAssertions(ast.NodeTransformer):
    def visit_Assert(self,node):
        message=node.msg or ast.Constant(f'Legacy entitlement invariant at line {node.lineno}')
        return ast.copy_location(ast.If(test=ast.UnaryOp(op=ast.Not(),operand=node.test),body=[ast.Raise(exc=ast.Call(func=ast.Name(id='ValueError',ctx=ast.Load()),args=[ast.Call(func=ast.Name(id='str',ctx=ast.Load()),args=[message],keywords=[])],keywords=[]),cause=None)],orelse=[]),node)


def module():
    global MODULE
    if MODULE is not None:return MODULE
    source=ROOT/'scripts/audit_strategy_account_v63.py';tree=ExplicitAssertions().visit(ast.parse(source.read_text()));ast.fix_missing_locations(tree)
    m=types.ModuleType('dated_account_reference_v77');m.__file__=str(source);exec(compile(tree,str(source),'exec',optimize=0),m.__dict__)
    m.write_json=lambda *args,**kwargs:None
    m.load_raw_context();MODULE=m;return m


def one(name):
    try:
        result=module().audit((ROOT/name).parent);out=dict(status='PASS',path=name,result=result,source_sha256=sha256(__file__),legacy_source_sha256=sha256(ROOT/'scripts/audit_strategy_account_v63.py'),historical_account_written=False)
    except Exception as exc:
        import traceback
        out=dict(status='FAIL',path=name,error=str(exc),traceback=traceback.format_exc())
    import hashlib
    save(B/'detail'/(hashlib.sha256(name.encode()).hexdigest()[:20]+'.json'),out);return out


def main():
    plan=inventory();active=Path(json.loads((ROOT/'data/processed/a_share_account_risk_v74/active_snapshot.json').read_text())['path'])
    selected=[n for n in plan['accounts'] if str((ROOT/n).parent.parent.parent)==str(active) and json.loads((ROOT/n).read_text())['spec'].get('variant')=='control']
    # Include ten fixed conditional-short accounts and richest event-type cases.
    candidates=[]
    for n in plan['accounts']:
        if '/a_share_strategy_v65/' in n:
            s=json.loads((ROOT/n).read_text())['spec']
            if s.get('variant')=='lowbeta_minvar':selected.append(n)
        r=json.loads((ROOT/n).read_text());folder=(ROOT/n).parent
        a=folder/'physical_accounting_acceptance.json'
        if a.exists():
            z=json.loads(a.read_text());candidates.append((int(z.get('rights_subscriptions_checked',0))+int(z.get('share_exchanges_checked',0)),n))
    selected=sorted(set(selected+[n for score,n in sorted(candidates,reverse=True)[:6] if score>0]))
    require(len(selected)>=10,'Current control accounts missing')
    save(B/'detail_plan.json',dict(accounts=selected,assertions_explicit=True,reference_source_sha256=sha256(ROOT/'scripts/audit_strategy_account_v63.py'),output_redirection=True))
    module()
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:result=list(pool.map(one,selected))
    failed=[r for r in result if r['status']!='PASS'];save(B/'detail_acceptance.json',dict(status='FAIL' if failed else 'PASS',accounts=len(result),failures=failed,historical_files_overwritten=0,reference_checks_explicit_under_optimization=True))
    require(not failed,'Dated entitlement audit failures '+str(len(failed)));print('Dated entitlements detailed PASS',len(result),flush=True)


if __name__=='__main__':main()
