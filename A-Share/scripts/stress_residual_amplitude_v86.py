"""Reuse exact unchanged pressure cases; execute new default/clock candidates only."""
import json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
import research_residual_amplitude_v86 as study

SCENARIOS={'impact_double':{'impact_coefficient':1.},'capacity_one_percent':{'participation':.01}}


def one(s):
    study.DAILY.clear();study.CANDIDATES.clear()
    r=study.BOOK.one(s);require(r['status']=='AUDITED','Retained stress failure '+str(r))
    from stress_execution_v82 import audit_case
    a=audit_case(s,study.BOOK.physical.P/'accounts'/s['id']);a.update(stress_role=s['stress_role'],variant=s['variant86']);return a


def checked_reuse(rows):
    from stress_execution_v82 import audit_case
    out=[]
    for a in rows:
        p=study.ROOT/a['receipt_path'];require(sha256(p)==a['receipt_sha256'],'Parent stress changed')
        out.append(audit_case(json.loads(p.read_text())['spec'],p.parent))
    return out


def main():
    b=study.B;selection=json.loads((b/'selection.json').read_text());selected=selection['selected']
    clock={l:(selection['clock_challengers'][l][0] if selection['clock_challengers'][l] else 'reference_full') for l in ['close5d','open5d']}
    parent=json.loads((study.PARENT/'stress_acceptance.json').read_text());require(parent['status']=='PASS','Parent pressures incomplete')
    freeze_plan(b/'stress_plan.json',dict(selected=selected,clock=clock,source_sha256=sha256(__file__),selection_sha256=sha256(b/'selection.json'),
        scenarios=SCENARIOS,primary_count=20,clock_count=20,unchanged_parent_sha256=sha256(study.PARENT/'stress_acceptance.json'),excluded_from_selection=True,holdout_accessed=False))
    primary=checked_reuse(parent['rows']) if selected=='control' else []
    clock_rows=[];new_roles=[]
    if selected!='control':new_roles.append(('default',None,selected))
    for label,variant in clock.items():
        if variant==parent['clock'][label]:clock_rows+=checked_reuse([a for a in parent['clock_rows'] if a['label']==label])
        else:new_roles.append(('clock',label,variant))
    specs=[];study.PLAN=json.loads((b/'plan.json').read_text())
    for role,label,variant in new_roles:
        for s in study.PLAN['specs']:
            if s['variant86']!=variant or (label is not None and s['label']!=label):continue
            for name,overrides in SCENARIOS.items():specs.append(dict(s,**overrides,stress_role=role,id=s['id']+'__'+role+'__'+name,execution_scenario=name))
    freeze_plan(b/'execution_stress/resolved_plan.json',dict(specs=specs,reused=40-len(specs)))
    if specs:
        study.setup();base=study.BOOK.physical.P;dest=b/'execution_stress/physical';(dest/'inputs').mkdir(parents=True,exist_ok=True)
        for p in (base/'inputs').iterdir():
            if p.is_file() and not (dest/'inputs'/p.name).exists():shutil.copyfile(p,dest/'inputs'/p.name)
        if not (dest/'parent_snapshot.json').exists():shutil.copyfile(base/'snapshot.json',dest/'parent_snapshot.json')
        freeze_plan(dest/'snapshot.json',dict(parent_snapshot_path=str((base/'snapshot.json').relative_to(study.ROOT)),parent_snapshot_archive='parent_snapshot.json',
            parent_snapshot_sha256=sha256(base/'snapshot.json'),stress_plan_sha256=sha256(b/'stress_plan.json'),implementation_sha256={str(Path(__file__).relative_to(study.ROOT)):sha256(__file__)},holdout_accessed=False))
        study.BOOK.physical.P=dest
        with ProcessPoolExecutor(max_workers=20,mp_context=multiprocessing.get_context('fork')) as pool:
            for f in as_completed([pool.submit(one,s) for s in specs]):
                a=f.result();(primary if a['stress_role']=='default' else clock_rows).append(a);print('New pressure audited',a['id'],flush=True)
    require(len(primary)==len(clock_rows)==20,'Incomplete pressures')
    study.save(b/'stress_acceptance.json',dict(status='PASS',checked=40,new_accounts=len(specs),selected=selected,clock=clock,rows=primary,clock_rows=clock_rows,holdout_accessed=False))


if __name__=='__main__':main()
