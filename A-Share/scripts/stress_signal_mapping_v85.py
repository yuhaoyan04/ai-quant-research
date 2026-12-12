"""Fixed default and per-clock challenger stress; no promotion based on pressure outcomes."""
import json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
import research_signal_mapping_v85 as study

SCENARIOS={'impact_double':{'impact_coefficient':1.},'capacity_one_percent':{'participation':.01}}


def one(s):
    study.DAILY.clear();study.CANDIDATES.clear()
    r=study.BOOK.one(s);require(r['status']=='AUDITED','Retained stress failure '+str(r))
    from stress_execution_v82 import audit_case
    a=audit_case(s,study.BOOK.physical.P/'accounts'/s['id']);a['stress_role']=s['stress_role'];a['variant']=s['variant85'];return a


def main():
    b=study.B;selection=json.loads((b/'selection.json').read_text());selected=selection['selected']
    clock={l:(selection['clock_challengers'][l][0] if selection['clock_challengers'][l] else 'reference_full') for l in ['close5d','open5d']}
    freeze_plan(b/'stress_plan.json',dict(selected=selected,clock=clock,source_sha256=sha256(__file__),selection_sha256=sha256(b/'selection.json'),
        scenarios=SCENARIOS,primary_count=20,clock_count=20,excluded_from_selection=True,holdout_accessed=False))
    primary=[]
    if selected=='control':
        from stress_execution_v82 import audit_case
        for a in json.loads((study.PARENT/'stress_acceptance.json').read_text())['rows']:
            p=study.ROOT/a['receipt_path'];require(sha256(p)==a['receipt_sha256'],'Parent stress changed')
            primary.append(audit_case(json.loads(p.read_text())['spec'],p.parent))
    study.PLAN=json.loads((b/'plan.json').read_text());study.setup();parent=study.BOOK.physical.P;dest=b/'execution_stress/physical';(dest/'inputs').mkdir(parents=True,exist_ok=True)
    for p in (parent/'inputs').iterdir():
        if p.is_file() and not (dest/'inputs'/p.name).exists():shutil.copyfile(p,dest/'inputs'/p.name)
    if not (dest/'parent_snapshot.json').exists():shutil.copyfile(parent/'snapshot.json',dest/'parent_snapshot.json')
    freeze_plan(dest/'snapshot.json',dict(parent_snapshot_path=str((parent/'snapshot.json').relative_to(study.ROOT)),parent_snapshot_archive='parent_snapshot.json',
        parent_snapshot_sha256=sha256(parent/'snapshot.json'),stress_plan_sha256=sha256(b/'stress_plan.json'),implementation_sha256={str(Path(__file__).relative_to(study.ROOT)):sha256(__file__)},holdout_accessed=False))
    study.BOOK.physical.P=dest;specs=[]
    for role in ['default','clock']:
        if role=='default' and selected=='control':continue
        for s in study.PLAN['specs']:
            if s['variant85']!=(selected if role=='default' else clock[s['label']]):continue
            for name,overrides in SCENARIOS.items():specs.append(dict(s,**overrides,stress_role=role,id=s['id']+'__'+role+'__'+name,execution_scenario=name))
    freeze_plan(b/'execution_stress/resolved_plan.json',dict(specs=specs));rows=[]
    with ProcessPoolExecutor(max_workers=20,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,s) for s in specs]):rows.append(f.result());print('Stress audited',len(rows),'/',len(specs),flush=True)
    primary += [a for a in rows if a['stress_role']=='default'];clock_rows=[a for a in rows if a['stress_role']=='clock']
    require(len(primary)==len(clock_rows)==20,'Incomplete default/clock stress inventory')
    study.save(b/'stress_acceptance.json',dict(status='PASS',checked=40,selected=selected,clock=clock,rows=primary,clock_rows=clock_rows,holdout_accessed=False))


if __name__=='__main__':main()
