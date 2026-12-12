"""Selected strategy stress, excluded from the registered V84 promotion gate."""
import json,multiprocessing,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
import replay_alignment_v84 as replay
from train_alignment_v84 import B,PARENT,ROOT,save

SCENARIOS={'impact_double':{'impact_coefficient':1.},'capacity_one_percent':{'participation':.01}}


def one(s):
    from stress_execution_v82 import audit_case
    r=replay.BOOK.one(s);require(r['status']=='AUDITED','Stress case failed '+str(r))
    return audit_case(s,replay.BOOK.physical.P/'accounts'/s['id'])


def main():
    selected=json.loads((B/'selection.json').read_text())['selected']
    freeze_plan(B/'stress_plan.json',dict(selected=selected,selection_sha256=sha256(B/'selection.json'),
        source_sha256=sha256(__file__),scenarios=SCENARIOS,excluded_from_selection=True,holdout_accessed=False))
    if selected=='control':
        from stress_execution_v82 import audit_case
        prior=json.loads((PARENT/'stress_acceptance.json').read_text());require(prior['status']=='PASS','Parent stress missing');rows=[]
        for a in prior['rows']:
            p=ROOT/a['receipt_path'];require(sha256(p)==a['receipt_sha256'],'Parent stress changed')
            rows.append(audit_case(json.loads(p.read_text())['spec'],p.parent))
    else:
        replay.setup();parent=replay.BOOK.physical.P;dest=B/'execution_stress/physical';(dest/'inputs').mkdir(parents=True,exist_ok=True)
        for p in (parent/'inputs').iterdir():
            if p.is_file() and not (dest/'inputs'/p.name).exists():shutil.copyfile(p,dest/'inputs'/p.name)
        if not (dest/'parent_snapshot.json').exists():shutil.copyfile(parent/'snapshot.json',dest/'parent_snapshot.json')
        freeze_plan(dest/'snapshot.json',dict(parent_snapshot_path=str((parent/'snapshot.json').relative_to(ROOT)),parent_snapshot_archive='parent_snapshot.json',
            parent_snapshot_sha256=sha256(parent/'snapshot.json'),stress_plan_sha256=sha256(B/'stress_plan.json'),
            implementation_sha256={str(Path(__file__).relative_to(ROOT)):sha256(__file__)},holdout_accessed=False))
        replay.BOOK.physical.P=dest
        specs=[dict(s,**overrides,id=s['id']+'__stress__'+name,execution_scenario=name) for s in json.loads((B/'plan.json').read_text())['specs'] if s['variant84']==selected for name,overrides in SCENARIOS.items()]
        freeze_plan(B/'execution_stress/resolved_plan.json',dict(specs=specs));rows=[]
        with ProcessPoolExecutor(max_workers=20,mp_context=multiprocessing.get_context('fork')) as pool:
            for f in as_completed([pool.submit(one,s) for s in specs]):rows.append(f.result());print('Stress audited',len(rows),flush=True)
    require(len(rows)==20,'Incomplete stress inventory')
    save(B/'stress_acceptance.json',dict(status='PASS',checked=20,selected=selected,rows=rows,holdout_accessed=False))


if __name__=='__main__':main()
