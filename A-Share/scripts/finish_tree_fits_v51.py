"""Schedule unstarted registered tree fits ahead of the legacy failed queue.

An existing unfinished directory is owned by its original worker and is left
alone. No parameters or experiment identifiers change.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from quant_research.research_review import freeze_plan
import research_end_to_end_v51 as study


if __name__=="__main__":
    study.register()
    study.context()
    path=study.P/"supplemental_worker_plan.json"
    if path.exists():
        jobs=[tuple(x) for x in json.loads(path.read_text())["tasks"]]
    else:
        jobs=[t for t in study.tasks() if t[-1]!="adaptive" and t[1] in ["xgb","gbdt","catboost","rf","extratrees"] and not (study.P/"fits"/study.task_id(t)).exists()]
        freeze_plan(path,dict(tasks=jobs,reason="Only scheduling: other unstarted fits need not wait for the original L1 exception and long RF workers",holdout_accessed=False))
    with ProcessPoolExecutor(max_workers=16,mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(study.fit_one,jobs))
