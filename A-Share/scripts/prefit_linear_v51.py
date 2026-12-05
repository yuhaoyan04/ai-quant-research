"""Fill the already-registered cheap fits without waiting behind tree jobs.

Work newest to oldest, ahead of the original chronological queue. Existing
receipts are reused. This changes scheduling only, not fit masks or parameters.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import research_end_to_end_v51 as study


if __name__=="__main__":
    study.register()
    study.context()
    names={"ols","ridge","lasso","elasticnet",*study.CFG["factor_baselines"]}
    jobs=sorted([t for t in study.tasks() if t[1] in names and not (study.P/"fits"/study.task_id(t)/"receipt.json").exists()],key=lambda t:(t[0],t[5]),reverse=True)
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(study.fit_one,jobs))
