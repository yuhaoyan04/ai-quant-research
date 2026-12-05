"""Small declared depth sensitivity, not a hyperparameter search."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import pandas as pd
from quant_research.research_review import freeze_plan,digest
import research_end_to_end_v51 as study

BASE=study.tree_model
DEPTHS={"xgb_shallow":3,"xgb_deep":7,"rf_shallow":8,"rf_deep":16}


def factory(name):
    base=name.split("_")[0] if name in DEPTHS else name
    model=BASE(base)
    if name in DEPTHS:
        model.set_params(max_depth=DEPTHS[name])
    return model


def run():
    study.register()
    study.context()
    jobs=[(label,model,"rank","median","2010-01-01","2020-01-01","2025-01-01","depth") for label in study.CFG["labels"] for model in DEPTHS]
    freeze_plan(study.P/"depth_plan.json",dict(tasks=jobs,depths=DEPTHS,primary_comparison="2020 fixed cut only, same all remaining settings; no per-period best-depth selection",source_sha256=digest(__file__),holdout_accessed=False))
    study.tree_model=factory
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("fork")) as pool:
        rows=list(pool.map(study.fit_one,jobs))
    pd.DataFrame(rows).to_csv(study.P/"depth_model_results.csv",index=False)


if __name__=="__main__":
    run()
