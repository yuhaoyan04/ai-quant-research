"""One pool for the complete fixed matrix; CPU scheduling is not a new model."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import pandas as pd
import research_end_to_end_v51 as study
from sensitivity_end_to_end_v51 import factory, DEPTHS
from quant_research.research_review import freeze_plan, digest
from fit_rich_factor_study import write_json


def run():
    study.register()
    study.context()
    depth = [
        (l, m, "rank", "median", "2010-01-01", "2020-01-01", "2025-01-01", "depth")
        for l in study.CFG["labels"]
        for m in DEPTHS
    ]
    freeze_plan(
        study.P / "depth_plan.json",
        dict(
            tasks=depth,
            depths=DEPTHS,
            primary_comparison="2020 fixed cut only, all other settings paired",
            source_sha256=digest(__file__),
            holdout_accessed=False,
        ),
    )
    cheap = {"ols", "ridge", "lasso", "elasticnet", *study.CFG["factor_baselines"]}
    jobs = study.tasks() + depth
    jobs.sort(key=lambda t: (t[1] not in cheap, t[-1] == "adaptive"))
    study.tree_model = factory
    with ProcessPoolExecutor(
        max_workers=36, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        result = list(pool.map(study.fit_one, jobs))
    frame = pd.DataFrame(result)
    frame.loc[frame.group.eq("adaptive")].to_csv(
        study.P / "adaptive_model_results.csv", index=False
    )
    frame.loc[~frame.group.isin(["adaptive", "depth"])].to_csv(
        study.P / "core_model_results.csv", index=False
    )
    frame.loc[frame.group.eq("depth")].to_csv(
        study.P / "depth_model_results.csv", index=False
    )
    write_json(
        study.P / "model_matrix_complete.json",
        dict(
            fits=len(result),
            expected=len(jobs),
            holdout_accessed=False,
            source_sha256=digest(__file__),
        ),
    )


if __name__ == "__main__":
    run()
