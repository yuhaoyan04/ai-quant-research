"""Reproduce the existing net-target strategy across all frozen v49 model cuts.

This restores an existing protocol; no new factor/model/portfolio search.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
import numpy as np
import pandas as pd
from quant_research.research_review import freeze_plan, digest
from fit_rich_factor_study import write_json
import diagnose_holding_regression_v50 as diagnosis
import research_direction_execution_v44 as old
import replay_audited_models_v48 as audited

P = diagnosis.P
CHOOSE = old.choose


def one(task):
    fold, model = task
    ctx = audited.CONTEXT
    days = [d for d in ctx["days"] if d.year >= (fold or 2020)]
    scores = {}
    dates = ctx["dates"]
    keys = ctx["keys"]
    for previous, day in zip(days[:-1], days[1:]):
        year = fold or previous.year
        left, right = np.searchsorted(
            dates,
            [np.datetime64(previous), np.datetime64(previous) + np.timedelta64(1, "D")],
        )
        first = ctx["manifest"]["folds"][str(year)]["first"]
        val = ctx["predictions"][year, model][left - first : right - first]
        names = keys.security_id.iloc[left:right].to_numpy()
        order = np.lexsort((names, -val))
        scores[day] = (previous, {model: list(zip(names[order], val[order]))})
    label = "continuous" if fold is None else f"fold_{fold}"
    old.CONTEXT.update(
        sessions=days,
        scores=scores,
        out=P / "replication" / label,
        label="restored net-target " + label,
    )
    old.DirectionAccount = diagnosis.EvidenceGatedAccount
    old.choose = CHOOSE
    old.CFG["variants"] = {
        "buffer_reference": dict(
            long=0.99,
            short=0.0,
            execution="strict",
            direction="long",
            borrow_rate=0.0,
            margin=1.0,
            liquid_short=False,
        )
    }
    result = old.simulate((model, "buffer_reference"))
    return dict(fold=label, **result)


def run():
    freeze_plan(
        P / "replication_plan.json",
        dict(
            source_release_sha256=digest(diagnosis.DATA / "release.json"),
            folds=[2020, 2021, 2022, 2023, 2024],
            continuous=True,
            models=["ridge", "xgb"],
            holdout_accessed=False,
            protocol="Restore original five-sleeve net targets, top200/retain400, ten percent resize buffer, persistent remaining target until sleeve refresh; same v49 forecasts, corrected market and actual constraints. No model fitting or parameter selection.",
        ),
    )
    diagnosis.setup()
    tasks = [
        (year, model)
        for year in [None, 2020, 2021, 2022, 2023, 2024]
        for model in ["ridge", "xgb"]
    ]
    with ProcessPoolExecutor(
        max_workers=6, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(one, tasks))
    pd.DataFrame(results).to_csv(P / "replication_results.csv", index=False)


if __name__ == "__main__":
    run()
