"""One immutable market context; checkpointed replays as fits become ready."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import multiprocessing
import time
import pandas as pd
import research_end_to_end_v51 as fit
import replay_end_to_end_v51 as replay
from quant_research.research_review import freeze_plan, digest
from fit_rich_factor_study import write_json


def planned_specs():
    core = replay.fit_specs()
    depth = []
    for label in fit.CFG["labels"]:
        for model in ("xgb_shallow", "xgb_deep", "rf_shallow", "rf_deep"):
            t = (
                label,
                model,
                "rank",
                "median",
                "2010-01-01",
                "2020-01-01",
                "2025-01-01",
                "depth",
            )
            depth.append(
                dict(
                    id=fit.task_id(t),
                    fit_id=fit.task_id(t),
                    kind="fit",
                    label=label,
                    model=model,
                    x="rank",
                    y="median",
                    group="depth",
                    start="2020-01-01",
                    cut="2020-01-01",
                    weights="equal",
                    direction="long",
                    risk=0.0,
                )
            )
    adaptive = [
        dict(
            id=f"policy__{l}_{m}_{r}_{b}_fold{year}",
            kind="policy",
            label=l,
            model=m,
            regime=r,
            months=b,
            start=f"{year}-01-01",
            cut=f"{year}-01-01",
            weights="equal",
            direction="long",
            risk=0.0,
            group="training",
        )
        for l in fit.CFG["labels"]
        for m in fit.CFG["ablation_models"]
        for r in ("expanding", "rolling5", "rolling8")
        for b in (1, 3, 6)
        for year in fit.CFG["folds"]
    ]
    portfolio = []
    for t in fit.tasks():
        if t[-1] != "core" or t[1] not in fit.CFG["ablation_models"]:
            continue
        for weights in fit.CFG["portfolio"]["weights"]:
            for risk in (0.0, 0.65):
                portfolio.append(
                    dict(
                        id=f"portfolio__{fit.task_id(t)}__{weights}_{risk}_long",
                        fit_id=fit.task_id(t),
                        kind="fit",
                        label=t[0],
                        model=t[1],
                        x=t[2],
                        y=t[3],
                        group="portfolio",
                        start=t[5],
                        cut=t[5],
                        weights=weights,
                        direction="long",
                        risk=risk,
                    )
                )
    liquidity = []
    for t in fit.tasks():
        if t[-1] != "core" or t[1] not in fit.CFG["ablation_models"]:
            continue
        for floor in (20000000.0, 50000000.0, 100000000.0):
            liquidity.append(
                dict(
                    id=f"liquidity__{fit.task_id(t)}__{floor:g}",
                    fit_id=fit.task_id(t),
                    kind="fit",
                    label=t[0],
                    model=t[1],
                    x=t[2],
                    y=t[3],
                    group="liquidity",
                    start=t[5],
                    cut=t[5],
                    weights="equal",
                    direction="long",
                    risk=0.0,
                    adv_floor_cny=floor,
                )
            )
    return core + depth + adaptive + portfolio + liquidity


def ready(spec):
    if spec["kind"] == "fit":
        return (fit.P / "fits" / spec["fit_id"] / "receipt.json").exists()
    # A block policy needs only its block-boundary fits, not unrelated months.
    for day in pd.date_range(spec["start"], "2024-12-01", freq=f"{spec['months']}MS"):
        start = (
            pd.Timestamp("2010-01-01")
            if spec["regime"] == "expanding"
            else day - pd.DateOffset(years=5 if spec["regime"] == "rolling5" else 8)
        )
        span = 6 if day.month in (1, 7) else 3 if day.month in (4, 10) else 1
        end = min(day + pd.DateOffset(months=span), pd.Timestamp("2025-01-01"))
        task = (
            spec["label"],
            spec["model"],
            "rank",
            "median",
            str(start.date()),
            str(day.date()),
            str(end.date()),
            "adaptive",
        )
        if not (fit.P / "fits" / fit.task_id(task) / "receipt.json").exists():
            return False
    return True


def family(row):
    if row["kind"] == "policy":
        return f"policy:{row['regime']}:{row['months']}"
    floor = row.get("adv_floor_cny", 0.0)
    if pd.isna(floor):
        floor = 0.0
    return f"adv{floor:g}:fit:{row.get('x','rank')}:{row.get('y','median')}:{row.get('weights','equal')}:{row.get('risk',0.):g}"


def select_framework(frame):
    a = frame.loc[
        frame.model.isin(["ridge", "xgb"]) & frame.direction.eq("long")
    ].copy()
    a["family"] = [family(r) for r in a.to_dict("records")]
    # Base core and portfolio(equal,risk0) are identical protocols, not repeats.
    a = a.drop_duplicates(["family", "model", "label", "cut"])
    rows = []
    for name, g in a.groupby("family"):
        assert len(g) == 20, (name, len(g))
        score = float(g.sharpe.median() + 0.25 * g.sharpe.min())
        rows.append(
            dict(
                family=name,
                score=score,
                median_sharpe=float(g.sharpe.median()),
                worst_sharpe=float(g.sharpe.min()),
                mean_gross=float(g.mean_gross.mean()),
                annual_turnover=float(g.annual_turnover.median()),
            )
        )
    table = pd.DataFrame(rows).sort_values(
        ["score", "annual_turnover"], ascending=[False, True]
    )
    allowed = table.loc[table.mean_gross.ge(0.7)]
    if allowed.empty:
        raise RuntimeError(
            "No framework meets the declared invested-capital floor; do not select a cash strategy"
        )
    selected = allowed.iloc[0].family
    table.to_csv(fit.P / "framework_selection.csv", index=False)
    return selected, a.loc[a.family.eq(selected)]


def execute(specs, pool):
    pending = list(specs)
    running = {}
    result = []
    while pending or running:
        slots = pool._max_workers - len(running)
        for spec in list(pending):
            if slots <= 0:
                break
            if ready(spec):
                running[pool.submit(replay.simulate, spec)] = spec
                pending.remove(spec)
                slots -= 1
        if running:
            done, _ = wait(running, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                spec = running.pop(future)
                try:
                    result.append(future.result())
                except Exception:
                    print("Replay failed", spec["id"], flush=True)
                    raise
        elif pending:
            time.sleep(10)
    return result


def run(workers=32):
    fit.register()
    specs = planned_specs()
    freeze_plan(
        fit.P / "paired_replay_plan.json",
        dict(
            specs=specs,
            holdout_accessed=False,
            selection="Ridge/XGB, both labels, five cuts: maximize median Sharpe + 0.25*minimum Sharpe; mean exposure >=0.70; lower turnover breaks exact ties",
            scope="Module comparisons, not every Cartesian interaction. Direction held fixed long during framework choice",
            source_sha256=digest(__file__),
        ),
    )
    replay.setup()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        result = execute(specs, pool)
        frame = pd.DataFrame(result)
        frame.to_csv(fit.P / "all_module_results.csv", index=False)
        selected, examples = select_framework(frame)
        final = []
        for row in examples.to_dict("records"):
            spec = {
                k: row[k]
                for k in [
                    "kind",
                    "label",
                    "model",
                    "start",
                    "cut",
                    "weights",
                    "direction",
                    "risk",
                    "group",
                ]
            }
            if spec["kind"] == "policy":
                spec.update(regime=row["regime"], months=int(row["months"]))
            else:
                spec.update(fit_id=row["fit_id"], x=row["x"], y=row["y"])
                if pd.notna(row.get("adv_floor_cny")):
                    spec["adv_floor_cny"] = float(row["adv_floor_cny"])
            for direction in ("long", "short", "long_short"):
                out = dict(
                    spec,
                    direction=direction,
                    group="final",
                    id=f"final__{row['label']}_{row['model']}_{row['cut']}_{direction}",
                )
                final.append(out)
                if row["label"] == "open5d":
                    final.append(
                        dict(
                            out,
                            opening_basis="first5m_vwap",
                            group="open_execution",
                            id=out["id"] + "__first5m",
                        )
                    )
        # Declare the execution sensitivity around exactly the same selected
        # forecasts. These are not extra model/hyperparameter searches.
        for row in [
            r
            for r in final
            if r["direction"] == "long"
            and r["cut"] == "2020-01-01"
            and r["group"] == "final"
        ]:
            for part in (0.025, 0.10):
                final.append(
                    dict(
                        row,
                        participation=part,
                        group="capacity",
                        id=row["id"] + f"__cap{part}",
                    )
                )
            for impact in (0.25, 1.0):
                final.append(
                    dict(
                        row,
                        impact_coefficient=impact,
                        group="impact",
                        id=row["id"] + f"__impact{impact}",
                    )
                )
        freeze_plan(
            fit.P / "final_replay_plan.json",
            dict(
                selected_framework=selected,
                specs=final,
                holdout_accessed=False,
                selection_basis="All module outcomes are research reuse, not independent validation",
            ),
        )
        results = execute(final, pool)
        pd.DataFrame(results).to_csv(fit.P / "final_results.csv", index=False)
    write_json(
        fit.P / "replays_complete.json",
        dict(
            module_accounts=len(result),
            final_accounts=len(results),
            selected_framework=selected,
            holdout_accessed=False,
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=32)
    run(a.parse_args().workers)
