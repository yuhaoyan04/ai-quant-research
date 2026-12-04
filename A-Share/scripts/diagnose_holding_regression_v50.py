"""Paired attribution of the v49 regression; never change frozen v49 inputs.

Restore the historical net-target portfolio protocol on the corrected market,
then change forecasts or the rank buffer one at a time on that common engine.
The fixed-cohort v49 account remains a distinct execution protocol, not a
single-variable data-repair control.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import digest, freeze_plan
from quant_research.listing_status import ListingRestrictions
from direction_account_v44 import DirectionAccount
from fit_rich_factor_study import write_json
import research_direction_execution_v44 as old
import replay_audited_models_v48 as audited

P = ROOT / "data/processed/a_share_holding_regression_v50"
DATA = ROOT / "data/processed/a_share_audited_research_v49"
OLD_SCORES = ROOT / "data/processed/a_share_advanced_pipeline_v37/continuous/scores"
CTX = {}
BASE_CHOOSE = old.choose


class EvidenceGatedAccount(DirectionAccount):
    def apply_action(self, sid, posted):
        if sid not in CTX["approved"].get(self.day, set()):
            return
        super().apply_action(sid, posted)


class CurrentLaggedRisk:
    def at(self, signal, names):
        day = CTX["next_day"][signal]
        rows = CTX["market"][day]
        return dict(
            source_date=np.datetime64(signal),
            sigma=np.array([rows[s].sigma for s in names]),
            adv=np.array([rows[s].adv for s in names]),
        )


def setup():
    audited.P = DATA
    audited.M = DATA / "models"
    policy = dict(research_end_exclusive="2025-01-01", holdout_accessed=False)
    require_sealed_research_policy(policy)
    release = json.loads((DATA / "release.json").read_text())
    assert release["status"] == "FROZEN_FOR_RESEARCH"
    score_meta = json.loads((OLD_SCORES / "manifest.json").read_text())
    assert not score_meta.get("holdout_accessed", False)
    source = OLD_SCORES / score_meta["scores"]["path"]
    assert digest(source) == score_meta["scores"]["sha256"]
    P.mkdir(parents=True, exist_ok=True)
    freeze_plan(
        P / "plan.json",
        dict(
            **policy,
            source_release_sha256=digest(DATA / "release.json"),
            old_scores_sha256=digest(source),
            variants=[
                "old_forecast_buffer400",
                "new_forecast_buffer400",
                "new_forecast_top200",
            ],
            models=["ridge", "xgb"],
            fixed_cohort_reference="v49 frozen accounts only; a different portfolio protocol",
            constraints="Same corrected market, evidence-gated actions, known adverse-state exclusions, 5 percent actual window capacity, fees, impact, T+1 and real cash. Legacy protocol retains its known 14:45 planning and 1 percent order-price protection.",
            inference="Historical paired diagnosis after observing v49, not independent validation or hyperparameter search"
        ),
    )
    audited.load_context()
    ctx = audited.CONTEXT
    days, keys = ctx["days"], ctx["keys"]
    dates = ctx["dates"]
    legacy = pd.read_parquet(
        source,
        columns=[
            "trade_date",
            "available_date",
            "security_id",
            "ridge_score",
            "xgb_score",
        ],
        filters=[
            ("trade_date", "<", pd.Timestamp("2025-01-01")),
            ("available_date", "<", pd.Timestamp("2025-01-01")),
        ],
    )
    legacy.trade_date = pd.to_datetime(legacy.trade_date).dt.date
    by_day = {
        d: g.set_index("security_id")
        for d, g in legacy.groupby("trade_date", sort=False)
    }
    rankings = {"old": {}, "new": {}}
    common_rows = 0
    for previous, day in zip(days[:-1], days[1:]):
        left, right = np.searchsorted(
            dates,
            [np.datetime64(previous), np.datetime64(previous) + np.timedelta64(1, "D")],
        )
        first = ctx["manifest"]["folds"][str(previous.year)]["first"]
        names = keys.security_id.iloc[left:right].to_numpy()
        prior = by_day[previous]
        common = np.array([sid in prior.index for sid in names])
        names = names[common]
        common_rows += len(names)
        for version in ["old", "new"]:
            ranking = {}
            for model in ["ridge", "xgb"]:
                val = (
                    prior.loc[names, model + "_score"].to_numpy()
                    if version == "old"
                    else ctx["predictions"][previous.year, model][
                        left - first : right - first
                    ][common]
                )
                order = np.lexsort((names, -val))
                ranking[model] = list(zip(names[order], val[order]))
            rankings[version][day] = (previous, ranking)
    restrictions = {}
    market = {}
    for day in days:
        restrictions[day] = ListingRestrictions(
            frozenset(s for s, q in ctx["quotes"][day].items() if q.no_buy),
            frozenset(s for s, q in ctx["quotes"][day].items() if q.delisted),
        )
        market[day] = {
            sid: (row._replace(prefix_zero=False) if pd.isna(row.prefix_zero) else row)
            for sid, row in ctx["markets"][day].items()
        }
    CTX.update(
        market=market,
        next_day=dict(zip(days[:-1], days[1:])),
        approved={
            d: {a.security_id for a in actions} for d, actions in ctx["actions"].items()
        },
        rankings=rankings,
    )
    old.CONTEXT.update(
        label="v50 corrected-market matched diagnosis",
        out=P / "accounts",
        sessions=days,
        market=market,
        restrictions=restrictions,
        ordinals={d: i for i, d in enumerate(days)},
        risk=CurrentLaggedRisk(),
    )
    input_receipt = dict(
        source_release_sha256=digest(DATA / "release.json"),
        common_security_signals=common_rows,
        market_sha256=digest(DATA / "market.parquet"),
        model_inputs_sha256=digest(DATA / "models/inputs/manifest.json"),
        holdout_accessed=False,
        source_sha256=digest(Path(__file__)),
    )
    if (P / "inputs.json").exists():
        previous = json.loads((P / "inputs.json").read_text())
        assert all(
            previous[k] == v for k, v in input_receipt.items() if k != "source_sha256"
        ), "Inputs changed; create a new experiment version"
    else:
        write_json(P / "inputs.json", input_receipt)


def one(task):
    model, variant = task
    old.DirectionAccount = EvidenceGatedAccount
    old.choose = BASE_CHOOSE
    old.CONTEXT["scores"] = CTX["rankings"][
        "old" if variant.startswith("old_") else "new"
    ]
    old.CFG["variants"] = {
        variant: dict(
            long=0.99,
            short=0.0,
            execution="strict",
            direction="long",
            borrow_rate=0.0,
            margin=1.0,
            liquid_short=False,
        )
    }
    if variant.endswith("top200"):
        old.choose = lambda ranked, previous, count=200, keep=400: BASE_CHOOSE(
            ranked, previous, count=count, keep=count
        )
    return old.simulate((model, variant))


def run():
    setup()
    tasks = [
        (m, v)
        for m in ["ridge", "xgb"]
        for v in [
            "old_forecast_buffer400",
            "new_forecast_buffer400",
            "new_forecast_top200",
        ]
    ]
    with ProcessPoolExecutor(
        max_workers=6, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(one, tasks))
    pd.DataFrame(results).to_csv(P / "results.csv", index=False)


if __name__ == "__main__":
    run()
