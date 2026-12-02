"""Explicit historical execution diagnostics; primary strategy modules stay unchanged."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import multiprocessing
from pathlib import Path
import yaml
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import (
    freeze_plan,
    digest,
    checked_file,
    verify_cached_bundle,
)
from quant_research.intraday_backtest import Bar
from fit_rich_factor_study import write_json
from research_invested_budget_v39 import certificates, load
from execution_counterfactual_v42 import CounterfactualReplay
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/execution_counterfactual_v42.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
PARENT = ROOT / "data/processed/a_share_persistent_targets_v41"
STAGED = ROOT / "data/processed/a_share_invested_budget_v39"
BASE_RUN_ONE = replay.run_one
BASE_OBSERVED_BAR = replay.observed_bar
ACTIVE_STRATEGY = None


def diagnostic_run_one(strategy):
    global ACTIVE_STRATEGY
    ACTIVE_STRATEGY = strategy
    return BASE_RUN_ONE(strategy)


def diagnostic_factory(settings, **kwargs):
    mode = ACTIVE_STRATEGY.split("__", 1)[1]
    return CounterfactualReplay(
        settings,
        mode=mode,
        diagnostic_path=replay.CONTEXT["output"]
        / ACTIVE_STRATEGY
        / "diagnostic_executions.parquet",
        last_day=replay.CONTEXT["sessions"][-1],
        **kwargs,
    )


def diagnostic_observed_bar(row, previous, until, **kwargs):
    original = BASE_OBSERVED_BAR(row, previous, until, **kwargs)
    if original is not None or row is None:
        return original
    quote = replay.reference(row)
    if quote is None:
        return None
    price = float(quote[0])
    # This is an INVALID zero-volume observation, not fabricated historical volume.
    # Only explicitly ideal scenarios can fill at its known pretrade reference.
    return Bar(
        row.security_id,
        row.instrument_id,
        datetime.combine(row.trade_date, until),
        0,
        0.0,
        price,
        price,
        False,
        False,
        None,
        None,
        kwargs.get("halted", False),
        bool(pd.notna(row.is_st) and row.is_st == 1),
    )


def one(year):
    label = "continuous" if year is None else f"fold_{year}"
    parent = PARENT / label / "backtest"
    staged = STAGED / label
    out = P / label / "backtest"
    if (out / "runs/manifest.json").exists():
        verify_cached_bundle(out / "runs", load(out / "runs/manifest.json"))
        return
    original = yaml.safe_load((parent / "policies.yaml").read_text())
    policies = {}
    profiles = {}
    rows = []
    for model in CFG["models"]:
        for mode in CFG["variants"]:
            key = f"v42_{model}__{mode}"
            policies[key] = original[f"v41_{model}__persistent_target_sell_first"]
            profiles[key] = dict(mode="invested", model=model, cash_reserve=0.01)
            rows.append(dict(strategy=key, model=model, variant=mode))
    out.mkdir(parents=True, exist_ok=True)
    (out / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    pd.DataFrame(rows).to_csv(out / "design.csv", index=False)
    write_json(
        out / "allocator.json",
        dict(
            adapter_type="invested_v39",
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            profiles=profiles,
            certificates=certificates(),
        ),
    )
    cfg = yaml.safe_load((parent / "replay.yaml").read_text())
    cfg["fold"] = "execution_diagnostic_" + str(year)
    (out / "replay.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    # Scoped to this dedicated process/entry. Never persist a modified primary engine.
    replay.Replay = diagnostic_factory
    replay.run_one = diagnostic_run_one
    replay.observed_bar = diagnostic_observed_bar
    print("Execution-only counterfactual", label, flush=True)
    replay.run(
        staged / "market",
        out / "runs",
        2,
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=ROOT
        / (
            "data/processed/a_share_framework_review_v35/controller"
            if year is None
            else f"data/processed/a_share_final_multifold_v32/fold_{year}/controller"
        ),
        replay_config=out / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
        portfolio_inputs=ROOT
        / (
            "data/processed/a_share_framework_review_v35/inputs"
            if year is None
            else f"data/processed/a_share_portfolio_execution_v34/fold_{year}/inputs"
        ),
        allocation_bundle=out / "allocator.json",
    )
    receipt = load(out / "runs/manifest.json")
    receipt["execution_diagnostic"] = dict(
        mode="per_strategy_suffix",
        adapter_sha256=digest(ROOT / "scripts/execution_counterfactual_v42.py"),
        entry_sha256=digest(Path(__file__)),
        protocol_sha256=digest(CONFIG),
        synthetic_market_volume_used=False,
        primary_engine_modified=False,
    )
    write_json(out / "runs/manifest.json", receipt)


def run():
    require_sealed_research_policy(CFG)
    files = [
        CONFIG,
        Path(__file__),
        ROOT / "scripts/execution_counterfactual_v42.py",
        ROOT / "scripts/run_close1d_research_replay.py",
        PARENT / "audit.json",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(f.relative_to(ROOT)): digest(f) for f in files},
            holdout_accessed=False,
        ),
    )
    for f in files:
        if f.suffix in [".py", ".yaml"]:
            target = P / "executed_sources" / f.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(f.read_bytes())
            checked_file(target, digest(f))
    one(None)
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, CFG["folds"]))


if __name__ == "__main__":
    run()
