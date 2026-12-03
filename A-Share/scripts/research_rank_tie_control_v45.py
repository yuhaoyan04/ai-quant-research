"""Fix only economic-membership vacancy tie order; all return/cost arithmetic unchanged."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import yaml
from quant_research.research_review import (
    digest,
    freeze_plan,
    checked_file,
    verify_cached_bundle,
)
from quant_research.research_boundary import require_sealed_research_policy
from fit_rich_factor_study import write_json
import research_portfolio_decisions_v45 as study
import plan_portfolio_v45 as planner
from portfolio_policy_v45 import economic_members as original_members

CONFIG = study.ROOT / "config/portfolio_rank_tie_control_v45.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = study.ROOT / CFG["output"]


def ranked_tie_members(names, old_names, *args, **kwargs):
    # The original algorithm uses names as its secondary sort key. Decorating
    # names with their already-known model order changes only equal-mu vacancy
    # ties; labels are decoded before any position or actual order is created.
    mapping = {sid: (i, sid) for i, sid in enumerate(names)}
    chosen, count = original_members(
        list(mapping.values()),
        [mapping[s] for s in old_names if s in mapping],
        *args,
        **kwargs,
    )
    return [item[1] for item in chosen], count


def activate():
    study.CONFIG = CONFIG
    study.P = P
    study.CFG = {
        **CFG,
        "variants": {
            name: dict(
                **spec,
                long=0.99,
                short=0.0,
                execution="strict",
                strict=True,
                borrow_rate=0.0,
                margin=1.0,
                liquid_short=False,
                direction="long",
            )
            for name, spec in CFG["variants"].items()
        },
    }
    planner.economic_members = ranked_tie_members
    study.plan = planner.plan


def run():
    require_sealed_research_policy(CFG)
    parent_root = study.ROOT / "data/processed/a_share_portfolio_decisions_v45_final"
    source = parent_root / "inputs"
    target = P / "inputs"
    for path in source.rglob("*"):
        if path.is_file():
            dest = target / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(path, dest)
            checked_file(dest, digest(path))
    prior = parent_root / "registered_plan.json"
    parent = json.loads(prior.read_text())
    files = {study.ROOT / name: sha for name, sha in parent["sources"].items()}
    for file, sha in files.items():
        checked_file(file, sha)
    for path in [CONFIG, Path(__file__), prior]:
        files[path] = digest(path)
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(f.relative_to(study.ROOT)): sha for f, sha in files.items()},
            holdout_accessed=False,
        ),
    )
    for file, sha in files.items():
        if file.suffix in [".py", ".yaml"]:
            dest = P / "executed_sources" / file.relative_to(study.ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(file.read_bytes())
            checked_file(dest, sha)
    activate()
    with ProcessPoolExecutor(
        max_workers=6, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(study.one, [None, *CFG["folds"]]))
    write_json(
        P / "run_complete.json",
        dict(
            accounts=12,
            holdout_accessed=False,
            followup=True,
            only_economic_vacancy_tie_order_changed=True,
            files={
                label: digest(P / label / "receipt.json")
                for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]
            },
        ),
    )


if __name__ == "__main__":
    run()
