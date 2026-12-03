"""Follow-up cadence control; original ranks/equal slots, daily target maintenance."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import yaml
from quant_research.research_review import digest, freeze_plan, checked_file
from quant_research.research_boundary import require_sealed_research_policy
from fit_rich_factor_study import write_json
import research_portfolio_decisions_v45 as study
from plan_frequency_control_v45 import plan

CONFIG = study.ROOT / "config/portfolio_frequency_control_v45.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = study.ROOT / CFG["output"]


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
    study.plan = plan


def run():
    require_sealed_research_policy(CFG)
    prior = (
        study.ROOT
        / "data/processed/a_share_portfolio_decisions_v45_final/registered_plan.json"
    )
    parent = json.loads(prior.read_text())
    files = {study.ROOT / name: sha for name, sha in parent["sources"].items()}
    for f, sha in files.items():
        checked_file(f, sha)
    for path in [
        CONFIG,
        Path(__file__),
        study.ROOT / "scripts/plan_frequency_control_v45.py",
        prior,
    ]:
        files[path] = digest(path)
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(f.relative_to(study.ROOT)): sha for f, sha in files.items()},
            holdout_accessed=False,
        ),
    )
    for f, sha in files.items():
        if f.suffix in [".py", ".yaml"]:
            target = P / "executed_sources" / f.relative_to(study.ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(f.read_bytes())
            checked_file(target, sha)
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
            files={
                label: digest(P / label / "receipt.json")
                for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]
            },
        ),
    )


if __name__ == "__main__":
    run()
