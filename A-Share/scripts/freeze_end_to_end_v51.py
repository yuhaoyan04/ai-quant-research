"""Freeze completed scientific artifacts; narrative layout remains editable."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan
from research_end_to_end_v51 import P, DATA, tasks, CFG_PATH


def verify():
    release = json.loads((P / "research_release.json").read_text())
    assert (
        release["status"] == "FROZEN_FOR_RESEARCH" and not release["holdout_accessed"]
    )

    def one(item):
        file, sha = item
        assert digest(ROOT / file) == sha, file

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(one, release["files"].items()))
    return release


def freeze():
    if (P / "research_release.json").exists():
        return verify()
    acceptance = json.loads((P / "acceptance.json").read_text())
    stock = json.loads((P / "stock_attribution_acceptance.json").read_text())
    assert acceptance["all_accounting_passed"] and stock["all_daily_pnl_passed"]
    assert acceptance["models_checked"] == len(tasks()) + 8
    result = json.loads((P / "replays_complete.json").read_text())
    assert (
        acceptance["accounts_checked"]
        == result["module_accounts"] + result["final_accounts"]
    )
    files = []
    for directory in [
        "inputs",
        "statistics",
        "fits",
        "accounts",
        "prepared_daily",
        "stock_attribution",
        "provenance_sources",
    ]:
        files.extend(p for p in (P / directory).rglob("*") if p.is_file())
    files.extend(
        P / n
        for n in [
            "data_release.json",
            "training_table_release.json",
            "plan.json",
            "paired_replay_plan.json",
            "depth_plan.json",
            "final_replay_plan.json",
            "auction_funding_plan.json",
            "acceptance.json",
            "fit_acceptance.csv",
            "account_acceptance.csv",
            "stock_attribution_acceptance.json",
            "all_module_results.csv",
            "final_results.csv",
            "framework_selection.csv",
            "replays_complete.json",
        ]
    )
    files.extend(p for p in (P / "data_audit").glob("*") if p.is_file())
    files.extend(p for p in (ROOT / "scripts").glob("*v51.py"))
    files.extend(p for p in (ROOT / "scripts").glob("*v52.py"))
    files.extend(p for p in (ROOT / "scripts").glob("*v54.py"))
    files.extend(
        p
        for p in (ROOT / "scripts").glob("*v55.py")
        if p.name not in {"publish_end_to_end_v55.py", "run_end_to_end_v55.py"}
    )
    files.extend(
        p
        for p in (ROOT / "scripts").glob("*v53.py")
        if p.name not in {"publish_end_to_end_v53.py", "run_end_to_end_v53.py"}
    )
    files.append(CFG_PATH)
    files.extend(
        ROOT / n
        for n in [
            "src/quant_research/sleeve_attribution.py",
            "src/quant_research/auction_funding.py",
            "src/quant_research/intraday_backtest.py",
            "src/quant_research/listing_status.py",
            "src/quant_research/close1d_preprocessing.py",
            "src/quant_research/close1d_baselines.py",
            "config/end_to_end_v51.yaml",
            "config/intraday_backtest.yaml",
            "config/final_factor_columns_v32.yaml",
        ]
    )
    # Report layout, renderers, active pointers, and the freeze verifier itself
    # can evolve without rewriting any scientific data or experiment setting.
    excluded = {
        ROOT / "scripts/publish_end_to_end_v51.py",
        ROOT / "scripts/freeze_end_to_end_v51.py",
        ROOT / "scripts/run_end_to_end_v51.py",
    }
    files = sorted(set(files) - excluded)
    with ThreadPoolExecutor(max_workers=16) as pool:
        hashes = dict(
            zip([str(p.relative_to(ROOT)) for p in files], pool.map(digest, files))
        )
    release = dict(
        status="FROZEN_FOR_RESEARCH",
        production_approved=False,
        holdout_accessed=False,
        parent_release_sha256=digest(DATA / "release.json"),
        data_release_sha256=digest(P / "data_release.json"),
        training_table_release_sha256=digest(P / "training_table_release.json"),
        models=acceptance["models_checked"],
        accounts=acceptance["accounts_checked"],
        conditional_margin_unresolved=acceptance["conditional_margin_unresolved"],
        selected_framework=result["selected_framework"],
        files=hashes,
    )
    freeze_plan(P / "research_release.json", release)
    print("Full paired research frozen", len(hashes), flush=True)
    return release


if __name__ == "__main__":
    freeze()
