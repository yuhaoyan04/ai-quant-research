"""Independent reuse of physical-account and planning audits for cadence follow-up."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import pandas as pd
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from fit_rich_factor_study import write_json
import research_rank_tie_control_v45 as control
import analyze_portfolio_decisions_v45 as audit


def run():
    for name, sha in json.loads((control.P / "registered_plan.json").read_text())[
        "sources"
    ].items():
        checked_file(control.study.ROOT / name, sha)
    control.activate()
    audit.P = control.P
    audit.CFG = control.study.CFG
    tasks = [
        (label, m, "economic_rank_ties")
        for label in ["continuous", *[f"fold_{y}" for y in control.CFG["folds"]]]
        for m in control.CFG["models"]
    ]
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = list(pool.map(audit.cached_audit, tasks))
    f = pd.DataFrame(results)
    if len(f) != 12:
        raise ValueError("Incomplete follow-up")
    f.to_csv(control.P / "all_results.csv", index=False)
    f.loc[f.fold.eq("continuous")].to_csv(
        control.P / "continuous_results.csv", index=False
    )
    f.loc[~f.fold.eq("continuous")].to_csv(
        control.P / "static_results.csv", index=False
    )
    audit.mechanisms(f)
    import audit_portfolio_prices_v45 as prices
    import audit_portfolio_lineage_v45 as lineage

    prices.P = control.P
    prices.CFG = control.study.CFG
    lineage.P = control.P
    lineage.CFG = control.study.CFG
    prices.run()
    lineage.run()
    write_json(
        control.P / "audit.json",
        dict(
            accounts=12,
            holdout_accessed=False,
            followup_not_independent_validation=True,
            source_sha256=digest(Path(__file__)),
            shared_auditor_sha256=digest(Path(audit.__file__)),
            files={
                n: digest(control.P / n)
                for n in [
                    "all_results.csv",
                    "continuous_results.csv",
                    "static_results.csv",
                    "annual_results.csv",
                    "cost_bridge.csv",
                    "price_quality_receipt.json",
                    "lineage_audit.json",
                ]
            },
        ),
    )
    print("All 12 economic rank-tie correction accounts reconciled", flush=True)


if __name__ == "__main__":
    run()
