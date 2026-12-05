"""Checkpointed physical-account comparisons; no final performance promotion.

Every failed evidence/invariant gate remains in the aggregate result. A matrix
cannot become a leaderboard by silently dropping accounts requiring review.
"""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
import traceback

import pandas as pd

os.environ["PAIRED_RESEARCH_CONFIG"] = "config/end_to_end_v55.yaml"

import replay_physical_v57 as physical
from audit_physical_replay_v57 import audit
from run_paired_replays_v55 import planned_specs
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import digest, freeze_plan
from fit_rich_factor_study import write_json
import research_end_to_end_v51 as fits
from verify_physical_sources_v57 import verify as verify_execution_inputs


def checked_forecast(row):
    folder = fits.P / "fits" / row["id"]
    assert digest(folder / "receipt.json") == row["receipt_sha256"]
    assert digest(folder / "prediction.npy") == row["prediction_sha256"]
    return row["id"], row["prediction_sha256"]


def replay_and_audit(spec):
    result = physical.attempt(spec)
    if result["status"] == "REPLAY_COMPLETE_PENDING_INDEPENDENT_AUDIT":
        try:
            accepted = audit(physical.P / "accounts" / spec["id"])
            result["accounting_audit"] = accepted
            result["status"] = "ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE"
        except Exception as error:
            result = dict(
                status="INDEPENDENT_AUDIT_FAILED_NO_PERFORMANCE",
                spec=spec,
                error=repr(error),
                traceback=traceback.format_exc(),
                provisional=True,
                holdout_accessed=False,
            )
            write_json(
                physical.P / "accounts" / spec["id"] / "audit_failure.json", result
            )
    return dict(id=spec["id"], **result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", choices=["core", "all"], default="core")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    require_sealed_research_policy(fits.CFG)
    specs = planned_specs()
    if args.matrix == "core":
        specs = [s for s in specs if s.get("group") == "core"]
        assert len(specs) == 130
    # The four pilot cases retain their original receipts and specifications.
    specs = [dict(s, id="matrix__" + s["id"]) for s in specs]
    accepted = json.loads((physical.EVIDENCE / "fit_acceptance.json").read_text())
    assert accepted["fits_checked"] == 958 and not accepted["holdout_outcomes_accessed"]
    acceptance_file = physical.EVIDENCE / "fit_acceptance.csv"
    assert digest(acceptance_file) == accepted["acceptance_sha256"]
    f = pd.read_csv(acceptance_file)
    if args.matrix == "core":
        f = f.loc[f.id.isin({s["fit_id"] for s in specs})]
        assert len(f) == 130
    assert f.passed.all()
    with ThreadPoolExecutor(max_workers=8) as pool:
        forecast_hashes = dict(pool.map(checked_forecast, f.to_dict("records")))
    physical.setup()
    verify_execution_inputs(physical.P)
    plan = dict(
        matrix=args.matrix,
        specs=specs,
        forecasts=forecast_hashes,
        snapshot_sha256=digest(physical.P / "snapshot.json"),
        source_sha256=digest(__file__),
        auditor_sha256=digest(ROOT / "scripts/audit_physical_replay_v57.py"),
        primary_performance_accepted=False,
        holdout_accessed=False,
        failed_accounts_excluded_from_leaderboards=False,
    )
    plan["execution_dependencies_sha256"] = digest(
        physical.P / "execution_input_dependencies.json"
    )
    plan_key = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    freeze_plan(physical.P / f"{args.matrix}_matrix_plan_{plan_key}.json", plan)
    print("Physical matrix planned", len(specs), str(physical.P), flush=True)
    results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        futures = {pool.submit(replay_and_audit, s): s for s in specs}
        for future in as_completed(futures):
            spec = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                results.append(
                    dict(
                        id=spec["id"],
                        spec=spec,
                        status="REPLAY_INVARIANT_OR_RUNTIME_FAILED_NO_PERFORMANCE",
                        error=repr(error),
                        traceback=traceback.format_exc(),
                    )
                )
            counts = pd.Series([r["status"] for r in results]).value_counts().to_dict()
            write_json(
                physical.P / f"{args.matrix}_matrix_status.json",
                dict(
                    planned=len(specs),
                    finished=len(results),
                    status_counts=counts,
                    results=results,
                    primary_performance_accepted=False,
                    holdout_accessed=False,
                    provisional=True,
                ),
            )
            print("Physical matrix", len(results), "/", len(specs), counts, flush=True)
    verify_execution_inputs(physical.P)


if __name__ == "__main__":
    main()
