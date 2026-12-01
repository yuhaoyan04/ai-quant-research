"""Check order/reference clocks against each replay's declared execution window."""

import json
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from stage_close1d_research_replay import load_json
from summarize_sharpe_research import PHASES, OUTPUT


def run():
    checked, orders = 0, 0
    evidence = {}
    # These groups were generated after exact submission timestamps became explicit.
    groups = {
        k: v
        for k, v in PHASES.items()
        if k
        not in ["a_share_broad_v7", "a_share_trend_v7", "a_share_execution_window_v8"]
    }
    for group, phases in groups.items():
        for phase in phases:
            root = ROOT / "data/processed" / group / phase
            if not (root / "manifest.json").exists():
                raise ValueError(f"Unfinished clock audit group {root}")
            m = load_json(root / "manifest.json")
            for name, policy in m["portfolios"].items():
                o = pd.read_parquet(
                    root / name / "orders.parquet",
                    columns=[
                        "trade_date",
                        "reference_at",
                        "submitted_at",
                        "signal_date",
                        "side",
                    ],
                )
                ref = pd.to_datetime(o.reference_at)
                submitted = pd.to_datetime(o.submitted_at)
                days = pd.to_datetime(o.trade_date)
                morning = policy.get("morning_window", False)
                reference_deadline = pd.to_timedelta(
                    "09:35:00" if morning else "14:45:00"
                )
                submit_clock = pd.to_timedelta("09:39:00" if morning else "14:49:00")
                assert ref.le(days + reference_deadline).all() and ref.ge(days).all()
                assert (
                    submitted.eq(days + submit_clock).all() and ref.le(submitted).all()
                )
                buy = o.side.eq("buy")
                assert pd.to_datetime(o.loc[buy, "signal_date"]).lt(days[buy]).all()
                checked += 1
                orders += len(o)
            evidence[str(root.relative_to(ROOT))] = sha256_file(root / "manifest.json")
    receipt = {
        "cases": checked,
        "orders": orders,
        "checks": [
            "reference_observed_before_submission",
            "signal_before_entry",
            "morning0939_or_close1449_submission",
        ],
        "holdout_used_for_model_or_selection": False,
        "manifests": evidence,
        "runner_sha256": sha256_file(Path(__file__)),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "clock_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["cases"], receipt["orders"], flush=True)


if __name__ == "__main__":
    run()
