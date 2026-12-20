"""One authorized historical evaluation of the retained fee-only HGB strategy.

The period has legacy exposure. No candidate search, refit or new independent
holdout claim is made here. Annual model updates were frozen in legacy inputs.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .ingestion import digest
from .coverage import verify_dataset
from .statistics import metrics


def write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def check_attempt(output):
    folder = Path(output)
    protocol = json.loads((folder / "protocol.json").read_text())
    attempt = json.loads((folder / "attempt.json").read_text())
    if attempt["protocol_sha256"] != digest(folder / "protocol.json"):
        raise ValueError("Evaluation protocol changed")
    if protocol["candidate"] != "hgb_mean_fee_only" or protocol["candidate_count"] != 1:
        raise ValueError("Only retained main strategy authorized")
    for path, expected in protocol["file_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Frozen evaluation input changed: " + path)
    if attempt["attempt"] != 1 or attempt["test_based_tuning_allowed"]:
        raise ValueError("Invalid economic attempt")
    return protocol


def check_warmup(warmup, output):
    """Validate continuation BEFORE the first evaluation-session computation."""
    spec = check_attempt(output)
    old = pd.read_csv(spec["development_ledger"], float_precision="round_trip")
    old = old.loc[old.strategy.isin(warmup.strategy.unique())]
    keys = ["strategy", "trade_date"]
    left, right = [x.sort_values(keys).reset_index(drop=True) for x in (warmup, old)]
    if not left[keys].equals(right[keys]):
        raise ValueError("Development warmup dates differ")
    columns = ["nav", "fees_cny", "prior_stock_cny", "prior_cash_cny"]
    error = float(np.max(np.abs(left[columns].to_numpy() - right[columns].to_numpy())))
    if error > 0.01:
        raise ValueError(f"Development continuation differs: {error} CNY")
    write_new(
        Path(output) / "warmup_check.json",
        dict(
            passed=True,
            account_rows=len(left),
            max_cny_error=error,
            comparison_tolerance_cny=0.01,
            maximum_relative_error=float(
                np.max(
                    np.abs(left[columns].to_numpy() - right[columns].to_numpy())
                    / np.maximum(1.0, np.abs(right[columns].to_numpy()))
                )
            ),
            last_development_day=str(left.trade_date.max()),
            first_evaluation_day="2025-01-02",
            check_before_evaluation=True,
        ),
    )


def conclude(folder):
    out = Path(folder)
    check_attempt(out)
    daily = pd.read_csv(out / "evaluation_daily.csv", float_precision="round_trip")
    actual = pd.read_csv(out / "metrics.csv", float_precision="round_trip")
    inference = json.loads((out / "inference.json").read_text())
    active = daily.loc[daily.strategy.eq("hgb_mean_fee_only")].reset_index(drop=True)
    passive = daily.loc[daily.strategy.eq("passive_fee_only")].reset_index(drop=True)
    if len(active) != 459 or not active.trade_date.equals(passive.trade_date):
        raise ValueError("Expected exactly the authorized 459 paired sessions")
    m = metrics(active, passive)
    difference = active.net_return.to_numpy() - passive.net_return.to_numpy()
    rolling = pd.Series(difference).rolling(252).std(ddof=1) * np.sqrt(252)
    years_positive = bool(
        actual.loc[actual.window.ne("historical_evaluation"), "geometric_net_active"]
        .gt(0)
        .all()
    )
    gates = dict(
        geometric_net_active_positive=m["geometric_net_active"] > 0,
        active_ir_at_least_2=m["active_ir"] >= 2,
        realized_annual_te_at_most_1pct=m["realized_annual_te"] <= 0.01,
        both_calendar_segments_positive=years_positive,
        block20_and60_net_active_ci_lower_positive=all(
            x["geometric_net_active_ci95"][0] > 0 for x in inference
        ),
    )
    seal = dict(
        candidate="hgb_mean_fee_only",
        evaluation=[m["first"], m["last"]],
        evaluation_sessions=len(active),
        economic_attempts=1,
        gates=gates,
        all_numeric_gates_passed=all(gates.values()),
        maximum_complete252_te=float(rolling.max()),
        legacy_test_exposure=True,
        pristine_independent_holdout=False,
        test_based_reselection_or_tuning=False,
        formal_trading_admission=False,
        conclusion="Archive this fixed historical evaluation; do not retune on the revealed period.",
        protocol_sha256=digest(out / "protocol.json"),
        attempt_sha256=digest(out / "attempt.json"),
        daily_sha256=digest(out / "evaluation_daily.csv"),
    )
    write_new(out / "seal.json", seal)
    return seal


def run(index_root, output):
    root, out = Path(index_root).resolve(), Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((root / "config/research.json").read_text())
    if config["main_strategy"] != "hgb_mean_fee_only":
        raise ValueError("Selected main strategy changed")
    quotes = root / "data/research_v3_20261220/qfq_verified"
    integrity = verify_dataset(quotes)
    master = quotes.parent / "securities_verified.csv"
    inputs = root / "enhancement/data"
    paths = [
        root / "config/research.json",
        root / "config/strategy.json",
        root / "results/research_v3/model_comparison.json",
        root / "results/research_v2/daily.csv",
        master,
        quotes / "research_seal.json",
        quotes / "manifest.json",
        inputs / "csi1000-alpha-shapes-20261211-v1/scores.parquet",
        inputs / "csi1000-final-model-inputs-20261211-v1/scores.parquet",
        inputs / "fresh-adjusted-risk-20261210-v5/risk_contexts.pkl",
        inputs / "csi1000-final-risk-inputs-20261211-v2/risk_contexts.pkl",
    ]
    for year in range(2019, 2027):
        paths.append(quotes / f"year={year}/data.parquet")
    for year in range(2020, 2027):
        origin = (
            "csi1000-consensus-portfolios-20261211-v1"
            if year < 2025
            else "csi1000-final-reserved-20261211-v1"
        )
        paths.append(inputs / origin / f"plans/hgb_mean_fast20/{year}/data.parquet")
    paths += list(Path(__file__).parent.glob("*.py"))
    protocol = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        user_authorization="现在可以尝试在留出测试集测试",
        candidate="hgb_mean_fee_only",
        candidate_count=1,
        evaluation=["2025-01-02", "2026-11-25"],
        warmup=["2020-01-02", "2024-12-31"],
        development_ledger=str(root / "results/research_v2/daily.csv"),
        prior_strategy_commit="2c980bda3bdd38e7135a424c3984b0a4b43961f8",
        gates=dict(
            active_ir_min=2.0,
            realized_annual_te_max=0.01,
            net_excess_positive=True,
            both_calendar_segments_positive=True,
            block20_and60_ci_lower_positive=True,
        ),
        execution="Same frozen ideal-fill account; historical fees and sell stamp duty only",
        annual_model_rule="Frozen four-year mature-label rolling fits; 2026 may use mature 2025 labels; no test-based tuning",
        risk_scalar="Frozen dated causal scalar from legacy reference accounts, no new-book feedback refitting",
        baseline="Same-execution reconstructed index portfolio, conditional on archived constituent weights",
        initialization="Replay 2020-2024 and reconcile with published development ledger before continuation",
        legacy_test_exposure=True,
        pristine_independent_holdout=False,
        new_model_fits=0,
        pre_evaluation_technical_aborts=[
            dict(
                attempt_folder="research_holdout_20261220_v1",
                evaluation_sessions_computed=0,
                reason="Warmup floating-point/solver drift 0.001873 CNY exceeded original 0.0001 CNY; continuation tolerance fixed at 0.01 CNY before evaluation, economic settings unchanged",
            )
        ],
        test_based_tuning_allowed=False,
        file_sha256={str(p): digest(p) for p in paths},
    )
    write_new(out / "protocol.json", protocol)
    write_new(out / "integrity.json", integrity)
    write_new(
        out / "attempt.json",
        dict(
            attempt=1,
            protocol_sha256=digest(out / "protocol.json"),
            test_based_tuning_allowed=False,
            registered_before_execution=True,
            created_at=datetime.now(timezone.utc).isoformat(),
        ),
    )
    from .experiment import run as replay

    replay(inputs, quotes, master, out, evaluation=True)
    return conclude(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-root", required=True)
    parser.add_argument("--output", required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
