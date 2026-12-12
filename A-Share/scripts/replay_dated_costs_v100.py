"""Screen dated-cost portfolio objectives with the unchanged physical ledger."""
from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_review import freeze_plan
from quant_research.strict_integrity import require, sha256
from quant_research.actual_inventory_cost import reference_quantity
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.intraday_backtest import load_settings
from quant_research.dated_cost_weights_v100 import cost_rates, impact_coefficient, solve
from build_factors_v82 import save
import prepare_development_v89 as preparation
import replay_conditional_domain_v91 as replay
import replay_price_only_v97 as price_only
import run_development_v89 as logic


B = ROOT / "data/processed/a_share_dated_costs_v100"
D = ROOT / "data/processed/a_share_conditional_domain_v91"
R = ROOT / "data/processed/a_share_conditional_ridge_v92"
F = ROOT / "data/processed/a_share_research_v82"
S = ROOT / "data/processed/a_share_final_evaluation_v88"

FEE_SCHEDULE = None
FORECASTS: dict[tuple[str, str, int], tuple[np.ndarray, int, int]] = {}
TRACE: list[dict[str, Any]] = []
ORIGINAL_WRITER = None

FAMILIES = ("catboost", "ridge", "price_volume_rule")
COST_POLICIES = ("dated_linear", "dated_power", "actualnet_power", "actualnet_power_plus5bp")
LABELS = ("close5d", "open5d")
BASELINE = {"close5d": 0.8592684196718697, "open5d": 0.743292731268236}


def _template_specs() -> list[dict[str, Any]]:
    return [s for s in replay.specs() if s.get("name") == "control"]


def _dated_spec(template: dict[str, Any], family: str, policy: str) -> dict[str, Any]:
    factors = {"catboost": 279, "ridge": 197, "price_volume_rule": 4}[family]
    spec = dict(template)
    spec.update(
        id=f"dated100__{family}__{template['label']}__{template['cut'][:4]}__{policy}",
        name=policy,
        signal_family=family,
        model_family=family,
        model=family,
        input_factors=factors,
        model_input_factors=factors,
        cost_policy=policy,
        previous_reference="actual_net" if policy.startswith("actualnet") else "old_target",
        use_power=policy != "dated_linear",
        extra_smoothing=0.0005 if policy == "actualnet_power_plus5bp" else 0.0,
        pool=False,
        retrain=False,
        local_rank=False,
        cut=template["cut"],
        start=template["cut"],
    )
    return spec


def specs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    templates = _template_specs()
    development_templates = [s for s in templates if s["cut"] == "2025-01-01"]
    research_templates = [s for s in templates if s["cut"][:4] in {"2020", "2021", "2022", "2023", "2024"}]
    require(len(development_templates) == 2 and len(research_templates) == 10,
            "Expected two 2025 and ten historical control templates")
    development = [_dated_spec(t, f, p) for t in development_templates
                   for f in FAMILIES for p in COST_POLICIES]
    research = [_dated_spec(t, f, p) for t in research_templates
                for f in FAMILIES for p in COST_POLICIES]
    require(len(development) == 24 and len(research) == 120, "Incorrect dated-cost matrix")
    return development, research


def _prediction_source(family: str, label: str, year: int) -> tuple[Path, Path, int, int]:
    if family == "catboost" and year == 2025:
        folder = S / "fits" / label
        receipt_path = folder / "receipt.json"
        vector_path = S / "predictions" / f"{label}.npy"
        vector = np.load(vector_path, mmap_mode="r")
        return receipt_path, vector_path, 0, len(vector)
    if family == "catboost":
        folder = F / "fits" / f"{label}__{year}__full__catboost__rank__median__tree"
    elif family == "ridge":
        folder = R / "fits" / f"{label}__{year}__full"
    else:
        raise ValueError(f"No model predictions for {family}")
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    vector_path = folder / "prediction.npy"
    return receipt_path, vector_path, int(receipt["first"]), int(receipt["last"])


def _forecast(family: str, label: str, year: int) -> tuple[np.ndarray, int, int]:
    key = family, label, year
    if key not in FORECASTS:
        receipt_path, vector_path, first, last = _prediction_source(family, label, year)
        vector = np.load(vector_path, mmap_mode="r")
        if year == 2025:
            first, last = 0, len(vector)
        # Receipt ranges are global key offsets; the saved vector is usually a
        # compact slice, so its length is last-first rather than `last`.
        require(0 <= first < last and len(vector) == last - first,
                f"Invalid forecast extent: {vector_path}")
        FORECASTS[key] = vector, first, last
    return FORECASTS[key]


def register(mode: str) -> tuple[Path, list[dict[str, Any]]]:
    development, research = specs()
    all_years = sorted({int(s["cut"][:4]) for s in development + research})
    sources: set[Path] = {
        Path(__file__),
        Path(preparation.__file__),
        Path(replay.__file__),
        Path(logic.__file__),
        Path(price_only.__file__),
        Path(logic.binding.__file__),
        Path(logic.physical.__file__),
        Path(logic.risk.__file__),
        ROOT / "scripts/build_factors_v82.py",
        ROOT / "scripts/fit_rich_factor_study.py",
        ROOT / "scripts/replay_capacity_universe_v96.py",
        ROOT / "scripts/replay_price_only_v97.py",
        ROOT / "scripts/prepare_development_v89.py",
        ROOT / "scripts/run_development_v89.py",
        ROOT / "scripts/bind_development_v89.py",
        ROOT / "scripts/contract_short_account_v63.py",
        ROOT / "scripts/audit_remaining_v77.py",
        ROOT / "scripts/audit_holdout_accounting_v66.py",
        ROOT / "scripts/audit_strategy_account_v63.py",
        ROOT / "scripts/replay_conditional_domain_v91.py",
        ROOT / "src/quant_research/dated_cost_weights_v100.py",
        ROOT / "src/quant_research/convex_risk_weights.py",
        ROOT / "src/quant_research/portfolio_development_v89.py",
        ROOT / "src/quant_research/portfolio_development_v90.py",
        ROOT / "src/quant_research/actual_inventory_cost.py",
        ROOT / "src/quant_research/intraday_backtest.py",
        ROOT / "src/quant_research/account_audit_v89.py",
        ROOT / "src/quant_research/strategy_iteration_v83.py",
        ROOT / "src/quant_research/strict_integrity.py",
        ROOT / "config/final_evaluation_fees_v88.yaml",
        ROOT / "config/development_v89.yaml",
        D / "execution_plan.json",
        D / "research_domain.npy",
        D / "development_domain.npy",
        D / "preparation_acceptance.json",
        ROOT / "data/processed/a_share_development_v89/calibration.json",
        ROOT / "data/processed/a_share_development_v89/returns.npy",
        ROOT / "data/processed/a_share_development_v89/return_index.json",
        ROOT / "data/processed/a_share_development_v89/market_returns.npy",
        ROOT / "data/processed/a_share_development_v89/preparation_acceptance.json",
        ROOT / "data/processed/a_share_development_v89/calendar_inputs/manifest.json",
        ROOT / "data/processed/a_share_development_v89/calendar_inputs/closure_acceptance.json",
        ROOT / "data/processed/a_share_research_v81/inputs/keys.parquet",
        ROOT / "data/processed/a_share_research_v81/inputs/raw.npy",
        ROOT / "data/processed/a_share_research_v81/inputs/rank.npy",
        ROOT / "data/processed/a_share_research_v81/inputs/z.npy",
        S / "delivery_release.json",
        R / "fit_acceptance.json",
        S / "market.parquet",
        S / "inputs/manifest.json",
        S / "inputs/keys.parquet",
        S / "inputs/raw61.npy",
        S / "inputs/rank.npy",
        ROOT / "data/a_share_full/calendar.parquet",
        ROOT / "data/a_share_full/benchmark_indices.parquet",
        ROOT / "data/processed/a_share_final_holdout_v66/delivery_release.json",
        ROOT / "data/processed/a_share_final_holdout_v66/active_snapshot.json",
        ROOT / "data/processed/a_share_final_holdout_v66/daily_final/dated_action_proofs.parquet",
        ROOT / "data/processed/a_share_final_holdout_v66/daily_final/manifest.json",
        ROOT / "data/processed/a_share_final_holdout_v66/windows/manifest.json",
        ROOT / "data/processed/a_share_final_holdout_v66/sources/notices/listing_notices.csv",
    }
    old_snapshot_record = json.loads((ROOT / "data/processed/a_share_final_holdout_v66/active_snapshot.json").read_text())
    old_snapshot = Path(old_snapshot_record["path"])
    sources.add(old_snapshot / "snapshot.json")
    sources.update(old_snapshot / "inputs" / name for name in (
        "distributions_working.parquet", "rights_working.parquet", "restructuring_reviews.parquet",
        "calendar_review_queue.csv", "share_exchanges.json", "closure_notices.csv",
    ))
    for label in LABELS:
        for year in all_years:
            for family in ("catboost", "ridge"):
                receipt_path, vector_path, _first, _last = _prediction_source(family, label, year)
                sources.update((receipt_path, vector_path))
        sources.update((S / "fits" / label / "receipt.json", S / "predictions" / f"{label}.npy"))
    missing = [p for p in sources if not p.is_file()]
    require(not missing, "Missing dated-cost registered source(s): " + ", ".join(map(str, sorted(missing))))
    registered = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(sources)}
    plan = dict(
        specs=development + research,
        files=registered,
        screening_accounts=24,
        conditional_historical_accounts=120,
        no_new_fits=True,
        development_only_initial_screen=True,
        unchanged_execution=True,
        only_optimizer_objective_changes=True,
        initial_gate="Both labels: Sharpe>=1.5, mean gross>=0.9, CAGR>0, max drawdown<=0.2. Only qualified family/policy pairs receive the five historical cuts.",
        gate_is_fixed=True,
        nonindependent_observed_development=True,
        source_script_sha256=sha256(Path(__file__)),
    )
    freeze_plan(B / "plan.json", plan)
    for name in ("research_domain.npy", "development_domain.npy"):
        target = B / name
        source = D / name
        if not target.exists():
            import shutil
            shutil.copyfile(source, target)
        require(sha256(target) == sha256(source), "Candidate domain changed")

    if mode == "development":
        jobs = development
        stage_name = "development"
    else:
        decision_path = B / "screen_decision.json"
        require(decision_path.is_file(), "Research replay requires frozen screen_decision.json")
        qualified = json.loads(decision_path.read_text(encoding="utf-8"))["qualified"]
        allowed = {(x["signal_family"], x["cost_policy"]) for x in qualified}
        jobs = [s for s in research if (s["signal_family"], s["cost_policy"]) in allowed]
        require(jobs, "No qualified family/policy pairs; no historical replay to launch")
        stage_name = "research"
    stage = B / stage_name
    stage.mkdir(parents=True, exist_ok=True)
    input_dependencies = {
        str((replay.P / "inputs" / f"{k}.npy").relative_to(ROOT)): sha256(replay.P / "inputs" / f"{k}.npy")
        for k in ("raw", "rank", "z")
    }
    input_dependencies.update(registered)
    freeze_plan(stage / "plan.json", dict(
        specs=jobs,
        implementation_and_forecast_files=input_dependencies,
        source_sha256=sha256(Path(__file__)),
        parent_plan_sha256=sha256(B / "plan.json"),
        mode=mode,
        independent_test=False,
    ))
    return stage, jobs


def predictions(spec: dict[str, Any]) -> dict[Any, list[tuple[str, float]]]:
    out: dict[Any, list[tuple[str, float]]] = {}
    family = spec["signal_family"]
    label = spec["label"]
    year = int(spec["cut"][:4])
    model = None
    first = last = 0
    if family != "price_volume_rule":
        model, first, last = _forecast(family, label, year)
    for day, sl in logic.physical.CTX["slices"].items():
        if str(day) < spec["cut"]:
            continue
        f = logic.risk.features(day)
        if model is None:
            score = price_only.price_score(f["rank"], f["names"])
        else:
            require(first <= sl.start < sl.stop <= last, "Forecast/key coverage differs")
            p = np.asarray(model[sl.start - first:sl.stop - first], dtype=float)
            x = preparation.design(p, f["rank"], f["names"])
            score = 0.2 * x[:, 0] + 0.25 * x[:, 1] - 0.25 * x[:, 2] - 0.30 * x[:, 3]
        require(len(score) == sl.stop - sl.start and np.isfinite(score).all(), "Invalid full-universe signal")
        ids = replay.KEYS.security_id.iloc[sl].to_numpy()
        order = np.lexsort((ids, -score))
        out[day] = [(str(ids[i]), float(score[i])) for i in order]
    return out


def weights(selected, scores, rows, kind, direction, old_target, budget, *, decision):
    if not selected:
        return np.array([])
    spec = logic.SPEC
    require(kind == "minvar_turnover" and direction == 1, "Dated-cost study requires unchanged long-only physical ledger")
    execution = rows[selected[0]].trade_date
    feature = logic.physical.CTX["previous"][execution]
    require(feature < execution, "Optimizer feature clock must precede execution")
    f = logic.risk.features(feature)
    beta, residual, _ = logic.risk_inputs(selected, f)
    market_sigma = float(np.clip(logic.risk.market_sigma(feature), 0.003, 0.04))
    cov = np.diag(residual * residual) + market_sigma ** 2 * np.outer(beta, beta)
    previous = np.asarray([
        reference_quantity(sid, old_target, decision, spec["previous_reference"])
        * rows[sid].decision_quote / max(1.0, budget)
        for sid in selected
    ], dtype=float)
    alpha = 0.002 * symmetric(np.asarray([scores[sid] for sid in selected], dtype=float))
    buy_cost, sell_cost = [], []
    for sid in selected:
        row = rows[sid]
        buy, sell = cost_rates(FEE_SCHEDULE, execution, row.instrument_id, row.decision_quote)
        buy_cost.append(buy)
        sell_cost.append(sell)
    power = None
    sigmas = np.zeros(len(selected), dtype=float)
    fallback_flags = np.zeros(len(selected), dtype=bool)
    if spec["use_power"]:
        vol_ix = f["names"].index("volatility_20d")
        for i, sid in enumerate(selected):
            sigma = float(rows[sid].sigma)
            if not np.isfinite(sigma) or sigma <= 0:
                feature_ix = f["index"].get(sid)
                require(feature_ix is not None, "Selected name absent from known feature frame")
                sigma = float(np.clip(f["raw"][feature_ix, vol_ix], 0.005, 0.15))
                require(np.isfinite(sigma) and sigma > 0, "Known feature-volatility fallback is invalid")
                fallback_flags[i] = True
            sigmas[i] = sigma
        adv = np.asarray([float(rows[sid].adv) for sid in selected], dtype=float)
        require(np.isfinite(adv).all() and (adv > 0).all(), "Missing known ADV for impact proxy")
        power = impact_coefficient(sigmas, adv, budget)
    w, info = solve(
        alpha, beta, cov, previous, np.asarray(buy_cost), np.asarray(sell_cost),
        power=power, extra_smoothing=float(spec["extra_smoothing"]),
        name_cap=0.03, beta_cap=0.65, risk=50.0,
    )
    for name in ("kkt_stationarity", "kkt_primal"):
        require(float(info[name]) < 2e-7, f"Dated-cost {name} certificate failed")
    info["sigma_fallback_count"] = int(fallback_flags.sum())
    logic.DIAGNOSTICS.append(dict(execution_date=execution, feature_date=feature, **info))
    kappa = np.zeros(len(selected), dtype=float) if power is None else power
    for i, sid in enumerate(selected):
        TRACE.append(dict(
            execution_date=execution,
            feature_date=feature,
            security_id=sid,
            alpha=float(alpha[i]),
            beta=float(beta[i]),
            residual_sigma=float(residual[i]),
            market_sigma=market_sigma,
            previous=float(previous[i]),
            buy_cost=float(buy_cost[i]),
            sell_cost=float(sell_cost[i]),
            power_kappa=float(kappa[i]),
            extra_smoothing=float(spec["extra_smoothing"]),
            weight=float(w[i]),
            sleeve_budget=float(budget),
            power_sigma=float(sigmas[i]) if spec["use_power"] else None,
            power_sigma_fallback=bool(fallback_flags[i]),
        ))
    return w


def _write_trace_before_receipt(path: Path, value: dict[str, Any]) -> None:
    if ORIGINAL_WRITER is None:
        raise RuntimeError("Receipt writer hook not installed")
    if path.name == "receipt.json":
        require(TRACE, "Missing dated-cost per-name optimizer input trace")
        trace_path = path.parent / "optimizer_inputs.parquet"
        frame = pd.DataFrame(TRACE)
        frame.to_parquet(trace_path, index=False)
        value["files"][trace_path.name] = sha256(trace_path)
        value["optimizer_input_trace_source_sha256"] = sha256(Path(__file__))
        value["sigma_fallback_count"] = int(frame.power_sigma_fallback.sum())
    ORIGINAL_WRITER(path, value)


def one(spec: dict[str, Any]) -> dict[str, Any]:
    TRACE.clear()
    logic.SPEC = spec
    logic.DIAGNOSTICS.clear()
    result = replay.one(spec)
    result.update(
        signal_family=spec["signal_family"],
        cost_policy=spec["cost_policy"],
        sigma_fallback_count=int(sum(x.get("sigma_fallback_count", 0) for x in logic.DIAGNOSTICS)),
        model_input_factors=spec["model_input_factors"],
    )
    return result


def _freeze_screen(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    frame = pd.DataFrame(rows)
    qualified: list[dict[str, str]] = []
    decisions = []
    for family in FAMILIES:
        for policy in COST_POLICIES:
            pair = frame.loc[(frame.signal_family == family) & (frame.cost_policy == policy)]
            passed = len(pair) == 2 and set(pair.label) == set(LABELS)
            checks = {}
            for r in pair.itertuples(index=False):
                checks[r.label] = bool(
                    r.sharpe >= 1.5 and r.mean_gross >= 0.9 and r.cagr > 0 and r.max_drawdown <= 0.2
                )
            passed = bool(passed and len(checks) == 2 and all(checks.values()))
            decisions.append(dict(signal_family=family, cost_policy=policy, qualified=passed, label_checks=checks))
            if passed:
                qualified.append(dict(signal_family=family, cost_policy=policy))
    freeze_plan(B / "screen_decision.json", dict(
        qualified=qualified,
        rows=decisions,
        original_thresholds={"sharpe": 1.5, "mean_gross": 0.9, "cagr_min_exclusive": 0, "max_drawdown": 0.2},
        source_sha256=sha256(Path(__file__)),
        observed_development=True,
        independent_test=False,
    ))
    return qualified


def main(mode: str, workers: int = 8) -> None:
    global FEE_SCHEDULE, ORIGINAL_WRITER
    require(__debug__, "Legacy physical simulation requires assertions")
    require(mode in {"development", "research"} and workers >= 1, "Invalid mode/worker count")
    stage, jobs = register(mode)
    replay.B = B
    replay.MODE = mode
    replay.STAGE = stage
    replay.setup(mode, stage)
    logic.physical.predictions_for = predictions
    logic.physical.portfolio_weights = weights
    FEE_SCHEDULE = load_settings(ROOT / "config/final_evaluation_fees_v88.yaml", slippage="vwap_with_impact").fees
    ORIGINAL_WRITER = logic.physical.write_json
    logic.physical.write_json = _write_trace_before_receipt

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        tasks = {pool.submit(one, spec): spec for spec in jobs}
        for future in as_completed(tasks):
            spec = tasks[future]
            try:
                row = future.result()
                rows.append(row)
                print("DATED COST AUDITED", len(rows), "/", len(jobs), spec["signal_family"],
                      spec["label"], spec["cost_policy"], row.get("sharpe"), flush=True)
            except Exception as exc:
                failures.append({"id": spec["id"], "error": f"{type(exc).__name__}: {exc}"})
                print("RETAINED DATED COST FAILURE", failures[-1], flush=True)
            save(stage / "progress.json", dict(rows=rows, failures=failures, planned=len(jobs)))
    pd.DataFrame(rows).to_csv(stage / "metrics.csv", index=False)
    save(stage / "accounts_acceptance.json", dict(
        status="PASS" if not failures else "REQUIRES_REVIEW",
        rows=rows,
        failures=failures,
        checked=len(rows),
        planned=len(jobs),
        source_sha256=sha256(Path(__file__)),
        independent_test=False,
    ))
    require(not failures, "Dated-cost replay has retained failures")
    if mode == "development":
        _freeze_screen(rows)
        print("Qualified family/policy pairs for historical research replay:",
              json.loads((B / "screen_decision.json").read_text())["qualified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("development", "research"), required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    main(args.mode, args.workers)
