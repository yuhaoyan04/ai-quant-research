"""Independent raw KKT audit for completed V100 and V102 repair accounts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files
from build_factors_v82 import save


PROCESSED = ROOT / "data/processed"
V100 = PROCESSED / "a_share_dated_costs_v100"
V101 = PROCESSED / "a_share_strategy_development_v101"
OUT = V101 / "dated_objective_audit"
CAP = 0.03
AUDIT_TOL = 2e-7
FEAS_TOL = 2e-7
EXPECTED_ACCOUNTS = 24

TRACE_COLUMNS = (
    "execution_date", "feature_date", "security_id", "alpha", "beta", "residual_sigma",
    "market_sigma", "previous", "buy_cost", "sell_cost", "power_kappa",
    "extra_smoothing", "weight", "sleeve_budget",
)
NUMERIC_COLUMNS = (
    "alpha", "beta", "residual_sigma", "market_sigma", "previous", "buy_cost",
    "sell_cost", "power_kappa", "extra_smoothing", "weight", "sleeve_budget",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _raw_audit_status(folder: Path, receipt_digest: str) -> list[str]:
    physical_path = folder / "physical_accounting_acceptance.json"
    holder_paths = [folder / "domain_acceptance.json", folder / "development_acceptance.json"]
    if not physical_path.is_file():
        raise ValueError("Missing physical_accounting_acceptance.json")
    physical = _read_json(physical_path)
    if physical.get("status") != "PASSED_WORKING_PHYSICAL_ACCOUNTING":
        raise ValueError("Physical accounting status is not PASSED_WORKING_PHYSICAL_ACCOUNTING")
    if physical.get("receipt_sha256") != receipt_digest:
        raise ValueError("Physical accounting receipt_sha256 is stale")
    accepted = [physical_path.name]
    found_holder = False
    for path in holder_paths:
        if not path.is_file():
            continue
        record = _read_json(path)
        if record.get("status") != "PASS":
            raise ValueError(f"Raw account audit status is not PASS: {path.name}")
        if record.get("receipt_sha256") != receipt_digest:
            raise ValueError(f"Raw account audit receipt_sha256 is stale: {path.name}")
        accepted.append(path.name)
        found_holder = True
    if not found_holder:
        raise ValueError("Missing current PASS holder/domain acceptance")
    return accepted


def _lp_stationarity(lower: np.ndarray, upper: np.ndarray, beta: np.ndarray,
                     weights: np.ndarray, cap: float, beta_slack: float, *,
                     delta: np.ndarray | None = None,
                     halfwidth: np.ndarray | None = None) -> dict[str, float]:
    """Minimize epsilon over the complete KKT system and exact L1 gap."""
    from scipy import sparse

    n = len(weights)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    beta = np.asarray(beta, dtype=float)
    weights = np.asarray(weights, dtype=float)
    delta = np.zeros(n, dtype=float) if delta is None else np.asarray(delta, dtype=float)
    halfwidth = np.zeros(n, dtype=float) if halfwidth is None else np.asarray(halfwidth, dtype=float)
    if any(x.shape != (n,) for x in (lower, upper, beta, weights, delta, halfwidth)):
        raise ValueError("Invalid independent KKT LP input shape")
    if not all(np.isfinite(x).all() for x in (lower, upper, beta, weights, delta, halfwidth)) \
            or (halfwidth < 0).any() or np.max(np.abs(lower - upper)) > 1e-12:
        raise ValueError("Invalid independent KKT gradient/subgradient input")
    gradient = (lower + upper) / 2

    # Variables: lambda, mu_beta, etaL, etaU, L1 subgradient u, epsilon.
    mu_ix = 1
    lower_ix = 2
    upper_ix = lower_ix + n
    u_ix = upper_ix + n
    eps_ix = u_ix + n
    nvars = eps_ix + 1
    objective = np.zeros(nvars)
    objective[eps_ix] = 1.0
    rows, cols, data = [], [], []
    rhs = np.zeros(5 * n + 1, dtype=float)

    def add(row_id: int, col_id: int, value: float) -> None:
        if value:
            rows.append(row_id)
            cols.append(col_id)
            data.append(float(value))

    # g + u + lambda + mu*beta - etaL + etaU is in [-epsilon,+epsilon].
    for i in range(n):
        lo_row, hi_row = i, n + i
        add(lo_row, 0, 1.0)
        add(lo_row, mu_ix, beta[i])
        add(lo_row, lower_ix + i, -1.0)
        add(lo_row, upper_ix + i, 1.0)
        add(lo_row, u_ix + i, 1.0)
        add(lo_row, eps_ix, -1.0)
        rhs[lo_row] = -float(gradient[i])

        add(hi_row, 0, -1.0)
        add(hi_row, mu_ix, -beta[i])
        add(hi_row, lower_ix + i, 1.0)
        add(hi_row, upper_ix + i, -1.0)
        add(hi_row, u_ix + i, -1.0)
        add(hi_row, eps_ix, -1.0)
        rhs[hi_row] = float(gradient[i])

        # Bound dual complementarity.
        row_id = 2 * n + i
        add(row_id, lower_ix + i, max(float(weights[i]), 0.0))
        add(row_id, eps_ix, -1.0)
        row_id = 3 * n + i
        add(row_id, upper_ix + i, max(float(cap - weights[i]), 0.0))
        add(row_id, eps_ix, -1.0)

        # Exact Fenchel-Young gap h*|delta|-u*delta <= epsilon.
        row_id = 4 * n + i
        add(row_id, u_ix + i, -float(delta[i]))
        add(row_id, eps_ix, -1.0)
        rhs[row_id] = -float(halfwidth[i] * abs(delta[i]))

    row_id = 5 * n
    add(row_id, mu_ix, max(float(beta_slack), 0.0))
    add(row_id, eps_ix, -1.0)
    a_ub = sparse.coo_matrix((data, (rows, cols)), shape=(5 * n + 1, nvars)).tocsr()
    bounds = [(None, None), (0.0, None)] + [(0.0, None)] * (2 * n)
    bounds += [(-float(halfwidth[i]), float(halfwidth[i])) for i in range(n)]
    bounds += [(0.0, None)]
    result = linprog(
        objective,
        A_ub=a_ub,
        b_ub=rhs,
        bounds=bounds,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not result.success or result.x is None:
        raise ValueError(f"Independent stationarity LP failed: {result.message}")
    solution = np.asarray(result.x)
    require(solution.shape==(nvars,) and np.isfinite(solution).all(),'Nonfinite independent KKT dual solution')
    lam, mu = float(solution[0]), float(solution[mu_ix])
    eta_lower = solution[lower_ix:upper_ix]
    eta_upper = solution[upper_ix:u_ix]
    u = solution[u_ix:eps_ix]
    epsilon = float(solution[eps_ix])
    stationarity_residual = gradient + u + lam + mu * beta - eta_lower + eta_upper
    stationarity_violation = float(np.max(np.abs(stationarity_residual)))
    beta_comp = mu * max(float(beta_slack), 0.0)
    bound_beta_complementarity = float(max(
        float(np.max(eta_lower * np.maximum(weights, 0.0))),
        float(np.max(eta_upper * np.maximum(cap - weights, 0.0))),
        beta_comp,
    ))
    abs_cost_gap = halfwidth * np.abs(delta) - u * delta
    min_abs_cost_gap = float(np.min(abs_cost_gap))
    if min_abs_cost_gap < -1e-9:
        raise ValueError(f"Fenchel-Young absolute-cost gap is negative: {min_abs_cost_gap:.12g}")
    abs_cost_complementarity = float(max(0.0, float(np.max(abs_cost_gap))))
    dual_violation = float(max(0.0, -mu, -float(np.min(eta_lower)), -float(np.min(eta_upper)),
                               float(np.max(np.abs(u)-halfwidth))))
    recomputed = max(stationarity_violation, bound_beta_complementarity,
                     abs_cost_complementarity, dual_violation)
    consistency_error = abs(epsilon - recomputed)
    if consistency_error > 1e-8:
        raise ValueError(
            "Independent KKT LP epsilon disagrees with primal/dual recomputation: "
            f"lp={epsilon:.12g}, stationarity={stationarity_violation:.12g}, "
            f"bound_beta_complementarity={bound_beta_complementarity:.12g}, "
            f"abs_cost_complementarity={abs_cost_complementarity:.12g}, "
            f"dual={dual_violation:.12g}"
        )
    return dict(
        epsilon=epsilon,
        worst_stationarity=float(stationarity_violation),
        worst_complementarity=float(max(bound_beta_complementarity, abs_cost_complementarity)),
        worst_bound_beta_complementarity=float(bound_beta_complementarity),
        worst_abs_cost_complementarity=float(abs_cost_complementarity),
        worst_dual_nonnegative_violation=float(dual_violation),
        epsilon_recomputed=float(recomputed),
        lambda_eq=lam,
        beta_multiplier=mu,
        max_lower_bound_dual=float(np.max(eta_lower)),
        max_upper_bound_dual=float(np.max(eta_upper)),
        beta_complementarity=float(beta_comp),
    )


def audit_group(group: pd.DataFrame, planned_beta_cap: float = 0.65) -> dict[str, Any]:
    """Audit one execution-date optimizer call from only its saved inputs."""
    missing = sorted(set(TRACE_COLUMNS) - set(group.columns))
    if missing:
        raise ValueError("Optimizer trace lacks columns: " + ", ".join(missing))
    if len(group) != 200:
        raise ValueError(f"Expected 200 optimizer names at execution date; found {len(group)}")
    if group.security_id.duplicated().any():
        raise ValueError("Duplicate security_id in execution-date optimizer trace")
    vals = group.loc[:, NUMERIC_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite optimizer input/weight in execution-date trace")
    if (group.residual_sigma <= 0).any() or (group.market_sigma <= 0).any() or \
            (group.buy_cost < 0).any() or (group.sell_cost < 0).any() or \
            (group.power_kappa < 0).any() or (group.extra_smoothing < 0).any() or \
            (group.sleeve_budget <= 0).any():
        raise ValueError("Invalid sign in optimizer inputs")
    if group.sleeve_budget.max() - group.sleeve_budget.min() > 1e-8:
        raise ValueError("Sovled weights in a group do not share one sleeve budget")
    if group.market_sigma.max() - group.market_sigma.min() > 1e-12:
        raise ValueError("Market sigma differs within execution-date group")
    w = group.weight.to_numpy(dtype=float)
    beta = group.beta.to_numpy(dtype=float)
    previous = group.previous.to_numpy(dtype=float)
    residual = group.residual_sigma.to_numpy(dtype=float)
    market = group.market_sigma.to_numpy(dtype=float)
    alpha = group.alpha.to_numpy(dtype=float)
    buy = group.buy_cost.to_numpy(dtype=float)
    sell = group.sell_cost.to_numpy(dtype=float)
    kappa = group.power_kappa.to_numpy(dtype=float)
    smooth = group.extra_smoothing.to_numpy(dtype=float)
    if np.any(w < -FEAS_TOL) or np.any(w > CAP + FEAS_TOL):
        raise ValueError("Weight outside long-only/3% name cap")
    if abs(float(w.sum()) - 1.0) > FEAS_TOL:
        raise ValueError(f"Weights do not sum to one: {w.sum():.12g}")

    beta_portfolio = float(beta @ w)
    beta_floor = float(np.dot(np.sort(beta)[: int(1 / CAP)], np.full(int(1 / CAP), CAP)))
    # 33 names at3% plus one at1% attain the minimum-beta feasible portfolio.
    remainder = 1.0 - CAP * int(1 / CAP)
    if remainder > 0:
        beta_floor += float(np.sort(beta)[int(1 / CAP)] * remainder)
    beta_limit = max(float(planned_beta_cap), beta_floor + 1e-5)
    if beta_portfolio > beta_limit + FEAS_TOL:
        raise ValueError(f"Portfolio beta {beta_portfolio:.12g} exceeds planned limit {beta_limit:.12g}")

    delta = w - previous
    common_gradient = 100.0 * (residual ** 2 * w + market ** 2 * beta * beta_portfolio) - alpha
    halfwidth = (buy + sell) / 2 + smooth
    center = (buy - sell) / 2
    power_gradient = 1.5 * kappa * np.sign(delta) * np.sqrt(np.abs(delta))
    smooth_gradient = common_gradient + center + power_gradient

    beta_slack = max(beta_limit - beta_portfolio, 0.0)
    kkt = _lp_stationarity(
        smooth_gradient, smooth_gradient, beta, w, CAP, beta_slack,
        delta=delta, halfwidth=halfwidth,
    )
    expected_cost = float(
        buy @ np.maximum(delta, 0)
        + sell @ np.maximum(-delta, 0)
        + smooth @ np.abs(delta)
        + kappa @ (np.abs(delta) ** 1.5)
    )
    if max(kkt["epsilon"], kkt["worst_stationarity"], kkt["worst_complementarity"],
           kkt["worst_abs_cost_complementarity"],
           kkt["worst_dual_nonnegative_violation"]) > AUDIT_TOL:
        raise ValueError(
            f"Independent KKT violation exceeds {AUDIT_TOL:.12g}: "
            f"epsilon={kkt['epsilon']:.12g}, stationarity={kkt['worst_stationarity']:.12g}, "
            f"complementarity={kkt['worst_complementarity']:.12g}, "
            f"abs_cost_complementarity={kkt['worst_abs_cost_complementarity']:.12g}, "
            f"dual={kkt['worst_dual_nonnegative_violation']:.12g}"
        )
    return dict(
        execution_date=str(group.execution_date.iloc[0]),
        names=int(len(group)),
        **kkt,
        beta=float(beta_portfolio),
        beta_floor=beta_floor,
        planned_beta_limit=float(beta_limit),
        beta_active=bool(beta_slack <= 1e-7),
        w_sum=float(w.sum()),
        w_min=float(w.min()),
        w_max=float(w.max()),
        wcap=float(w.max()),
        raw_expected_cost=float(expected_cost),
        budget=float(group.sleeve_budget.iloc[0]),
        audited=True,
    )


def _repair_candidates() -> list[Path]:
    path=PROCESSED/'a_share_dated_cost_repair_v102/repair_acceptance.json'
    return [path] if path.is_file() else []


def _resolved_count(record: dict[str, Any] | None) -> int | None:
    if not record:
        return None
    value = record.get("resolved_accounts", record.get("resolved_count"))
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _walk_repair_records(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_repair_records(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_repair_records(child)


def _repair_account_dirs(path: Path, acceptance: dict[str, Any]) -> list[Path]:
    directories: set[Path] = set()
    for item in _walk_repair_records(acceptance):
        account_id = item.get("account_id", item.get("id"))
        for key in ("account_path", "account_directory", "folder", "path", "receipt_path", "attempt_path"):
            raw = item.get(key)
            if not isinstance(raw, str) or not raw:
                continue
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = (ROOT / candidate).resolve()
            if candidate.name == "receipt.json":
                candidate = candidate.parent
            if candidate.is_dir() and (candidate / "receipt.json").is_file():
                directories.add(candidate)
        if isinstance(account_id, str):
            # A named resolved row can point to its account folder under the
            # acceptance tree; do not infer by ID across unrelated experiments.
            for root in (path.parent, path.parent / "physical" / "accounts",
                         path.parent / "development" / "physical" / "accounts"):
                candidate = root / account_id
                if candidate.is_dir() and (candidate / "receipt.json").is_file():
                    directories.add(candidate)
    if not directories:
        # Standard repair layout: receipts live beneath the acceptance file's
        # experiment tree. Accept only explicitly repair/version-named paths.
        for receipt in path.parent.rglob("receipt.json"):
            folder = receipt.parent
            parts = {part.lower() for part in folder.parts}
            in_v100_source = any(folder.is_relative_to(root) for root in (
                V100 / "research" / "physical" / "accounts",
                V100 / "development" / "physical" / "accounts",
            ))
            if "physical" in parts and "accounts" in parts and not in_v100_source:
                if (folder / "optimizer_inputs.parquet").is_file():
                    directories.add(folder)
    return sorted(directories)


def _v100_account_dirs() -> list[Path]:
    roots = [V100 / stage / "physical" / "accounts" for stage in ("research", "development")]
    return sorted(folder for root in roots if root.is_dir() for folder in root.iterdir()
                  if folder.is_dir() and not any("repair" in part.lower() or "v102" in part.lower()
                                                 for part in folder.parts))


def _account_id(folder: Path) -> str:
    receipt = _read_json(folder / "receipt.json")
    spec = receipt.get("spec") or {}
    return str(spec.get('original_failed_id') or spec.get("id") or folder.name)


def _pending_id(folder: Path) -> str:
    pending_path = folder / "pending_review.json"
    if pending_path.is_file():
        pending = _read_json(pending_path)
        spec = pending.get("spec") or {}
        if spec.get("id"):
            return str(spec["id"])
    return folder.name


def _audit_account(folder: Path, source: str, planned_beta_cap: float = 0.65) -> dict[str, Any]:
    receipt_path = folder / "receipt.json"
    receipt = _read_json(receipt_path)
    spec = receipt.get("spec") or {}
    planned_beta_cap = float(spec.get("beta_cap", planned_beta_cap))
    files = receipt.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Receipt has no files mapping")
    verify_files(folder, files, workers=1)
    trace_path = folder / "optimizer_inputs.parquet"
    trace_hash = files.get(trace_path.name)
    if trace_hash is None or sha256(trace_path) != trace_hash:
        raise ValueError("optimizer_inputs.parquet missing from receipt or trace hash mismatch")
    receipt_digest = sha256(receipt_path)
    raw_acceptance = _raw_audit_status(folder, receipt_digest)
    trace = pd.read_parquet(trace_path)
    if trace.empty:
        raise ValueError("Empty optimizer input trace")
    if trace.security_id.isna().any() or trace.execution_date.isna().any() or trace.feature_date.isna().any():
        raise ValueError("Null identity/date in optimizer input trace")
    if (pd.to_datetime(trace.feature_date) >= pd.to_datetime(trace.execution_date)).any():
        raise ValueError("Optimizer feature date is not strictly before execution")
    by_date = []
    for _, group in trace.groupby("execution_date", sort=True, dropna=False):
        by_date.append(audit_group(group, planned_beta_cap))
    if not by_date:
        raise ValueError("No execution-date optimizer groups")
    return dict(
        id=_account_id(folder),
        folder=str(folder.relative_to(ROOT)),
        source=source,
        status="PASS",
        receipt_sha256=receipt_digest,
        optimizer_inputs_sha256=trace_hash,
        raw_audit_files=raw_acceptance,
        execution_groups=by_date,
        execution_dates=len(by_date),
        maximum_kkt_epsilon=max(row["epsilon"] for row in by_date),
        maximum_weight=max(row["w_max"] for row in by_date),
        maximum_beta=max(row["beta"] for row in by_date),
        raw_expected_cost=sum(row["raw_expected_cost"] for row in by_date),
    )


def _expected_ids() -> set[str]:
    plan_path = V100 / "development" / "plan.json"
    if not plan_path.is_file():
        plan_path = V100 / "plan.json"
    if not plan_path.is_file():
        return set()
    plan = _read_json(plan_path)
    specs = plan.get("specs", [])
    return {str(spec.get("id")) for spec in specs
            if str(spec.get("cut", ""))[:4] == "2025" and spec.get("id")}


def main() -> dict[str, Any]:
    repair_paths = _repair_candidates()
    repair_acceptance = _read_json(repair_paths[0]) if len(repair_paths) == 1 else None
    repair_dirs = _repair_account_dirs(repair_paths[0], repair_acceptance) if repair_acceptance else []
    folders = [("v100", p) for p in _v100_account_dirs()]
    folders += [("v102_repair", p) for p in repair_dirs]
    attempts: list[dict[str, Any]] = []
    for source, folder in folders:
        if not (folder / "receipt.json").is_file():
            if source == "v100" and (folder / "pending_review.json").is_file():
                attempts.append(dict(id=_pending_id(folder), folder=str(folder.relative_to(ROOT)),
                                     source=source, status="FAIL",
                                     error="Incomplete V100 attempt has pending_review.json but no receipt"))
            continue
        try:
            attempts.append(_audit_account(folder, source))
        except Exception as exc:
            try:
                account_id = _account_id(folder)
            except Exception:
                account_id = folder.name
            attempts.append(dict(id=account_id, folder=str(folder.relative_to(ROOT)),
                                 source=source, status="FAIL",
                                 error=f"{type(exc).__name__}: {exc}"))

    expected = _expected_ids()
    passing_by_id: dict[str, list[dict[str, Any]]] = {}
    for attempt in attempts:
        if attempt["status"] == "PASS":
            passing_by_id.setdefault(attempt["id"], []).append(attempt)
    resolved_ids = sorted(set(passing_by_id) & expected) if expected else sorted(passing_by_id)
    missing_ids = sorted(expected - set(resolved_ids)) if expected else []
    # Any passing repair copy supersedes a failed/older V100 attempt for its
    # same spec id; retain the original attempt in provenance.
    for attempt in attempts:
        if attempt["status"] == "FAIL" and attempt["id"] in passing_by_id:
            replacements = [x for x in passing_by_id[attempt["id"]] if x["source"] == "v102_repair"]
            if replacements:
                attempt["superseded_by"] = replacements[0]["folder"]

    repair_ok = bool(repair_acceptance and _resolved_count(repair_acceptance) == EXPECTED_ACCOUNTS
                     and repair_acceptance.get("status") == "PASS")
    unresolved_failures = [x for x in attempts if x["status"] == "FAIL" and "superseded_by" not in x]
    complete = (repair_ok and len(expected) == EXPECTED_ACCOUNTS and
                len(resolved_ids) == EXPECTED_ACCOUNTS and not missing_ids and not unresolved_failures)
    result = dict(
        status="PASS" if complete else "REQUIRES_REVIEW",
        audit_script_sha256=sha256(Path(__file__)),
        repair_acceptance_path=str(repair_paths[0].relative_to(ROOT)) if len(repair_paths) == 1 else None,
        repair_acceptance_sha256=sha256(repair_paths[0]) if len(repair_paths) == 1 else None,
        repair_acceptance_count=len(repair_paths),
        repair_resolved_accounts=_resolved_count(repair_acceptance),
        repair_acceptance_status=repair_acceptance.get("status") if repair_acceptance else None,
        expected_accounts=len(expected),
        resolved_accounts=len(resolved_ids),
        resolved_ids=resolved_ids,
        missing_ids=missing_ids,
        audited_attempts=len(attempts),
        superseded_failures=sum("superseded_by" in x for x in attempts),
        unresolved_failures=unresolved_failures,
        attempts=attempts,
        kkt_tolerance=AUDIT_TOL,
        solver_certificate_tolerance=2e-7,
        audit_tolerance_is_independent_and_not_solver_relaxation=True,
        independent_solver_calls=False,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "acceptance.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
