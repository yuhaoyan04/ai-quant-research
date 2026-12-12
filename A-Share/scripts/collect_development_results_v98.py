"""Read-only collector for sealed and development account results.

This script verifies account receipts and copies summary records to a new,
empty output directory. It never runs trading code or writes into an account.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.account_audit_v77 import metrics
from quant_research.strict_integrity import sha256, verify_files


def _source_roots() -> list[tuple[str, Path]]:
    base = ROOT / "data" / "processed"
    rows: list[tuple[str, Path]] = []
    # Cohort labels are descriptive only; they do not rank or select accounts.
    for cohort, rel in [
        ("development_v89", "a_share_development_v89/physical/accounts"),
        ("development_v90", "a_share_development_v90/physical/accounts"),
        ("target_physical_v90", "a_share_development_v90/target_physical/accounts"),
        ("nested_research_v90", "a_share_development_v90/nested_research/physical/accounts"),
        ("numerical_repair_v90", "a_share_development_v90/numerical_repair/physical/accounts"),
    ]:
        rows.append((cohort, base / rel))
    for version, subdir in [
        ("conditional_domain_v91", "a_share_conditional_domain_v91"),
        ("conditional_ridge_v92", "a_share_conditional_ridge_v92"),
        ("conditional_rules_v94", "a_share_conditional_rules_v94"),
        ("soft_selection_v95", "a_share_soft_selection_v95"),
        ("capacity_universe_v96", "a_share_capacity_universe_v96"),
        ("ranking_loss_v98", "a_share_ranking_loss_v98"),
        ("dated_costs_v100", "a_share_dated_costs_v100"),
        ("price_only_v97", "a_share_price_only_v97"),
    ]:
        for stage in ("research", "development"):
            rows.append((f"{version}_{stage}", base / subdir / stage / "physical" / "accounts"))
    rows.append(("ranking_loss_v98_confirmation_research",
                 base / "a_share_ranking_loss_v98/confirmation_research/physical/accounts"))
    rows.append(("sealed_v88", base / "a_share_final_evaluation_v88/physical/accounts"))
    return rows


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _account_dirs() -> list[tuple[str, Path]]:
    found: dict[Path, str] = {}
    for cohort, root in _source_roots():
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir():
                # If a configured tree overlaps another configured tree, retain
                # the first, more specific source mapping.
                found.setdefault(child.resolve(), cohort)
    return [(cohort, path) for path, cohort in sorted(found.items(), key=lambda x: str(x[0]))]


def _stage(nav: pd.DataFrame, account: Path) -> str:
    dates = pd.to_datetime(nav["trade_date"], errors="raise")
    before = bool((dates < pd.Timestamp("2025-01-01")).all())
    after = bool((dates >= pd.Timestamp("2025-01-01")).all())
    if not (before or after):
        raise ValueError(f"Account spans the 2025 boundary: {account}")
    return "research" if before else "development"


def _model_family(spec: dict[str, Any], cohort: str) -> str:
    explicit = spec.get("model_family")
    if explicit:
        return str(explicit)
    if "ridge_v92" in cohort:
        return "ridge"
    if "rules_v94" in cohort:
        return "factor_ic_rule"
    if "ranking_loss_v98" in cohort:
        return "catboost_ranker"
    if "price_only_v97" in cohort:
        return "price_volume_rule" if float(spec.get("model_weight", 1) or 0) == 0 else "catboost"
    # Legacy `model` and `trained_target` fields are not family declarations.
    # Without an explicit family or a cohort-level exception, retain CatBoost.
    return "catboost"


def _policy(spec: dict[str, Any]) -> str | None:
    for key in ("name", "variant", "policy", "allocation", "weights", "signal"):
        value = spec.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _load_account(cohort: str, folder: Path) -> tuple[dict[str, Any], dict[str, str]]:
    receipt_path = folder / "receipt.json"
    receipt = _json(receipt_path)
    file_manifest = receipt.get("files")
    if not isinstance(file_manifest, dict) or not file_manifest:
        raise ValueError(f"Receipt has no files mapping: {receipt_path}")
    verify_files(folder, file_manifest, workers=1)

    tables: dict[str, pd.DataFrame] = {}
    for name in ("nav", "positions", "fills", "claims", "sleeves"):
        path = folder / f"{name}.parquet"
        if not path.is_file():
            raise ValueError(f"Receipt lacks required account table {name}: {folder}")
        tables[name] = pd.read_parquet(path)
    nav = tables["nav"]
    if not {"nav", "trade_date"}.issubset(nav.columns):
        raise ValueError(f"NAV table lacks nav/trade_date columns: {folder}")
    values = metrics(nav.nav, nav.trade_date)
    if "gross_exposure" not in nav:
        raise ValueError(f"NAV table lacks gross_exposure: {folder}")
    if len(nav) < 21:
        raise ValueError(f"Fewer than 21 sessions; cannot compute after-20 metrics: {folder}")
    after = nav.iloc[20:]
    spec = receipt.get("spec") or {}
    if not isinstance(spec, dict):
        raise ValueError(f"Receipt spec is not an object: {receipt_path}")
    receipt_digest = sha256(receipt_path)
    audit_candidates = [
        folder / "physical_accounting_acceptance.json",
        folder / "accounting_acceptance.json",
        folder / "final_independent_audit.json",
        folder / "independent_accounting_audit.json",
    ]
    acceptance_files: list[str] = []
    stale_audit_files: list[str] = []
    valid_audits: list[str] = []
    allowed_statuses = {"PASS", "PASSED_WORKING_PHYSICAL_ACCOUNTING"}
    for audit_path in audit_candidates:
        if not audit_path.is_file():
            continue
        acceptance_files.append(audit_path.name)
        try:
            audit = _json(audit_path)
            current = (audit.get("receipt_sha256") == receipt_digest and
                       audit.get("status") in allowed_statuses)
        except Exception:
            current = False
        if current:
            valid_audits.append(audit_path.name)
        else:
            stale_audit_files.append(audit_path.name)
    source_id = folder.name
    first = pd.Timestamp(pd.to_datetime(nav.trade_date).iloc[0]).date().isoformat()
    last = pd.Timestamp(pd.to_datetime(nav.trade_date).iloc[-1]).date().isoformat()
    row = {
        "folder": str(folder.relative_to(ROOT)),
        "id": str(spec.get("id") or source_id),
        "source_cohort": cohort,
        "stage": _stage(nav, folder),
        "model_family": _model_family(spec, cohort),
        "label": spec.get("label"),
        "cut": spec.get("cut"),
        "policy": _policy(spec),
        "sharpe": values["sharpe"],
        "cagr": values["cagr"],
        "calmar": values["calmar"],
        "max_drawdown": values["max_drawdown"],
        "total_return": float(nav.nav.iloc[-1] / 1e8 - 1),
        "mean_gross": float(after.gross_exposure.mean()),
        "mean_gross_full": float(nav.gross_exposure.mean()),
        "mean_cash_after20": float((after.cash / after.nav).mean()) if {"cash", "nav"}.issubset(after.columns) else None,
        "annual_turnover": float(nav.turnover.mean() * 252) if "turnover" in nav else None,
        "fees": float(nav.fees.sum()) if "fees" in nav else None,
        "slippage": float(nav.slippage.sum()) if "slippage" in nav else None,
        "mean_holdings": float(after.holdings.mean()) if "holdings" in after else None,
        "receipt_sha256": receipt_digest,
        "first": first,
        "last": last,
        "sessions": int(len(nav)),
        "accounting_audited": bool(valid_audits),
        "pending_audit": not bool(valid_audits),
        "acceptance_files": ";".join(acceptance_files),
        "valid_audit_files": ";".join(valid_audits),
        "stale_audit_files": ";".join(stale_audit_files),
    }
    row.update(_concentration_metrics(nav, tables["positions"], tables["claims"]))
    return row, {str(Path(row["folder"]) / name): digest for name, digest in file_manifest.items()}


def _concentration_metrics(nav: pd.DataFrame, positions: pd.DataFrame,
                           claims: pd.DataFrame) -> dict[str, float | None]:
    """Summarize actual per-name equity concentration after the first 20 sessions."""
    dates = pd.to_datetime(nav["trade_date"])
    after_dates = dates.iloc[20:]
    equity = positions[["trade_date", "security_id", "value"]].copy()
    equity["trade_date"] = pd.to_datetime(equity["trade_date"])
    equity["equity_value"] = pd.to_numeric(equity["value"], errors="raise")
    if not claims.empty and {"trade_date", "security_id", "stock_claim", "mark"}.issubset(claims.columns):
        stock_claims = claims[["trade_date", "security_id", "stock_claim", "mark"]].copy()
        stock_claims["trade_date"] = pd.to_datetime(stock_claims["trade_date"])
        stock_claims["equity_value"] = (pd.to_numeric(stock_claims.stock_claim, errors="raise") *
                                         pd.to_numeric(stock_claims.mark, errors="raise"))
        equity = pd.concat([equity[["trade_date", "security_id", "equity_value"]],
                            stock_claims[["trade_date", "security_id", "equity_value"]]], ignore_index=True)
    per_name = equity.groupby(["trade_date", "security_id"], as_index=False).equity_value.sum()
    nav_by_date = pd.DataFrame({"trade_date": dates, "nav": pd.to_numeric(nav.nav, errors="raise")})
    nav_by_date = nav_by_date.iloc[20:]
    per_name = per_name[per_name.trade_date.isin(after_dates)]
    max_weights: list[float] = []
    top10_weights: list[float] = []
    effective_names: list[float] = []
    material_names: list[float] = []
    grouped = {date: group for date, group in per_name.groupby("trade_date")}
    for record in nav_by_date.itertuples(index=False):
        group = grouped.get(record.trade_date)
        if group is None or group.empty:
            max_weights.append(0.0)
            top10_weights.append(0.0)
            material_names.append(0.0)
            continue
        amounts = group.equity_value.to_numpy(dtype=float)
        name_weights = amounts / float(record.nav)
        if len(name_weights):
            max_weights.append(float(name_weights.max()))
            top10_weights.append(float(sum(sorted(name_weights, reverse=True)[:10])))
            material_names.append(float((name_weights >= 0.005).sum()))
        total_equity = float(amounts.sum())
        if total_equity > 0:
            effective_names.append(float(total_equity ** 2 / (amounts ** 2).sum()))
    return {
        "mean_effective_names": float(pd.Series(effective_names).mean()) if effective_names else None,
        "max_actual_name_weight": max(max_weights) if max_weights else None,
        "mean_top10_nav_weight": float(pd.Series(top10_weights).mean()) if top10_weights else None,
        "mean_material_names": float(pd.Series(material_names).mean()) if material_names else None,
    }


def _incomplete(cohort: str, folder: Path) -> dict[str, Any]:
    pending = folder / "pending_review.json"
    receipt = folder / "receipt.json"
    if not pending.is_file():
        return {}
    record = _json(pending)
    # A retained pending marker is stale when a receipt and its required result
    # tables now exist. Keep the marker in collection provenance, but don't
    # report the account as an incomplete attempt.
    complete = receipt.is_file() and all((folder / f"{n}.parquet").is_file()
                                         for n in ("nav", "positions", "fills", "claims", "sleeves"))
    if complete:
        return {"folder": str(folder.relative_to(ROOT)), "source_cohort": cohort,
                "pending_review": True, "marked_complete": True,
                "pending_review_sha256": sha256(pending), "record": record}
    return {"folder": str(folder.relative_to(ROOT)), "source_cohort": cohort,
            "pending_review": True, "marked_complete": False,
            "receipt_present": receipt.is_file(),
            "pending_review_sha256": sha256(pending), "record": record}


def main(output_dir: Path) -> dict[str, Any]:
    output_dir = Path(output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    output_dir = output_dir.resolve()
    for _cohort, account_root in _source_roots():
        account_root = account_root.resolve()
        if output_dir.is_relative_to(account_root) or account_root.is_relative_to(output_dir):
            raise ValueError(f"Output cannot overlap an account source directory: {account_root}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    accounts: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    pending_markers: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    source_receipt_hashes: dict[str, str] = {}
    errors: list[dict[str, str]] = []
    for cohort, folder in _account_dirs():
        pending = _incomplete(cohort, folder)
        if pending:
            pending_markers.append(pending)
            if not pending["marked_complete"]:
                incomplete.append(pending)
        receipt_path = folder / "receipt.json"
        if not receipt_path.is_file():
            if not pending:
                incomplete.append({"folder": str(folder.relative_to(ROOT)),
                                   "source_cohort": cohort, "pending_review": False,
                                   "marked_complete": False, "receipt_present": False})
            continue
        source_receipt_hashes[str(receipt_path.relative_to(ROOT))] = sha256(receipt_path)
        try:
            row, hashes = _load_account(cohort, folder)
            accounts.append(row)
            source_hashes.update(hashes)
            source_hashes[str(Path(row["folder"]) / "receipt.json")] = row["receipt_sha256"]
        except Exception as exc:
            errors.append({"folder": str(folder.relative_to(ROOT)), "error": f"{type(exc).__name__}: {exc}"})

    all_csv = output_dir / "all_accounts.csv"
    pd.DataFrame(accounts).to_csv(all_csv, index=False)
    incomplete_json = output_dir / "incomplete_attempts.json"
    incomplete_json.write_text(json.dumps(incomplete, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    collection = {
        "purpose": "read-only account result collection; no strategy selection",
        "root": str(ROOT),
        "source_script": str(Path(__file__).relative_to(ROOT)),
        "source_script_sha256": sha256(Path(__file__)),
        "accounts_collected": len(accounts),
        "incomplete_attempts": len(incomplete),
        "pending_markers_present": bool(pending_markers),
        "pending_markers": pending_markers,
        "errors": errors,
        "source_receipt_hashes": dict(sorted(source_receipt_hashes.items())),
        "source_file_hashes": dict(sorted(source_hashes.items())),
        "accounting_audit_status": (
            "PENDING_AUDIT" if errors or incomplete or any(row["pending_audit"] for row in accounts)
            else "ALL_COLLECTED_ACCOUNTS_HAVE_CURRENT_ACCOUNTING_AUDIT" if accounts
            else "NO_ACCOUNTS_COLLECTED"
        ),
        "output_file_hashes": {
            all_csv.name: sha256(all_csv),
            incomplete_json.name: sha256(incomplete_json),
        },
        "interpretation": "Metrics are descriptive collection only; no winner, independent-test, or Sharpe-threshold claim is made.",
    }
    collection_path = output_dir / "collection.json"
    collection_path.write_text(json.dumps(collection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new or empty output directory")
    args = parser.parse_args()
    result = main(args.output)
    print(json.dumps({k: result[k] for k in ("accounts_collected", "incomplete_attempts", "pending_markers_present", "errors")}, indent=2))
