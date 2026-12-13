"""Aggregate and independently audit the V107 costed factor portfolios."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quant_research.account_audit_v89 import metrics as performance_metrics
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from audit_dated_objectives_v103 import _audit_account  # noqa: E402
from quant_research.factor_group_figures_v107 import plot_costed_groups  # noqa: E402


B = ROOT / "data/processed/a_share_factor_group_execution_v107"
DEV = B / "development"
REPAIR = B / "numerical_repair_v108"
REPAIR_FINAL = B / "numerical_repair_v110"
OUT = B / "final_analysis"
LABELS = ("close5d", "open5d")
GROUPS = tuple(range(11))
INITIAL = 100_000_000.0


def read_json(path: Path):
    return json.loads(path.read_text())


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def collect_rows():
    controls = read_json(DEV / "acceptance_controls.json")
    groups = read_json(DEV / "acceptance_groups.json")
    repairs_v108 = read_json(REPAIR / "acceptance.json")
    repairs = read_json(REPAIR_FINAL / "acceptance.json")
    require(controls.get("status") == "PASS" and len(controls.get("rows", [])) == 2,
            "Both reference controls must pass")
    require(groups.get("status") == "REQUIRES_REVIEW" and len(groups.get("rows", [])) == 3
            and len(groups.get("failures", [])) == 17,
            "Expected three successful groups and 17 retained numerical failures")
    require(repairs_v108.get("status") == "REQUIRES_REVIEW" and not repairs_v108.get("rows")
            and len(repairs_v108.get("failures", [])) == 17,
            "V108 must retain all 17 failures without successes")
    require(repairs.get("status") == "PASS" and len(repairs.get("rows", [])) == 17
            and not repairs.get("failures"), "All 17 numerical repairs must pass")
    failed_pairs = {(_row_label(f["id"]), _row_group(f["id"])) for f in groups["failures"]}
    repaired_pairs = {(r.get("label"), int(r.get("group", -1))) for r in repairs["rows"]}
    require(repaired_pairs == failed_pairs, "V110 must resolve exactly the 17 retained V107 failures")
    rows = list(controls["rows"]) + list(groups["rows"]) + list(repairs["rows"])
    require(len(rows) == 22, "Expected 22 completed account rows")
    expected = {(label, group) for label in LABELS for group in GROUPS}
    found = [(r.get("label"), int(r.get("group", -1))) for r in rows]
    require(len(set(found)) == 22 and set(found) == expected,
            "Need exactly one account for every label and group")
    require(all(r.get("status") == "PASS" for r in rows), "Every account row must pass")
    for row in rows:
        if row["group"] == 0:
            require(row.get("reference_maximum_error") == 0,
                    "Reference control replay must match exactly")
        folder = ROOT / row["folder"]
        require(folder.is_dir(), f"Missing account folder: {row['folder']}")
        require(sha256(folder / "receipt.json") == row.get("receipt_sha256"),
                f"Receipt hash mismatch: {row['id']}")
    return (sorted(rows, key=lambda r: (LABELS.index(r["label"]), int(r["group"]))),
            controls, groups, repairs_v108, repairs)


def audit_job(item):
    folder, label, group = item
    return _audit_account(Path(folder), "v107_costed_groups")


def independent_audits(rows, workers):
    items = [(str(ROOT / row["folder"]), row["label"], row["group"]) for row in rows]
    results = []
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("fork")) as pool:
        future_rows = {pool.submit(audit_job, item): item for item in items}
        for future in as_completed(future_rows):
            item = future_rows[future]
            result = future.result()
            require(result.get("status") == "PASS" and result.get("execution_dates") == 458,
                    f"Independent per-date objective audit failed: {item[0]}")
            require(len(result.get("execution_groups", [])) == 458,
                    f"Expected 458 original-objective KKT audits: {item[0]}")
            results.append(result)
    require(len(results) == 22, "Independent audit did not finish all 22 accounts")
    return sorted(results, key=lambda r: (LABELS.index(_row_label(r["id"])), _row_group(r["id"])))


def _row_label(account_id):
    return "close5d" if "__close5d__" in account_id else "open5d"


def _row_group(account_id):
    import re
    match = re.search(r"__G(\d{2})", account_id)
    require(match is not None, f"Cannot parse account group from {account_id}")
    return int(match.group(1))


def inspect_account(row, audit):
    folder = ROOT / row["folder"]
    fills = pd.read_parquet(folder / "fills.parquet")
    nav = pd.read_parquet(folder / "nav.parquet")
    events = pd.read_parquet(folder / "events.parquet")
    require(len(nav) == 459, f"Expected 459 NAV days: {row['id']}")
    require(nav.trade_date.is_unique and nav.trade_date.is_monotonic_increasing,
            f"NAV dates must be ordered and unique: {row['id']}")
    if not fills.empty:
        require((fills.cumulative_volume.to_numpy(float)
                 <= .05 * fills.window_volume.to_numpy(float) + 1e-6).all(),
                f"Fill exceeds participation limit: {row['id']}")
        fee_parts = (fills.commission + fills.stamp + fills.transfer + fills.fixed_fee).to_numpy(float)
        require(np.max(np.abs(fills.fee.to_numpy(float) - fee_parts), initial=0) <= .011,
                f"Fill fee components do not reconcile: {row['id']}")
        signed = np.where(fills.side.eq("buy"), 1.0, -1.0)
        expected_slippage = signed * (fills.fill_price.to_numpy(float) - fills.base_price.to_numpy(float)) * fills.shares.to_numpy(float)
        require(np.max(np.abs(fills.slippage.to_numpy(float) - expected_slippage), initial=0) <= 1e-6,
                f"Fill slippage does not reconcile: {row['id']}")
    fee_total = float(fills.fee.sum()) if not fills.empty else 0.0
    slip_total = float(fills.slippage.sum()) if not fills.empty else 0.0
    require(abs(fee_total - float(nav.fees.sum())) <= 1e-6,
            f"NAV and fill fee totals differ: {row['id']}")
    require(abs(slip_total - float(nav.slippage.sum())) <= 1e-6,
            f"NAV and fill slippage totals differ: {row['id']}")
    require((nav.short_weight.abs() <= 1e-12).all() and (nav.short_liability.abs() <= 1e-6).all()
            and (nav.borrow_fee.abs() <= 1e-12).all(), f"Short exposure or borrow fees found: {row['id']}")
    require(abs(fee_total - float(row["fees"])) <= 1e-6
            and abs(slip_total - float(row["slippage"])) <= 1e-6,
            f"Recorded account cost totals differ: {row['id']}")
    perf = performance_metrics(nav.nav.to_numpy(float), pd.to_datetime(nav.trade_date), INITIAL)
    for metric in ("sharpe", "cagr", "max_drawdown", "calmar"):
        recorded = row.get(metric)
        observed = perf[metric]
        if recorded is None and observed is None:
            continue
        require(recorded is not None and observed is not None
                and abs(float(recorded) - float(observed)) <= 1e-10,
                f"Recomputed {metric} differs: {row['id']}")
    diagnostics = pd.read_parquet(folder / "portfolio_diagnostics.parquet")
    require(len(diagnostics) == 458 and {"beta_cap_relaxed", "enforced_beta_cap"}.issubset(diagnostics.columns),
            f"Missing 458 beta relaxation diagnostics: {row['id']}")
    require(diagnostics.beta_cap_relaxed.notna().all()
            and np.isfinite(diagnostics.enforced_beta_cap.to_numpy(float)).all(),
            f"Invalid beta relaxation diagnostics: {row['id']}")
    summary = dict(
        label=row["label"], group=int(row["group"]), id=row["id"], folder=row["folder"],
        sharpe=perf["sharpe"], cagr=perf["cagr"], max_drawdown=perf["max_drawdown"],
        calmar=perf["calmar"], mean_gross=float(nav.gross_exposure.iloc[20:].mean()),
        annual_turnover=float(nav.turnover.mean() * 252),
        total_return=float(nav.nav.iloc[-1] / INITIAL - 1), fees=fee_total,
        slippage=slip_total, commission=float(fills.commission.sum()) if not fills.empty else 0.0,
        stamp=float(fills.stamp.sum()) if not fills.empty else 0.0,
        transfer=float(fills.transfer.sum()) if not fills.empty else 0.0,
        fixed_fee=float(fills.fixed_fee.sum()) if not fills.empty else 0.0,
        # Handling and regulatory charges are included in commission; expose for audit only.
        handling_in_commission=float(fills.handling.sum()) if not fills.empty else 0.0,
        regulatory_in_commission=float(fills.regulatory.sum()) if not fills.empty else 0.0,
        fill_notional_ratio=row.get("fill_notional_ratio"),
        partial_order_events=int(row["partial_order_events"]),
        unfilled_order_events=int(row["unfilled_order_events"]),
        beta_relaxed_days=int(diagnostics.beta_cap_relaxed.astype(bool).sum()),
        max_enforced_beta_cap=float(diagnostics.enforced_beta_cap.max()),
        below_90pct_mean_gross=bool(float(row["mean_gross"]) < .9),
        nav_days=len(nav),
    )
    curve = pd.DataFrame({"label": row["label"], "group": int(row["group"]),
                          "date": pd.to_datetime(nav.trade_date), "nav": nav.nav.to_numpy(float) / INITIAL})
    return summary, curve


def main(workers: int = 6):
    require(workers > 0, "workers must be positive")
    rows, controls, groups, repairs_v108, repairs = collect_rows()
    audits = independent_audits(rows, workers)
    audit_by_folder = {audit["folder"]: audit for audit in audits}
    summaries, curves = [], []
    for row in rows:
        require(row["folder"] in audit_by_folder, f"No independent audit linked to {row['id']}")
        summary, curve = inspect_account(row, audit_by_folder[row["folder"]])
        summaries.append(summary)
        curves.append(curve)
    metrics = pd.DataFrame(summaries).sort_values(["label", "group"]).reset_index(drop=True)
    curve_frame = pd.concat(curves, ignore_index=True)
    require(len(metrics) == 22 and set(zip(metrics.label, metrics.group))
            == {(label, group) for label in LABELS for group in GROUPS}, "Incomplete final table")
    correlations = {}
    for label in LABELS:
        sample = metrics[(metrics.label == label) & (metrics.group > 0)]
        correlations[label] = {
            "spearman_group_vs_net_sharpe": float(spearmanr(sample.group, sample.sharpe).statistic),
            "spearman_group_vs_cagr": float(spearmanr(sample.group, sample.cagr).statistic),
            "bins": len(sample), "winner_selected": False,
        }

    # Do not create final outputs until every account and independent audit passes.
    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / "final_metrics.csv", index=False)
    curve_frame.to_csv(OUT / "normalized_curves.csv", index=False, date_format="%Y-%m-%d")
    save_json(OUT / "independent_audits.json", {
        "status": "PASS", "source": "audit_dated_objectives_v103._audit_account",
        "objective": "v107_costed_groups", "accounts": len(audits), "audits": audits,
    })
    for audit in audits:
        save_json(OUT / "independent_audits" / f"{audit['id']}.json", audit)
    figure_stem = ROOT / "docs/figures/costed_groups_v109/factor_groups"
    figure_png, figure_svg = plot_costed_groups(metrics, curve_frame, figure_stem)
    acceptance = dict(
        status="PASS", accounts=22, labels=list(LABELS), groups=list(GROUPS),
        controls=2, successful_initial_groups=len(groups["rows"]),
        v108_successes=len(repairs_v108["rows"]), v108_retained_failures=len(repairs_v108["failures"]),
        repaired_accounts=len(repairs["rows"]), retained_initial_failures=len(groups["failures"]),
        independent_original_objective_audits=22, per_account_optimizer_audits=458,
        per_account_nav_days=459, performance_metrics_recomputed=True,
        spearman_bin_trends=correlations, winner_selected=False,
        partial_order_events=int(metrics.partial_order_events.sum()),
        unfilled_order_events=int(metrics.unfilled_order_events.sum()),
        fill_notional_ratio={r.id: r.fill_notional_ratio for r in metrics.itertuples()},
        beta_relaxed_days={r.id: int(r.beta_relaxed_days) for r in metrics.itertuples()},
        accounts_with_beta_relaxation=metrics.loc[metrics.beta_relaxed_days > 0, "id"].tolist(),
        max_enforced_beta_cap={r.id: float(r.max_enforced_beta_cap) for r in metrics.itertuples()},
        mean_gross_below_90pct_accounts=metrics.loc[metrics.below_90pct_mean_gross, "id"].tolist(),
        aggregate_costs={name: float(metrics[name].sum()) for name in
                         ("fees", "slippage", "commission", "stamp", "transfer", "fixed_fee")},
        handling_and_regulatory_included_in_commission=True,
        outputs={
            "metrics": str((OUT / "final_metrics.csv").relative_to(ROOT)),
            "curves": str((OUT / "normalized_curves.csv").relative_to(ROOT)),
            "independent_audits": str((OUT / "independent_audits.json").relative_to(ROOT)),
            "figure_png": str(figure_png.relative_to(ROOT)), "figure_svg": str(figure_svg.relative_to(ROOT)),
        },
        source_sha256=sha256(Path(__file__)), controls_sha256=sha256(DEV / "acceptance_controls.json"),
        groups_sha256=sha256(DEV / "acceptance_groups.json"),
        v108_sha256=sha256(REPAIR / "acceptance.json"), v110_sha256=sha256(REPAIR_FINAL / "acceptance.json"),
    )
    save_json(OUT / "acceptance.json", acceptance)
    return acceptance


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(main(args.workers), indent=2, ensure_ascii=False))
