"""Paired module summaries from a complete, independently reconciled matrix.

These are conditional research comparisons, not a selected strategy, a new
independent validation set or an approval of production execution assumptions.
No incomplete account or failed experiment may disappear from a summary.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from audit_physical_matrix_v58 import complete_journal

METRICS = (
    "sharpe",
    "cagr",
    "calmar",
    "max_drawdown",
    "mean_gross",
    "annual_turnover",
    "fees",
    "slippage",
)
COUNTS = dict(core=130, x=40, y=60, depth=8, training=180, portfolio=160, liquidity=60)


def variant(row):
    group = row["group"]
    if group in {"x", "y"}:
        return row[group]
    if group == "training":
        return f"{row['regime']}_{int(row['months'])}m"
    if group == "portfolio":
        return f"{row['weights']}_risk{row['risk']:g}"
    if group == "liquidity":
        return f"adv_{row['adv_floor_cny']:g}"
    if group == "depth":
        return row["model"]
    return "rank_median_equal_static"


def paired_comparisons(frame):
    core = frame.loc[frame.group.eq("core")].set_index(["label", "model", "cut"])
    if not core.index.is_unique:
        raise ValueError("Duplicate primary control for a label/model/cut")
    rows = []
    for row in frame.loc[~frame.group.eq("core")].to_dict("records"):
        base_model = {
            "xgb_shallow": "xgb",
            "xgb_deep": "xgb",
            "rf_shallow": "rf",
            "rf_deep": "rf",
        }.get(row["model"], row["model"])
        key = row["label"], base_model, row["cut"]
        if key not in core.index:
            raise ValueError(f"Missing same-label/model/cut control: {key}")
        reference = core.loc[key]
        record = dict(
            row,
            base_model=base_model,
            variant=variant(row),
            reference_id=reference["id"],
            **{"delta_" + m: float(row[m] - reference[m]) for m in METRICS},
        )
        if (
            row["group"] == "portfolio"
            and row["weights"] == "equal"
            and row["risk"] == 0
        ):
            if any(abs(record["delta_" + m]) > 1e-9 for m in METRICS):
                raise ValueError(
                    "Duplicate equal-weight control has different account results"
                )
        rows.append(record)
    return pd.DataFrame(rows)


def summarize(frame, groups, metrics):
    rows = []
    for keys, g in frame.groupby(groups, dropna=False, sort=True):
        row = dict(zip(groups, keys if isinstance(keys, tuple) else (keys,)))
        if g.cut.duplicated().any():
            raise ValueError("Repeated cut must not inflate the summary sample count")
        row["folds"] = len(g)
        for metric in metrics:
            values = g[metric].to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(
                    "Undefined metrics remain review cases, not silently dropped rows"
                )
            row.update(
                {
                    metric + "_median": float(np.median(values)),
                    metric + "_min": float(values.min()),
                    metric + "_max": float(values.max()),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def analyze(snapshot):
    root = Path(snapshot).resolve()
    assert (
        root.parent
        == (ROOT / "data/processed/a_share_physical_replays_v58_working").resolve()
    )
    integrity_path = root / "all_matrix_integrity.json"
    integrity = json.loads(integrity_path.read_text())
    journal_path = root / "all_matrix_status.json"
    journal = json.loads(journal_path.read_text())
    assert integrity["journal_sha256"] == digest(journal_path)
    assert integrity["accounts_checked"] == 638
    assert (
        not integrity["primary_performance_accepted"]
        and not integrity["holdout_accessed"]
    )
    stale = json.loads((root / "stale_inventory_review.json").read_text())
    if stale["audited_accounts_inspected"] != 638 or stale["candidates"]:
        raise ValueError(
            "Stale inventory candidates need source review before module summaries"
        )
    plans = list(root.glob("all_matrix_plan_*.json"))
    assert len(plans) == 1 and digest(plans[0]) == integrity["plan_sha256"]
    complete_journal(journal, json.loads(plans[0].read_text()))
    frame = (
        pd.DataFrame([r["result"] for r in journal["results"]])
        .sort_values("id")
        .reset_index(drop=True)
    )
    assert frame.id.is_unique and frame.direction.eq("long").all()
    assert frame.groupby("group").size().to_dict() == COUNTS
    assert np.isfinite(frame[list(METRICS)].to_numpy(float)).all()
    paired = paired_comparisons(frame)
    core = summarize(frame.loc[frame.group.eq("core")], ["label", "model"], METRICS)
    assert core.folds.eq(5).all() and len(core) == 26
    grouped = summarize(
        paired,
        ["group", "variant", "label", "model"],
        (*METRICS, *("delta_" + m for m in METRICS)),
    )
    assert grouped.loc[grouped.group.ne("depth"), "folds"].eq(5).all()
    assert grouped.loc[grouped.group.eq("depth"), "folds"].eq(1).all()
    folder = root / "analysis"
    folder.mkdir(exist_ok=True)
    for name, data in (
        ("all_accounts", frame),
        ("core_summary", core),
        ("paired_accounts", paired),
        ("module_summary", grouped),
    ):
        data.to_csv(folder / f"{name}.csv", index=False)
    write_json(
        folder / "receipt.json",
        dict(
            status="CONDITIONAL_RESEARCH_COMPARISONS_NOT_FINAL_STRATEGY",
            accounts=638,
            core_accounts=130,
            paired_accounts=len(paired),
            integrity_sha256=digest(integrity_path),
            journal_sha256=digest(journal_path),
            source_sha256=digest(__file__),
            files={p.name: digest(p) for p in folder.glob("*.csv")},
            performance_basis="Raw shareholder account after modelled execution and transaction fees; before investor-specific dividend tax",
            overlapping_folds_are_not_independent=True,
            depth_is_single_cut_pilot=True,
            gross_exposure_statistic_excludes_first_20_sessions=True,
            return_statistics_include_initial_build_up=True,
            fees_and_slippage_fields_are_period_totals_not_annualized=True,
            winner_selected=False,
            primary_performance_accepted=False,
            production_approved=False,
            holdout_accessed=False,
        ),
    )
    print("Paired conditional module summaries ready; no strategy selected", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    analyze(parser.parse_args().snapshot)
