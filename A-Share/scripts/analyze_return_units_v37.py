"""Audit the diagnostic-driven 42-case follow-up separately from the parent."""

from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.research_review import checked_file, digest
from research_return_units_v37 import CFG, P, PARENT, load
from analyze_advanced_pipeline_v37 import audit_root
from analyze_framework_review_v35 import metrics, paired_interval
from fit_rich_factor_study import write_json


def run():
    plan = load(P / "registered_plan.json")
    from quant_research.ingest import ROOT

    for name, sha in plan["sources"].items():
        checked_file(ROOT / name, sha)
    frames = []
    checks = []
    for year in CFG["folds"]:
        root = P / f"fold_{year}/backtest"
        r, c = audit_root(root)
        r["fold"] = year
        frames.append(r)
        checks += c
        actual = load(root / "runs/manifest.json")["portfolios"]
        parent = load(PARENT / f"fold_{year}/backtest/runs/manifest.json")["portfolios"]
        for key, policy in actual.items():
            if policy["qp_alpha_shrinkage"] != 1.0:
                raise ValueError("Follow-up has wrong return coefficient")
            for field in policy:
                if (
                    field != "qp_alpha_shrinkage"
                    and policy[field] != parent[key][field]
                ):
                    raise ValueError(f"Undeclared follow-up change: {field}")
    static = pd.concat(frames, ignore_index=True)
    static.to_csv(P / "static_results.csv", index=False)
    continuous, c = audit_root(P / "continuous/backtest")
    checks += c
    continuous.to_csv(P / "continuous_results.csv", index=False)
    parent_static = pd.read_csv(PARENT / "static_results.csv")
    reference = parent_static.loc[
        parent_static.model.eq("xgb") & parent_static.allocation.eq("legacy")
    ].set_index("fold")
    pairs = []
    for (model, allocation), g in static.groupby(["model", "allocation"]):
        comparison = parent_static.loc[
            parent_static.model.eq(model) & parent_static.allocation.eq(allocation)
        ].set_index("fold")
        new = g.set_index("fold")
        for name, base in [("matching_parent", comparison), ("frozen_xgb", reference)]:
            delta = new.sharpe - base.sharpe
            pairs.append(
                dict(
                    model=model,
                    allocation=allocation,
                    reference=name,
                    median_delta=float(delta.median()),
                    min_delta=float(delta.min()),
                    max_delta=float(delta.max()),
                    better_folds=int(delta.gt(0).sum()),
                )
            )
    pd.DataFrame(pairs).to_csv(P / "paired_fold_deltas.csv", index=False)
    hurdles = []
    intervals = []
    root = P / "continuous/backtest/runs"
    baseline = pd.read_parquet(
        PARENT / "continuous/backtest/runs/v37_xgb__legacy_volume_impact/nav.parquet"
    )
    for row in continuous.itertuples():
        n = pd.read_parquet(root / row.strategy / "nav.parquet")
        d = pd.DatetimeIndex(n.trade_date)
        r = n["return"].to_numpy()
        hurdles.append(
            dict(
                model=row.model,
                allocation=row.allocation,
                execution=row.execution,
                sharpe_zero=row.sharpe,
                sharpe_2pct=metrics(r, (d[-1] - d[0]).days, 0.02)["sharpe"],
                realized_volatility=float(r.std(ddof=1) * np.sqrt(252)),
            )
        )
        if row.model == "xgb_curve" and row.execution == "volume_impact":
            if not pd.DatetimeIndex(baseline.trade_date).equals(d):
                raise ValueError("Unpaired follow-up dates")
            for block in [5, 20, 60]:
                lo, hi = paired_interval(
                    r, baseline["return"].to_numpy(), block, 2000, 20261202
                )
                intervals.append(
                    dict(
                        model=row.model,
                        allocation=row.allocation,
                        block=block,
                        lower=lo,
                        upper=hi,
                        conditional=True,
                    )
                )
    pd.DataFrame(hurdles).to_csv(P / "hurdle_sensitivity.csv", index=False)
    pd.DataFrame(intervals).to_csv(P / "paired_uncertainty.csv", index=False)
    pd.DataFrame(checks).to_csv(P / "execution_audits.csv", index=False)
    if len(static) != 30 or len(continuous) != 12:
        raise ValueError("Incomplete return-unit follow-up")
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            static_replays=30,
            continuous_replays=12,
            registration_scope="Additional study motivated by initial diagnostics/results; not retrospectively preregistered with the parent.",
            only_policy_change="Calibrated stock alpha shrinkage 0.25 -> 1.0; same market coefficient, risk, fees, bars, cash and constraints.",
            orders=sum(c["orders"] for c in checks),
            fills=sum(c["fills"] for c in checks),
            source_sha256=digest(Path(__file__)),
            plan_sha256=digest(P / "registered_plan.json"),
            files={p.name: digest(p) for p in P.glob("*.csv")},
        ),
    )
    print("Return-unit follow-up audit complete: 42 accounts", flush=True)


if __name__ == "__main__":
    run()
