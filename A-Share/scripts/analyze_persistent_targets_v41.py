"""Audit retained targets, source lineage and cash; preserve all 60 parent cases."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import pandas as pd
import numpy as np
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from quant_research.capm_attribution import capm_record
from fit_rich_factor_study import write_json
from research_persistent_targets_v41 import P, CFG, ROOT, load

PARENT = ROOT / "data/processed/a_share_stable_invested_budget_v40"
import analyze_invested_budget_v39 as original
import analyze_execution_operations as operations


def audit_stable_case(task):
    root, row = task
    # The independent parent audit recognizes the inherited sell-first funding
    # contract by this variant token. Keep the actual strategy identity and
    # restore its distinct experimental variant in the returned metrics.
    a, b = original.audit_case((root, {**row, "variant": "capacity_budget_sell_first"}))
    a["variant"] = row["variant"]
    return a, b


def audit_root(root):
    m = load(root / "runs/manifest.json")
    if (
        m["holdout_accessed"]
        or m["last_mark"] != "2024-12-31"
        or m["strategy_count"] != 2
    ):
        raise ValueError("Unsafe stable replay scope")
    verify_cached_bundle(root / "runs", m)
    checked_file(root / "allocator.json", m["allocation_adapter"]["bundle_sha256"])
    operations.P, operations.POLICIES, operations.SPREAD_STUDY = (
        root,
        m["portfolios"],
        False,
    )
    rows = pd.read_csv(root / "design.csv").to_dict("records")
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        out = list(pool.map(audit_stable_case, [(root, r) for r in rows]))
    a = pd.DataFrame([r for r, _ in out])
    checks = [c for _, c in out]
    summary = pd.read_csv(root / "runs/summary.csv").set_index("strategy")
    for r in a.itertuples():
        for name in ["sharpe", "cagr", "calmar", "max_drawdown"]:
            np.testing.assert_allclose(
                getattr(r, name), summary.loc[r.strategy, name], atol=1e-10, rtol=1e-10
            )
    for row in rows:
        folder = root / "runs" / row["strategy"]
        orders = pd.read_parquet(folder / "orders.parquet")
        ages = (
            pd.to_datetime(orders.trade_date) - pd.to_datetime(orders.signal_date)
        ).dt.days
        calendar = pd.DatetimeIndex(
            pd.to_datetime(pd.read_parquet(folder / "nav.parquet").trade_date)
        )
        session_ages = (
            calendar.searchsorted(pd.to_datetime(orders.trade_date))
            - calendar.searchsorted(pd.to_datetime(orders.signal_date), side="right")
            + 1
        )
        if (
            not ages.gt(0).all()
            or not ((session_ages >= 1) & (session_ages <= 5)).all()
        ):
            raise ValueError("Unsafe persistent signal age")
        sleeves = pd.read_parquet(folder / "sleeves.parquet")
        if not (
            pd.to_datetime(sleeves.intent_signal_date).dropna()
            < pd.to_datetime(sleeves.trade_date)[sleeves.intent_signal_date.notna()]
        ).all():
            raise ValueError("Future sleeve intent")
        i = a.index[a.strategy.eq(row["strategy"])][0]
        a.loc[i, "mean_order_signal_age_calendar_days"] = float(ages.mean())
        a.loc[i, "mean_order_signal_age_sessions"] = float(session_ages.mean())
        a.loc[i, "retried_order_count"] = int((session_ages > 1).sum())
        a.loc[i, "max_order_signal_age_calendar_days"] = int(ages.max())
        a.loc[i, "max_order_signal_age_sessions"] = int(session_ages.max())
    return a, checks


def run():
    for name, sha in load(P / "registered_plan.json")["sources"].items():
        checked_file(ROOT / name, sha)
    # v39 used the exact archived code at source commit 8c61ffc. New optional
    # interfaces must not retroactively overwrite its plan or its 48 outcomes.
    for name, sha in load(PARENT / "registered_plan.json")["sources"].items():
        archived = PARENT / "executed_sources" / name
        checked_file(
            archived if Path(name).suffix in [".py", ".yaml"] else ROOT / name, sha
        )
    parent_audit = load(PARENT / "audit.json")
    for name, sha in parent_audit["files"].items():
        checked_file(PARENT / name, sha)
    frames = []
    checks = []
    for year in CFG["folds"]:
        a, c = audit_root(P / f"fold_{year}/backtest")
        a["fold"] = year
        frames.append(a)
        checks += c
    static = pd.concat(frames, ignore_index=True)
    static.drop(columns="cash_reasons").to_csv(P / "static_results.csv", index=False)
    continuous, c = audit_root(P / "continuous/backtest")
    checks += c
    continuous.drop(columns="cash_reasons").to_csv(
        P / "continuous_results.csv", index=False
    )
    write_json(
        P / "cash_reasons.json",
        dict(
            static=static[["strategy", "fold", "cash_reasons"]].to_dict("records"),
            continuous=continuous[["strategy", "cash_reasons"]].to_dict("records"),
        ),
    )
    all_static = pd.concat(
        [
            pd.read_csv(PARENT / "all_static_results.csv"),
            static.drop(columns="cash_reasons"),
        ],
        ignore_index=True,
    )
    all_continuous = pd.concat(
        [
            pd.read_csv(PARENT / "all_continuous_results.csv"),
            continuous.drop(columns="cash_reasons"),
        ],
        ignore_index=True,
    )
    all_static.to_csv(P / "all_static_results.csv", index=False)
    all_continuous.to_csv(P / "all_continuous_results.csv", index=False)
    pairs = []
    for model in CFG["models"]:
        new = static.loc[static.model.eq(model)].set_index("fold")
        for reference in [
            "cash_reference",
            "budget_sell_first",
            "capacity_budget_sell_first",
        ]:
            old = all_static.loc[
                all_static.model.eq(model) & all_static.variant.eq(reference)
            ].set_index("fold")
            delta = new.sharpe - old.sharpe
            pairs.append(
                dict(
                    model=model,
                    reference=reference,
                    median_delta=float(delta.median()),
                    min_delta=float(delta.min()),
                    max_delta=float(delta.max()),
                    better_folds=int(delta.gt(0).sum()),
                )
            )
    pd.DataFrame(pairs).to_csv(P / "paired_folds.csv", index=False)
    benchmark = pd.read_parquet(
        ROOT / "data/a_share_full/benchmark_indices.parquet",
        columns=["trade_date", "instrument_id", "close", "pre_close"],
        filters=[
            ("trade_date", ">=", "2020-01-01"),
            ("trade_date", "<", "2025-01-01"),
            ("instrument_id", "in", ["sh.000905", "sh.000300", "sh.000852"]),
        ],
    )
    benchmark.trade_date = pd.to_datetime(benchmark.trade_date)
    br = benchmark.assign(r=benchmark.close / benchmark.pre_close - 1).pivot(
        index="trade_date", columns="instrument_id", values="r"
    )
    alpha = []
    for row in continuous.itertuples():
        n = pd.read_parquet(P / f"continuous/backtest/runs/{row.strategy}/nav.parquet")
        r = n["return"].to_numpy()
        b = br.reindex(pd.DatetimeIndex(n.trade_date))
        if b.isna().any().any():
            raise ValueError("Missing stable benchmark")
        for sid in br.columns:
            stat = capm_record(
                pd.Series(r[1:]),
                pd.Series(b[sid].to_numpy()[1:]),
                lags=20,
                annualization_days=252,
                confidence_level=0.95,
            )
            alpha.append(
                dict(model=row.model, variant=row.variant, benchmark=sid, **stat)
            )
    pd.DataFrame(alpha).to_csv(P / "alpha_hac.csv", index=False)
    pd.concat(
        [pd.read_csv(PARENT / "all_alpha_hac.csv"), pd.DataFrame(alpha)],
        ignore_index=True,
    ).to_csv(P / "all_alpha_hac.csv", index=False)
    pd.DataFrame(checks).to_csv(P / "execution_audits.csv", index=False)
    if (
        len(static) != 10
        or len(continuous) != 2
        or len(all_static) + len(all_continuous) != 72
    ):
        raise ValueError("Incomplete stable repair matrix")
    files = [
        "static_results.csv",
        "continuous_results.csv",
        "all_static_results.csv",
        "all_continuous_results.csv",
        "paired_folds.csv",
        "alpha_hac.csv",
        "all_alpha_hac.csv",
        "execution_audits.csv",
        "cash_reasons.json",
    ]
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            static_replays=10,
            continuous_replays=2,
            total_including_parent=72,
            orders=sum(c["orders"] for c in checks),
            fills=sum(c["fills"] for c in checks),
            parent_audit_sha256=digest(PARENT / "audit.json"),
            parent_source_commit=CFG["parent_source_commit"],
            plan_sha256=digest(P / "registered_plan.json"),
            analysis_source_sha256=digest(Path(__file__)),
            files={name: digest(P / name) for name in files},
        ),
    )
    print(
        "Persistent targets appended 12 accounts audited; original 60 retained",
        flush=True,
    )


if __name__ == "__main__":
    run()
