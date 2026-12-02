"""Independent mixing audit, forecast complementarity and all ensemble ledgers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

from quant_research.close1d_baselines import daily_slices
from quant_research.ingest import ROOT
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from research_review_platform_v35 import require_review_runtime
from research_model_ensemble_v36 import CFG, P, P32, P34, P35, load, outer_raw
from fit_rich_factor_study import write_json
from analyze_framework_review_v35 import metrics, paired_interval
from analyze_portfolio_execution_v34 import canonical_root, extra_case
import analyze_execution_operations as operations


def correlation(matrix):
    x = matrix - matrix.mean(axis=0)
    denominator = np.sqrt((x * x).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return x.T @ x / np.outer(denominator, denominator)


def audit_mixing():
    ctx = np.load(P32 / "inputs/context.npz")
    rows_out = []
    for year in CFG["folds"]:
        rows, first_pred, second_pred, training = [], [], [], []
        for inner in range(2016, year):
            if inner < 2020:
                root = P / f"oof/year_{inner}"
                m = load(root / "manifest.json")
                verify_cached_bundle(root, m)
                checked_file(P32 / "inputs/manifest.json", m["inputs_sha256"])
                if (
                    not m["last_label_known"]
                    < m["training_cutoff_exclusive"]
                    == f"{inner}-01-01"
                ):
                    raise ValueError("OOF base training label clock is invalid")
                a = np.load(root / "predictions.npz")
                ix = a["rows"]
                p, q = a["xgb_final"], a["ridge"]
            else:
                first, a = outer_raw(inner, ["xgb_final", "ridge"])
                ix = np.flatnonzero(
                    (ctx["dates"] >= np.datetime64(f"{inner}-01-01"))
                    & (ctx["dates"] < np.datetime64(f"{inner+1}-01-01"))
                )
                p, q = a["xgb_final"][ix - first], a["ridge"][ix - first]
            rows.append(ix)
            first_pred.append(p)
            second_pred.append(q)
            training.append(np.full(len(ix), np.datetime64(f"{inner}-01-01")))
        ix = np.concatenate(rows)
        train = np.concatenate(training)
        cut = np.datetime64(f"{year}-01-01")
        mask = ctx["dates"][ix] < cut
        for h in [1, 5]:
            mask &= (
                np.isfinite(ctx[f"y{h}"][ix])
                & ~np.isnat(ctx[f"known{h}"][ix])
                & (ctx[f"known{h}"][ix] < cut)
            )
        if (
            len(np.unique(ix)) != len(ix)
            or not (train[mask] <= ctx["dates"][ix[mask]]).all()
        ):
            raise ValueError("Duplicate/future OOF base rows")
        day = pd.Series(ctx["dates"][ix[mask]])
        y = pd.Series(ctx["y5"][ix[mask]])
        target = (y - y.groupby(day).transform("median")).to_numpy()
        count = day.map(day.value_counts()).to_numpy()
        weight = 1 / (day.nunique() * count)
        a, b = np.concatenate(first_pred)[mask], np.concatenate(second_pred)[mask]
        d2 = float(weight @ ((a - b) ** 2))

        def objective(w):
            return float(
                weight @ ((w * a + (1 - w) * b - target) ** 2)
                + 0.1 * d2 * (w - 0.5) ** 2
            )

        oracle = minimize_scalar(
            objective, bounds=(0.1, 0.9), method="bounded", options={"xatol": 1e-12}
        )
        m = load(P / f"fold_{year}/scores/manifest.json")
        actual = m["recipes"]["xr_oof"]["weights"]["xgb_final"]
        if (
            abs(actual - oracle.x) > 1e-6
            or m["meta_fit"]["last_label_known"] >= f"{year}-01-01"
        ):
            raise ValueError("Learned mixing weight/clock failed independent audit")
        rows_out.append(
            dict(
                fold=year,
                xgb_weight=actual,
                ridge_weight=1 - actual,
                oracle_weight=float(oracle.x),
                oof_days=day.nunique(),
                oof_rows=int(mask.sum()),
                last_label_known=m["meta_fit"]["last_label_known"],
                objective=objective(actual),
            )
        )
    pd.DataFrame(rows_out).to_csv(P / "mixing_audit.csv", index=False)
    return rows_out


def forecast_diagnostics():
    fingerprint = dict(
        source=digest(Path(__file__)),
        inputs=digest(P32 / "inputs/manifest.json"),
        scores={
            str(year): digest(P / f"fold_{year}/scores/manifest.json")
            for year in CFG["folds"]
        },
    )
    receipt = P / "prediction_diagnostics_receipt.json"
    if receipt.exists():
        cached = load(receipt)
        if cached["fingerprint"] != fingerprint:
            raise ValueError(
                "Prediction diagnostics changed; use a new diagnostic version"
            )
        for year in CFG["folds"]:
            root = P / f"fold_{year}/scores"
            verify_cached_bundle(root, load(root / "manifest.json"))
        verify_cached_bundle(P, cached)
        return
    ctx = np.load(P32 / "inputs/context.npz")
    recipes = list(CFG["recipes"])
    bases = ["xgb", "ridge", "rf", "extratrees"]
    daily, pairs = [], []
    for year in CFG["folds"]:
        root = P / f"fold_{year}/scores"
        m = load(root / "manifest.json")
        verify_cached_bundle(root, m)
        table = pq.ParquetFile(root / "scores.parquet").read(
            columns=[
                "trade_date",
                "security_id",
                *[n + "_score" for n in recipes],
                *[n + "_raw_score" for n in recipes],
            ]
        )
        dates = table["trade_date"].to_numpy().astype("datetime64[D]")
        im = load(P32 / "inputs/manifest.json")
        first = im["folds"][str(year)]["first"]
        if not np.array_equal(dates, ctx["dates"][first:].astype("datetime64[D]")):
            raise ValueError("Forecast/label keys misaligned")
        actual = ctx["y5"][first:]
        securities = table["security_id"].to_numpy()
        raw = np.column_stack([table[n + "_raw_score"].to_numpy() for n in recipes])
        scored = np.column_stack([table[n + "_score"].to_numpy() for n in recipes])
        for sl in daily_slices(dates):
            valid = np.isfinite(actual[sl])
            if valid.sum() < 30:
                continue
            y = actual[sl][valid]
            target = y - np.median(y)
            r = raw[sl][valid]
            s = scored[sl][valid]
            ranked = rankdata(np.c_[r, s, y], axis=0, method="average")
            z = ranked - ranked.mean(axis=0)
            denominator = np.sqrt((z * z).sum(axis=0))
            with np.errstate(invalid="ignore", divide="ignore"):
                ic = (z[:, :-1].T @ z[:, -1]) / (denominator[:-1] * denominator[-1])
            day = str(dates[sl.start])
            stitched = int(day[:4]) == year
            for i, name in enumerate(recipes):
                top = np.lexsort((securities[sl], -scored[sl, i]))[:200]
                tail = actual[sl][top]
                tail_valid = np.isfinite(tail)
                daily.append(
                    dict(
                        fold=year,
                        date=day,
                        model=name,
                        stitched=stitched,
                        rows=int(valid.sum()),
                        raw_rank_ic=ic[i],
                        selection_rank_ic=ic[len(recipes) + i],
                        mse=float(((r[:, i] - target) ** 2).mean()),
                        prediction_sd=float(r[:, i].std(ddof=0)),
                        top200_excess5d=(
                            float(np.mean(tail[tail_valid]) - y.mean())
                            if tail_valid.any()
                            else np.nan
                        ),
                        top200_label_coverage=float(tail_valid.mean()),
                    )
                )
            base = r[:, [recipes.index(n) for n in bases]]
            predcorr = correlation(rankdata(base, axis=0))
            errors = correlation(base - target[:, None])
            for i, a in enumerate(bases):
                for j, b in enumerate(bases):
                    pairs.append(
                        dict(
                            fold=year,
                            date=day,
                            stitched=stitched,
                            first=a,
                            second=b,
                            prediction_rank_correlation=predcorr[i, j],
                            error_correlation=errors[i, j],
                        )
                    )
        print("Forecast diagnostics", year, flush=True)
    frame = pd.DataFrame(daily)
    frame.to_parquet(P / "daily_prediction_diagnostics.parquet", index=False)
    columns = [
        "raw_rank_ic",
        "selection_rank_ic",
        "mse",
        "prediction_sd",
        "top200_excess5d",
        "top200_label_coverage",
    ]
    frame.groupby(["fold", "model"])[columns].mean().reset_index().to_csv(
        P / "fold_prediction_metrics.csv", index=False
    )
    frame.loc[frame.stitched].groupby("model")[columns].mean().reset_index().to_csv(
        P / "continuous_prediction_metrics.csv", index=False
    )
    pair = pd.DataFrame(pairs)
    pair.groupby(["fold", "first", "second"])[
        ["prediction_rank_correlation", "error_correlation"]
    ].mean().reset_index().to_csv(P / "fold_complementarity.csv", index=False)
    pair.loc[pair.stitched].groupby(["first", "second"])[
        ["prediction_rank_correlation", "error_correlation"]
    ].mean().reset_index().to_csv(P / "continuous_complementarity.csv", index=False)
    files = [
        "daily_prediction_diagnostics.parquet",
        "fold_prediction_metrics.csv",
        "continuous_prediction_metrics.csv",
        "fold_complementarity.csv",
        "continuous_complementarity.csv",
    ]
    write_json(
        receipt,
        dict(
            fingerprint=fingerprint,
            holdout_accessed=False,
            files={name: digest(P / name) for name in files},
        ),
    )


def audit_replay(root):
    m = load(root / "runs/manifest.json")
    verify_cached_bundle(root / "runs", m)
    if m["holdout_accessed"] or m["last_mark"] != "2024-12-31":
        raise ValueError("Sealed boundary crossed")
    design = pd.read_csv(root / "design.csv")
    operations.P, operations.POLICIES, operations.SPREAD_STUDY = (
        root,
        m["portfolios"],
        False,
    )
    tasks = [
        {**r, "variant": "ensemble", "expected_sessions": m["sessions"]}
        for r in design.to_dict("records")
    ]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        checks = list(pool.map(operations.audit_case, tasks))
        extra = list(pool.map(extra_case, [(root, r) for r in tasks]))
    for check in checks:
        check["source_root"] = str(root.relative_to(ROOT))
        check["source_manifest_sha256"] = digest(root / "runs/manifest.json")
    result = (
        pd.read_csv(root / "runs/summary.csv")
        .merge(design, on="strategy", validate="one_to_one")
        .merge(pd.DataFrame(extra), on="strategy", validate="one_to_one")
    )
    return result, checks


def run(predictions_only=False):
    require_review_runtime()
    plan = load(P / "registered_plan.json")
    for name, expected in plan["sources"].items():
        checked_file(ROOT / name, expected)
    mixing = audit_mixing()
    forecast_diagnostics()
    if predictions_only:
        return
    tables, checks = [], []
    for year in CFG["folds"]:
        root = P / f"fold_{year}/backtest"
        r, c = audit_replay(root)
        r["fold"] = year
        tables.append(r)
        checks += c
        for recipe, original in [("xgb", "xgb_final"), ("ridge", "ridge")]:
            old = (
                canonical_root(year)
                / "runs"
                / f"v34_{year}_{original}__joint_cash_volume_impact"
            )
            new = root / "runs" / f"v36_{recipe}__joint_cash_volume_impact"
            for file in ["nav", "positions", "fills", "orders", "sleeves"]:
                a, b = [pd.read_parquet(p / f"{file}.parquet") for p in [old, new]]
                cols = [c for c in a if c != "strategy"]
                pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
        print("Ensemble static audit", year, flush=True)
    static = pd.concat(tables, ignore_index=True)
    static.to_csv(P / "static_results.csv", index=False)
    static.groupby("model")[
        [
            "sharpe",
            "cagr",
            "calmar",
            "max_drawdown",
            "annual_gross_turnover",
            "mean_cash_weight",
        ]
    ].agg(["median", "min", "max"]).to_csv(P / "static_summary.csv")
    root = P / "continuous/backtest"
    continuous, c = audit_replay(root)
    checks += c
    continuous.to_csv(P / "continuous_results.csv", index=False)
    years, fragility, intervals = [], [], []
    daily = {}
    for row in continuous.itertuples():
        n = pd.read_parquet(root / "runs" / row.strategy / "nav.parquet")
        dates = pd.DatetimeIndex(n.trade_date)
        returns = n["return"].to_numpy()
        np.testing.assert_allclose(
            returns,
            n.nav.to_numpy() / np.r_[1e8, n.nav.to_numpy()[:-1]] - 1,
            atol=1e-14,
            rtol=0,
        )
        daily[(row.model, row.allocation, row.execution)] = (dates, returns)
        for year in sorted(set(dates.year)):
            ix = dates.year == year
            years.append(
                dict(
                    model=row.model,
                    allocation=row.allocation,
                    execution=row.execution,
                    year=year,
                    total_return=float(np.prod(1 + returns[ix]) - 1),
                    **metrics(returns[ix], 366 if year % 4 == 0 else 365),
                )
            )
        fragility.append(
            dict(
                model=row.model,
                allocation=row.allocation,
                execution=row.execution,
                sharpe_zero=row.sharpe,
                sharpe_2pct_hurdle=metrics(returns, (dates[-1] - dates[0]).days, 0.02)[
                    "sharpe"
                ],
            )
        )
    for model in ["xgb", "ridge"]:
        original = "xgb_final" if model == "xgb" else model
        for allocation, execution in [
            ("reference", "volume_impact"),
            ("joint_cash", "volume_impact"),
            ("joint_cash", "cautious"),
        ]:
            old = P35 / "runs" / f"v35_{original}__{allocation}_{execution}"
            new = root / "runs" / f"v36_{model}__{allocation}_{execution}"
            for file in ["nav", "positions", "fills", "orders", "sleeves"]:
                a, b = [pd.read_parquet(p / f"{file}.parquet") for p in [old, new]]
                cols = [c for c in a if c != "strategy"]
                pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)
    refdate, ref = daily[("xgb", "joint_cash", "volume_impact")]
    for recipe in CFG["recipes"]:
        if recipe in ["xgb", "ridge", "rf", "extratrees"]:
            continue
        dates, r = daily[(recipe, "joint_cash", "volume_impact")]
        if not dates.equals(refdate):
            raise ValueError("Unpaired daily returns")
        for block in [5, 20, 60]:
            lo, hi = paired_interval(r, ref, block, 2000, 20261202)
            intervals.append(
                dict(model=recipe, block=block, lower=lo, upper=hi, conditional=True)
            )
    pd.DataFrame(years).to_csv(P / "calendar_year_results.csv", index=False)
    pd.DataFrame(fragility).to_csv(P / "hurdle_sensitivity.csv", index=False)
    pd.DataFrame(intervals).to_csv(P / "paired_uncertainty.csv", index=False)
    pd.DataFrame(checks).to_csv(P / "execution_audits.csv", index=False)
    pairs = []
    base = static.loc[static.model.eq("xgb")].set_index("fold")
    for model, g in static.groupby("model"):
        d = g.set_index("fold").sharpe - base.sharpe
        pairs.append(
            dict(
                model=model,
                median_delta=float(d.median()),
                min_delta=float(d.min()),
                max_delta=float(d.max()),
                better_folds=int(d.gt(0).sum()),
            )
        )
    pd.DataFrame(pairs).to_csv(P / "paired_fold_deltas.csv", index=False)
    write_json(
        P / "audit.json",
        dict(
            holdout_accessed=False,
            static_replays=len(static),
            continuous_replays=len(continuous),
            orders=sum(c["orders"] for c in checks),
            fills=sum(c["fills"] for c in checks),
            oof_weights=mixing,
            anchor_ledger_invariance=True,
            registered_plan_sha256=digest(P / "registered_plan.json"),
            analysis_source_sha256=digest(Path(__file__)),
            interpretation="Five overlapping static folds; one continuous account per policy; conditional intervals after extensive prior historical research; no outcome-selected per-year weights.",
            limitation="Rank mixtures alter selection only; raw convex return mixtures still feed QP. Existing PIT/corporate-action/microstructure assumptions remain.",
        ),
    )
    print("Ensemble audits complete: 80 accounts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-only", action="store_true")
    run(parser.parse_args().predictions_only)
