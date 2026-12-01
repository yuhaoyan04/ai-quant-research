"""Training fit, ranking churn, top-tail labels and realized-holdings diagnostics."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from quant_research.close1d_baselines import (
    daily_slices,
    spearman_columns,
    training_targets,
)
from quant_research.research_boundary import (
    require_sealed_research_policy,
    assert_research_dates,
)
from quant_research.experiment_registry import sha256_file as sha
from quant_research.score_stability import causal_rank_smooth
from build_close5d_sharpe_scores import ranks
from fit_model_attribution import (
    P,
    PARENT,
    CFG,
    CONTROLS,
    load_prediction,
    ROOT,
    write_json,
)


def references():
    receipt = P / "reference_diagnostics.json"
    fp = dict(
        protocol_sha256=sha(P / "protocol.json"), source_sha256=sha(Path(__file__))
    )
    if receipt.exists():
        r = json.loads(receipt.read_text())
        assert (
            r["fingerprint"] == fp
            and sha(P / "reference_training_predictions.npz") == r["sha256"]
        )
        return
    require_sealed_research_policy(CFG)
    protocol = json.loads((P / "protocol.json").read_text())
    indices = np.load(P / "training_sample_indices.npy")
    allx = np.load(PARENT / "inputs/train.npy")
    x = allx[indices].copy()
    del allx
    ctx = np.load(PARENT / "inputs/context.npz")
    target = training_targets(ctx["y"], ctx["dates"], "demeaned")[indices]
    dates = ctx["dates"][indices]
    assert_research_dates(dates, end="2020-01-01")
    out = dict(target=target, dates=dates, indices=indices)
    for name in CONTROLS:
        root = (
            ROOT / "data/processed/a_share_platform_study_v28"
            if name.startswith("base_")
            else PARENT
        )
        receipt_model = json.loads((root / "fit_cache" / f"{name}.json").read_text())
        path = root / "models" / f"{name}.joblib"
        assert sha(path) == receipt_model["model_sha256"]
        model = joblib.load(path)
        pool = name.split("_")[0]
        cols = [protocol["pools"]["full"].index(n) for n in protocol["pools"][pool]]
        with threadpool_limits(limits=16):
            out[name] = model.predict(np.take(x, cols, axis=1))
        assert np.isfinite(out[name]).all()
        print("Reference training diagnostic", name, flush=True)
    np.savez(P / "reference_training_predictions.npz", **out)
    write_json(
        receipt,
        dict(
            fingerprint=fp,
            sha256=sha(P / "reference_training_predictions.npz"),
            rows=len(target),
            holdout_accessed=False,
        ),
    )


def all_signals():
    receipt = P / "signal_diagnostics.json"
    fp = dict(
        protocol_sha256=sha(P / "protocol.json"),
        source_sha256=sha(Path(__file__)),
        scores_sha256=sha(P / "scores/manifest.json"),
    )
    if receipt.exists():
        r = json.loads(receipt.read_text())
        assert r["fingerprint"] == fp
        for name, h in r["files"].items():
            assert sha(P / name) == h
        return
    references()
    require_sealed_research_policy(CFG)
    protocol = json.loads((P / "protocol.json").read_text())
    keys = pq.ParquetFile(PARENT / "inputs/test_keys.parquet").read()
    dates = keys["trade_date"].to_numpy()
    codes = keys["security_id"].to_numpy()
    y = keys["y"].to_numpy()
    assert_research_dates(dates)
    matrix = pq.ParquetFile(P / "scores/fitted/scores.parquet").read()
    names = [k[:-6] for k in matrix.column_names if k.endswith("_score")]
    raw = {
        n: ranks(load_prediction(n), dates)
        for n in CONTROLS + [j["name"] for j in protocol["jobs"]]
    }
    for n in CFG["smoothing"]["apply_to"]:
        raw[n + "_smooth"] = causal_rank_smooth(
            raw[n], dates, codes, CFG["smoothing"]["weights"]
        )
    raw["full_fixed_ensemble"] = np.mean(
        [raw[n] for n in ["full_xgboost", "full_columns20", "full_guarded"]], axis=0
    )
    previous_frame = pd.DataFrame(
        dict(
            security=codes,
            session=np.unique(dates, return_inverse=True)[1],
            row=np.arange(len(dates)),
        )
    )
    shifted = previous_frame.groupby("security", sort=False)[["session", "row"]].shift(
        1
    )
    consecutive = (previous_frame.session - shifted.session).eq(1).to_numpy()
    prev = shifted.row.fillna(0).to_numpy(dtype=int)
    rows = []
    rng = np.random.default_rng(CFG["diagnostics"]["random_seed"])
    samples = []
    centered = y.copy()
    for day in daily_slices(dates):
        valid = np.flatnonzero(np.isfinite(y[day]))
        n = len(valid)
        if n:
            centered[day] -= np.median(y[day][valid])
            samples.extend(
                (day.start + rng.choice(valid, min(64, n), replace=False)).tolist()
            )
    sample = np.asarray(samples, dtype=int)
    np.save(P / "research_diagnostic_sample_indices.npy", sample)
    fit_rows = []
    train = np.load(P / "reference_training_predictions.npz")
    train_target = train["target"]
    train_dates = train["dates"]
    for name in names:
        score = matrix[name + "_score"].to_numpy()
        fr = ranks(score, dates)
        r = raw[name]
        last_top = None
        for d in daily_slices(dates):
            valid = np.isfinite(y[d])
            two = np.column_stack([r[d], score[d]])[valid]
            ic = spearman_columns(two, y[d][valid], 30)
            # Rank before observing any future-label availability. Labels are evaluated afterward.
            top = np.lexsort((codes[d], -score[d]))[:200]
            members = set(codes[d][top])
            selected = y[d][top]
            finite = np.isfinite(selected)
            same = consecutive[d]
            a = fr[d][same]
            b = fr[prev[d][same]]
            corr = (
                float(np.corrcoef(a, b)[0, 1])
                if same.sum() > 30 and a.std() > 0 and b.std() > 0
                else np.nan
            )
            rows.append(
                dict(
                    model=name,
                    date=dates[d.start],
                    raw_rank_ic=ic[0],
                    final_rank_ic=ic[1],
                    consecutive_rank_correlation=corr,
                    absolute_percentile_change=(
                        float(np.mean(abs(a - b)) / 2) if len(a) else np.nan
                    ),
                    top200_retention=(
                        len(members & last_top) / 200
                        if last_top is not None
                        else np.nan
                    ),
                    top200_label_coverage=(
                        float(finite.mean()) if valid.any() else np.nan
                    ),
                    top200_future_return=(
                        float(np.mean(selected[finite])) if finite.any() else np.nan
                    ),
                    top200_label_spread=(
                        float(np.mean(selected[finite]) - np.median(y[d][valid]))
                        if finite.any()
                        else np.nan
                    ),
                )
            )
            last_top = members
        if name.endswith("_smooth") or name == "full_fixed_ensemble":
            continue
        if name in CONTROLS:
            train_pred = train[name]
        else:
            with np.load(P / "fit_cache" / f"{name}.npz") as archive:
                train_pred = archive["training_sample_prediction"]
        assert len(train_pred) == len(train_target)
        train_ic = np.array(
            [
                spearman_columns(train_pred[d, None], train_target[d], 30)[0]
                for d in daily_slices(train_dates)
            ]
        )
        pred = load_prediction(name)
        zero = np.mean(centered[sample] ** 2)
        mse = np.mean((pred[sample] - centered[sample]) ** 2)
        fit_rows.append(
            dict(
                model=name,
                train_sample_rows=len(train_target),
                train_sample_mean_ic=float(np.nanmean(train_ic)),
                train_sample_mse=float(np.mean((train_pred - train_target) ** 2)),
                train_sample_mse_skill=float(
                    1
                    - np.mean((train_pred - train_target) ** 2)
                    / np.mean(train_target**2)
                ),
                research_sample_rows=len(sample),
                research_sample_mse=float(mse),
                research_sample_mse_skill=float(1 - mse / zero),
            )
        )
        print("Signal diagnostics", name, flush=True)
    daily = pd.DataFrame(rows)
    daily.to_parquet(P / "signal_daily_diagnostics.parquet", index=False)
    summary = daily.groupby("model", sort=False).mean(numeric_only=True)
    summary["top200_candidate_one_way_turnover"] = 1 - summary.top200_retention
    summary.to_csv(P / "signal_diagnostics.csv")
    byyear = (
        daily.assign(year=pd.to_datetime(daily.date).dt.year)
        .groupby(["model", "year"])
        .mean(numeric_only=True)
    )
    byyear.to_csv(P / "signal_diagnostics_by_year.csv")
    pd.DataFrame(fit_rows).to_csv(P / "fit_generalization_diagnostics.csv", index=False)
    # Independent per-stock dictionaries, not the production group-shift implementation.
    calendar = {day: i for i, day in enumerate(np.unique(dates))}
    chosen = np.unique(codes)[:: max(1, len(np.unique(codes)) // 8)][:8]
    mask = np.isin(codes, chosen)
    checked = 0
    for name in CFG["smoothing"]["apply_to"]:
        score = raw[name]
        actual = raw[name + "_smooth"][mask]
        history = {}
        expected = []
        for sid, date, value in zip(codes[mask], dates[mask], score[mask], strict=True):
            t = calendar[date]
            prior = history.setdefault(sid, {})
            weights = CFG["smoothing"]["weights"]
            num = weights[0] * value
            den = weights[0]
            for lag in (1, 2):
                if t - lag in prior:
                    num += weights[lag] * prior[t - lag]
                    den += weights[lag]
            expected.append(num / den)
            prior[t] = value
        np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)
        checked += len(expected)
    files = [
        "signal_daily_diagnostics.parquet",
        "signal_diagnostics.csv",
        "signal_diagnostics_by_year.csv",
        "fit_generalization_diagnostics.csv",
        "research_diagnostic_sample_indices.npy",
    ]
    write_json(
        receipt,
        dict(
            fingerprint=fp,
            files={n: sha(P / n) for n in files},
            independent_causal_smoothing_rows=checked,
            rank_before_target_filter=True,
            holdout_accessed=False,
            explanatory_only=True,
        ),
    )


def holdings():
    results = pd.read_csv(P / "comparison.csv")
    locations = {
        case.name: case
        for study in [
            ROOT / "data/processed/a_share_platform_study_v28/backtest_full_v2",
            PARENT / "backtest",
            P / "backtest",
        ]
        for parent in study.glob("batch_*/runs")
        for case in parent.iterdir()
        if case.is_dir()
    }
    baseline = results.loc[
        (results.model == "base_xgboost") & results.variant.eq("reference")
    ].iloc[0]
    base_path = locations[baseline.strategy]
    base = pd.read_parquet(
        base_path / "positions.parquet",
        columns=["trade_date", "security_id", "market_value"],
    )
    bn = pd.read_parquet(base_path / "nav.parquet").set_index("trade_date")
    base["account_weight"] = base.market_value / base.trade_date.map(bn.nav)
    base["stock_weight"] = base.market_value / base.groupby(
        "trade_date"
    ).market_value.transform("sum")
    rows = []
    cost = []
    for result in results.itertuples():
        path = locations[result.strategy]
        n = pd.read_parquet(path / "nav.parquet")
        den = n.nav.shift(1).fillna(result.initial_cash_cny)
        fee = n.fees / den
        slip = n.modeled_slippage / den
        shadow = n["return"] + fee + slip
        cost.append(
            dict(
                model=result.model,
                variant=result.variant,
                strategy=result.strategy,
                annual_fee_return_drag=252 * fee.mean(),
                annual_slippage_return_drag=252 * slip.mean(),
                frozen_holdings_cost_addback_sharpe=np.sqrt(252)
                * shadow.mean()
                / shadow.std(ddof=1),
            )
        )
        if result.variant != "reference":
            continue
        pos = pd.read_parquet(
            path / "positions.parquet",
            columns=["trade_date", "security_id", "market_value"],
        )
        nav = n.set_index("trade_date")
        pos["account_weight"] = pos.market_value / pos.trade_date.map(nav.nav)
        pos["stock_weight"] = pos.market_value / pos.groupby(
            "trade_date"
        ).market_value.transform("sum")
        both = base.merge(
            pos,
            on=["trade_date", "security_id"],
            how="outer",
            suffixes=("_base", "_candidate"),
        ).fillna(0)
        overlaps = np.minimum(both.stock_weight_base, both.stock_weight_candidate)
        overlap = overlaps.groupby(both.trade_date).sum()
        l1 = (
            abs(both.account_weight_base - both.account_weight_candidate)
            .groupby(both.trade_date)
            .sum()
        )
        cash = nav.cash / nav.nav
        bc = bn.cash / bn.nav
        rows.append(
            dict(
                model=result.model,
                reference="base_xgboost",
                mean_stock_normalized_overlap=overlap.mean(),
                mean_account_one_way_weight_difference=(
                    (l1.reindex(nav.index, fill_value=0) + abs(cash - bc)) / 2
                ).mean(),
                mean_cash_weight=cash.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(P / "holding_overlap.csv", index=False)
    pd.DataFrame(cost).to_csv(P / "realized_cost_diagnostics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase", choices=["references", "signals", "holdings", "all"], default="all"
    )
    a = p.parse_args()
    if a.phase in ["references", "all"]:
        references()
    if a.phase in ["signals", "all"]:
        all_signals()
    if a.phase in ["holdings", "all"]:
        holdings()
