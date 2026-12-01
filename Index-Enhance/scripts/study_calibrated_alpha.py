"""Separate ordinal alpha, return calibration and constrained portfolio construction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT, TRADING_YEAR
from enhancement_families import FEATURES, exposures_capped
from research_csi1000_optimizer import ranked, solve_target
from study_strategy_families import summarize
from sweep_index_enhancement import MAX_SHARE, benchmark, load_market, research_replay, signal_rows, target


START = "2020-01-01"
END = "2024-12-31"
RISK_CAP = .008
SIZE_LIMIT = .04
CATALOG = {"B0": (None, "linear"), "F1": ("mix", "original"),
           "ordinal_tilt": ("ordinal", "custom"), "fixed_scale_cone": ("fixed_scale", "custom"),
           "calibrated_cone": ("calibrated", "custom"), "calibrated_size": ("size", "custom"),
           "calibrated_liquidity": ("liquidity", "custom")}
SCORE_RULES = ("ordinal", "value_only", "quality_only", "trend_only", "defensive_only",
               "without_trend", "avoid_weak", "f1_rank_control")
FRONTIER_RULES = ("strict_size", "strict_turnover", "strict_risk", "size_and_turnover", "unshrunk")


def ordinal_scores(x, industry, beta, fit):
    f = dict(zip(FEATURES, x.T, strict=True))

    def median(*columns):
        return np.median(np.column_stack([f[k] for k in columns]), axis=1)

    value = median("earnings", "book", "cash_yield")
    quality = median("quality", "margin", "cash_margin")
    trend = median("momentum", "momentum120", "price_quality")
    defensive = median("low_max_return", "low_residual_risk", "downside")
    panels = np.column_stack([value, quality, trend, defensive])
    f1 = (f["earnings"] + f["quality"] + f["momentum"]) / 3
    proposed = {"ordinal": np.median(panels, axis=1), "value_only": value, "quality_only": quality,
                "trend_only": trend, "defensive_only": defensive, "without_trend": np.median(panels[:, [0, 1, 3]], axis=1),
                "avoid_weak": np.where((panels < 0).sum(axis=1) >= 2, panels.min(axis=1), 0),
                "f1_rank_control": f1}
    scores = {name: ranked(pd.Series(values)) for name, values in proposed.items()}
    return {"mix": f1, **scores, "calibrated": fit}


def ranks_to_bucket(score):
    return np.clip(((score + 1) * 2.5).astype(int), 0, 4)


def bucket_returns(records, labels):
    targets = {day: (end, future) for day, end, _, future in labels}
    report = []
    for day, _, rows, x, H, beta, _, _, _ in records:
        if day not in targets:
            continue
        end, future = targets[day]
        good = np.isfinite(future)
        if good.mean() < .8:
            continue
        b = rows["benchmark_weight"].to_numpy()
        industry = H.argmax(axis=1)
        relative = np.full(len(b), np.nan)
        for k in np.unique(industry[good]):
            known = (industry == k) & good
            relative[known] = future[known] - np.average(future[known], weights=b[known])
        clipped = np.clip(relative, -.15, .15)
        score = ordinal_scores(x, H, beta, None)["ordinal"]
        bucket = ranks_to_bucket(score)
        for k in range(5):
            members = (bucket == k) & good
            if members.any():
                report.append((day, end, k, int(members.sum()), float(clipped[members].mean())))
    return pd.DataFrame(report, columns=["signal_execution_date", "label_end", "bucket", "names", "mean_excess_20d"])


def calibration(history):
    train = history.loc[history["label_end"].lt(START)]
    g = train.groupby("bucket")["mean_excess_20d"]
    means = g.mean()
    stderr = g.std(ddof=1) / np.sqrt(g.count())
    denominator = means ** 2 + stderr ** 2
    shrink = (means ** 2).div(denominator).mask(denominator.eq(0), 0.)
    if len(means) != 5 or not np.isfinite(shrink).all():
        raise ValueError("All five score buckets require observed deviations in the calibration period")
    return pd.DataFrame({"windows": g.count(), "raw_mean": means, "standard_error": stderr,
                         "shrunken_mean": means * shrink})


def optimize(key, signals, b, current, outside, H, beta, L, d, rows, adv, cfg, fee):
    if key in SCORE_RULES:
        score = signals[key]
        w, status = target("neutral", score, b, current, outside, H, beta, L, d, cfg)
        active = exposures_capped(w - b, H, beta)
        risk = np.sqrt(TRADING_YEAR * (np.square(L @ active).sum() + d @ np.square(active)))
        return (b + active * min(1., RISK_CAP / risk) if risk else b + active), status

    score = signals["ordinal"]
    forecast = "raw_mean" if key == "unshrunk" else "shrunken_mean"
    alpha = .01 * score if key == "fixed_scale" else signals["calibrated"][forecast][ranks_to_bucket(score)]
    kwargs = {"active_share_limit": MAX_SHARE, "expected_alpha": alpha, "risk_cap": RISK_CAP}
    if key in ("size", "liquidity"):
        kwargs.update(size_exposure=rows["size"].to_numpy(), size_active_limit=SIZE_LIMIT)
    if key in ("strict_size", "size_and_turnover"):
        kwargs.update(size_exposure=rows["size"].to_numpy(), size_active_limit=.005)
    if key in ("strict_turnover", "size_and_turnover"):
        construction = cfg["construction"]
        constraints = {**construction["equity_constraints"], "one_way_turnover_limit": .02}
        cfg = {**cfg, "construction": {**construction, "equity_constraints": constraints}}
    if key == "strict_risk":
        kwargs["risk_cap"] = .004
    costs = np.full(len(b), fee)
    if key == "liquidity":
        positive = adv[adv > 0]
        median = np.median(positive) if len(positive) else 0.
        ratio = np.divide(median, adv, out=np.full(len(b), 9.), where=adv > 0)
        costs += .0005 * np.sqrt(ratio).clip(.5, 3)
    inp = (b, current, max(outside, 0.), score, H, beta, L, d, cfg, "research_alpha", 1)
    w, status = solve_target(*inp, **kwargs, trade_cost=costs)
    if w is not None:
        return w, status
    recovery, rstatus = solve_target(*inp, **kwargs, trade_cost=costs, restore=True)
    return (b, f"passive_{status}_{rstatus}") if recovery is None else (recovery, f"restored_{status}")


def audit_exposure(book, records):
    frames = []
    for date, _, rows, _, H, beta, _, _, _ in records:
        if date >= START:
            x = rows[["size"]].reset_index().assign(trade_date=date, beta=beta)
            columns = [f"industry_{i}" for i in range(H.shape[1])]
            x[columns] = H
            frames.append(x)
    portfolio = book.merge(pd.concat(frames, ignore_index=True), on=["trade_date", "security_id"], validate="many_to_one")
    a = (portfolio["target_weight"] - portfolio["benchmark_weight"]).to_numpy()
    result = portfolio[["trade_date", "strategy"]].copy()
    for c in ["size", "beta", *columns]:
        result[c] = portfolio[c].to_numpy() * a
    result = result.groupby(["trade_date", "strategy"], as_index=False).sum()
    result["max_industry_gap"] = result[columns].abs().max(axis=1)
    return result.drop(columns=columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ablate", action="store_true", help="Compare fixed rank formulas under the same allocation")
    group.add_argument("--frontier", action="store_true", help="Stress size, risk, turnover and calibration with the same score")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cfg = json.loads((PROJECT / "config/research-v1.json").read_text())
    roster, cov, names, official = benchmark("000852")
    roster = roster.loc[roster["risk_date"].le(END)]
    factors, prices, cal = load_market(roster, replay_start=START, signal_spec=FEATURES)
    cal = cal[cal <= END]
    records, labels = signal_rows(roster, factors, prices, cal, cov, names,
                                  sample_until="2025-01-01", signal_spec=FEATURES)
    bucket_history = bucket_returns(records, labels)
    calibrated = calibration(bucket_history)
    calibrated.to_csv(args.output / "calibration.csv")
    bucket_history.to_csv(args.output / "bucket_returns.csv", index=False)
    catalog = CATALOG
    if args.ablate:
        catalog = {name: CATALOG[name] for name in ("B0", "F1")}
        catalog.update({name: (name, "custom") for name in SCORE_RULES})
    elif args.frontier:
        catalog = {name: CATALOG[name] for name in ("B0", "F1", "calibrated_cone")}
        catalog.update({name: (name, "custom") for name in FRONTIER_RULES})
    fitted = {name: calibrated[name].to_numpy() for name in ("raw_mean", "shrunken_mean")}
    for fee in (10, 20):
        daily, audit, book = research_replay(
            records, prices, cal, official, cfg, catalog, fitted, fee,
            catalog=catalog, replay_start=START, score_builder=ordinal_scores, custom_target=optimize,
        )
        windows = {"2020_2021": (START, "2021-12-31"), "2022_2024": ("2022-01-01", END),
                   "2022_2023": ("2022-01-01", "2023-12-31"), "2024": ("2024-01-01", END)}
        m = pd.concat([summarize(daily, "H00852", *bounds, name) for name, bounds in windows.items()], ignore_index=True)
        out = args.output / f"cost-{fee}"
        out.mkdir()
        m.to_csv(out / "metrics.csv", index=False)
        daily.to_csv(out / "daily.csv", index=False)
        audit.to_csv(out / "rebalance.csv", index=False)
        book.to_parquet(out / "weights.parquet", index=False)
        audit_exposure(book, records).to_csv(out / "target_exposures.csv", index=False)
        print(f"{fee} bp, {len(calibrated)} calibrated buckets and {len(daily)} strategy days", flush=True)
    manifest = {"index": "000852", "training_last_label": bucket_history.loc[bucket_history["label_end"].lt(START), "label_end"].max(),
                "prediction_horizon": 20, "max_tracking_error_annual": RISK_CAP, "size_exposure_limit": SIZE_LIMIT,
                "active_share_limit": MAX_SHARE, "fees_bp": [10, 20], "uses_2025_2026_holdout": False}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
