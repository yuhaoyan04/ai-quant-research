"""Run a fixed, risk-matched comparison of public enhanced-index strategy families."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_enhancement import ADAPTIVE, adaptive_targets, temporal_model
from build_factor_risk import PROJECT, TRADING_YEAR
from enhancement_families import CATALOG, FEATURES, base_scores, build_targets, model_set
from summarize_enhancement_studies import EARLY, RECENT, block_indices
from sweep_index_enhancement import benchmark, load_market, research_replay, signal_rows


TRAIN_END = "2021-01-01"
VALIDATION = ("2021-01-01", "2021-12-31")
END = "2026-11-25"
REFERENCES = {"000852": "H00852", "000905": "H00905", "000300": "H00300"}


def prepare(index, start, label_until):
    roster, cov, factors, official = benchmark(index)
    inputs, quotes, cal = load_market(roster, replay_start=start, signal_spec=FEATURES, include_previous_year=True)
    records, labels = signal_rows(roster, inputs, quotes, cal, cov, factors, sample_until=label_until, signal_spec=FEATURES)
    return records, labels, quotes, cal, official


def summarize(daily, reference, start, end, label, *, extra_references=()):
    dates = daily.loc[daily["trade_date"].between(start, end)]
    wide = dates.pivot(index="trade_date", columns="strategy", values="net_return")
    if wide.isna().any().any():
        raise ValueError("All candidates must share the same evaluation dates")
    wide[reference] = dates.groupby("trade_date")["official_return"].first()
    ret = wide.to_numpy()
    logret = np.log1p(ret)
    choices = [name for name in wide.columns if name not in {"B0", "F1", reference}]
    boot = block_indices(len(wide))
    output = []
    references = ("B0", "F1", reference, *extra_references)
    for strategy in ("B0", "F1", *choices):
        col = wide.columns.get_loc(strategy)
        a = ret[:, col]
        path = np.r_[1., np.cumprod(1 + a)]
        drawdown = 1 - np.min(path / np.maximum.accumulate(path))
        annual_return = np.expm1(TRADING_YEAR * logret[:, col].mean())
        annual_volatility = np.sqrt(TRADING_YEAR) * a.std(ddof=1)
        trades = dates.loc[dates["strategy"].eq(strategy)]
        for benchmark_id in references:
            if strategy == benchmark_id:
                continue
            j = wide.columns.get_loc(benchmark_id)
            delta = a - ret[:, j]
            spread = logret[:, col] - logret[:, j]
            draws = spread[boot].mean(axis=1)
            log_mean = spread.mean()
            lo, hi = np.expm1(TRADING_YEAR * np.quantile(draws, [.025, .975]))
            p = (1 + np.count_nonzero(np.abs(draws - log_mean) >= abs(log_mean))) / (len(draws) + 1)
            te = np.sqrt(TRADING_YEAR) * delta.std(ddof=1)
            output.append({
                "window": label, "start": wide.index[0], "end": wide.index[-1], "days": len(wide),
                "strategy": strategy, "reference": benchmark_id, "net_excess_annual": np.expm1(TRADING_YEAR * log_mean),
                "te_annual": te, "active_sharpe": (TRADING_YEAR * delta.mean()) / te if te else np.nan,
                "net_excess_ci_lower": lo, "net_excess_ci_upper": hi, "p_two_sided": p,
                "annual_return": annual_return, "annual_volatility": annual_volatility,
                "sharpe_rf0": TRADING_YEAR * a.mean() / annual_volatility if annual_volatility else np.nan,
                "max_drawdown": -drawdown, "calmar": annual_return / drawdown if drawdown else np.nan,
                "turnover_annual": TRADING_YEAR * trades["turnover_one_way"].mean(),
            })
    result = pd.DataFrame(output)
    for reference_id in references:
        mask = result["strategy"].isin(choices) & result["reference"].eq(reference_id)
        p = result.loc[mask, "p_two_sided"].sort_values()
        adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p.to_numpy()).clip(max=1)
        result.loc[p.index, "holm_p"] = adjusted
    return result


def validation_pick(metrics):
    m = metrics.loc[metrics["reference"].isin(["B0", "F1"]) & ~metrics["strategy"].isin(["B0", "F1"])]
    rank = m.pivot(index="strategy", columns="reference", values="active_sharpe").min(axis=1)
    return rank.sort_values(ascending=False, kind="stable").index[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", choices=list(REFERENCES), default="000852")
    parser.add_argument("--freeze", type=Path, help="Read the winner from the primary index's validation specification")
    parser.add_argument("--adaptive", action="store_true", help="Run the temporal and adaptive strategy panel")
    args = parser.parse_args()
    if args.index != "000852" and not args.freeze:
        parser.error("A primary-index selection is required for transfer")
    args.output.mkdir(parents=True)
    cfg = json.loads((PROJECT / "config/research-v1.json").read_text())
    freeze = json.loads(args.freeze.read_text()) if args.freeze else None
    records, labels, quotes, cal, official = prepare("000852", TRAIN_END, END if not freeze else TRAIN_END)
    if args.adaptive:
        models, count, last = temporal_model(records, labels)
        catalog = ADAPTIVE
    else:
        models, count, last = model_set([entry for entry in labels if entry[1] < TRAIN_END])
        catalog = CATALOG
    if freeze:
        del records, labels, quotes, cal
        start = "2024-01-01"
        records, labels, quotes, cal, official = prepare(args.index, start, END)
        selected = freeze["selected_on_2021"]
        windows = {"test_recent": RECENT, "2025": ("2025-01-01", "2025-12-31"), "2026": ("2026-01-01", END)}
    else:
        start = TRAIN_END
        selected = None
        windows = {"validation": VALIDATION, "test_early": EARLY, "test_recent": RECENT,
                   "2025": ("2025-01-01", "2025-12-31"), "2026": ("2026-01-01", END)}
    targets = adaptive_targets(records, labels, models, start) if args.adaptive else build_targets(records, labels, quotes, cal, models, start)
    print(f"{args.index}: prepared targets on {len(targets)} dates", flush=True)
    for fee in (10, 20):
        daily, audit, weights = research_replay(
            records, quotes, cal, official, cfg, catalog, None, fee, catalog=catalog,
            replay_start=start, score_builder=base_scores, prepared_active=targets,
        )
        m = pd.concat([summarize(daily, REFERENCES[args.index], *dates, name) for name, dates in windows.items()],
                      ignore_index=True)
        if selected is None:
            selected = validation_pick(m.loc[m["window"].eq("validation")])
        out = args.output / f"cost-{fee}"
        out.mkdir()
        audit.to_csv(out / "rebalance.csv", index=False)
        weights.to_parquet(out / "weights.parquet", index=False)
        daily.to_csv(out / "daily.csv", index=False)
        m.to_csv(out / "metrics.csv", index=False)
        print(args.index, fee, selected, flush=True)
        if fee == 10:
            meta = {
                "index": args.index, "selected_on_2021": selected,
                "labelled_training_months": count, "last_model_label_date": last,
                "windows": windows, "locked_methods": list(catalog),
                "selection_rule": "highest minimum 2021 active Sharpe versus B0 and F1",
                "validation_index": "000852", "conditional_archived_baskets": True,
                "max_forecast_risk": "F1 rebalance risk forecast",
            }
            (args.output / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
