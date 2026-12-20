"""Finite, predeclared model changes on 2020-24 only; no test-period access."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from .model import training_mask, date_weights, HGB, COLS
from .signals import score_components
from .ingestion import digest
from .statistics import metrics, bootstrap, holm


CANDIDATES = ["hgb_recent_linear", "ridge_meanloss_l2_001", "hgb_ridge_equal"]


def balanced_recency(dates, fit_date):
    """Each date has equal base mass; oldest -> newest mass rises 0.5 -> 1."""
    d = pd.to_datetime(dates)
    fit = pd.Timestamp(fit_date)
    left = pd.Timestamp(f"{fit.year-4}-01-01")
    if d.min() < left or d.max() >= fit:
        raise ValueError("Recency dates outside training window")
    age = (d - left).dt.total_seconds() / ((fit - left).total_seconds())
    weight = date_weights(dates) * (0.5 + 0.5 * age.to_numpy())
    return weight / weight.mean()


def train(features, scores, output):
    root = Path(features)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training_receipt.json").exists():
        raise FileExistsError("Versioned study already exists")
    spec = dict(
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        development=["2020-01-02", "2024-12-31"],
        candidates=CANDIDATES,
        changed_axes={
            CANDIDATES[
                0
            ]: "date-balanced HGB, linear recency 0.5-1; other HGB settings unchanged",
            CANDIDATES[
                1
            ]: "linear Ridge, weighted mean squared loss + 0.01 L2; same mature labels and X",
            CANDIDATES[
                2
            ]: "equal alpha mixture of frozen HGB baseline and Ridge; no extra amplification",
        },
        selection="Retain baseline unless both development segments improve, full IR improves, TE <=1%, and paired incremental net excess CI lower>0 at block20/60. Development evidence is not independent validation.",
        hyperparameter_search=False,
        holdout_opened=False,
    )
    (out / "spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n"
    )
    paths = [root / f"year={year}/part.parquet" for year in range(2016, 2025)]
    frames = [pd.read_parquet(p) for p in paths]
    data = pd.concat(frames, ignore_index=True)
    for col in ["trade_date", "feature_date", "label_known"]:
        data[col] = data[col].astype("string")
    source = pd.read_parquet(scores)
    source.trade_date = source.trade_date.astype(str)
    outputs = {c: [] for c in CANDIDATES}
    receipts = []
    for year in range(2020, 2025):
        fit = f"{year}-01-01"
        sample = data.loc[training_mask(data, fit)]
        x = sample[COLS].to_numpy(float)
        y = sample.target.to_numpy(float)
        if not len(sample) or not np.isfinite(x).all():
            raise ValueError("Incomplete mature training data")
        w = balanced_recency(sample.trade_date, fit)
        models = {
            CANDIDATES[0]: HistGradientBoostingRegressor(**HGB),
            CANDIDATES[1]: Ridge(alpha=0.01),
        }
        with threadpool_limits(limits=2):
            models[CANDIDATES[0]].fit(x, y, sample_weight=w)
            base = date_weights(sample.trade_date)
            models[CANDIDATES[1]].fit(x, y, sample_weight=base / base.sum())
        print(f"fitted {year}: {len(sample)} mature rows", flush=True)
        predict = data.loc[data.trade_date.str.startswith(str(year))].set_index(
            ["trade_date", "security_id"], verify_integrity=True
        )
        for day, book in source.loc[
            source.trade_date.str.startswith(str(year))
        ].groupby("trade_date", sort=True):
            take = pd.MultiIndex.from_arrays([book.trade_date, book.security_id])
            features_day = predict.reindex(take)
            eligible = features_day.x_eligible.fillna(False).to_numpy(
                bool
            ) & np.isfinite(features_day[COLS].to_numpy(float)).all(axis=1)
            if not features_day.feature_date.dropna().lt(day).all():
                raise ValueError("Noncausal X")
            if (
                not features_day.loc[eligible, "feature_date"]
                .astype(str)
                .to_numpy()
                .tolist()
                == book.loc[eligible, "signal_date"].astype(str).to_numpy().tolist()
            ):
                raise ValueError("Signal clocks differ from frozen baseline")
            vectors = {}
            for c, model in models.items():
                pred = np.full(len(book), np.nan)
                if eligible.any():
                    pred[eligible] = model.predict(
                        features_day.loc[eligible, COLS].to_numpy(float)
                    )
                vectors[c] = score_components(
                    pred, eligible, book.legacy_blend.to_numpy(float)
                )
            for c in CANDIDATES:
                row = book.copy()
                if c == CANDIDATES[2]:
                    ridge = vectors[CANDIDATES[1]]
                    for key in ["alpha_hgb_cardinal", "alpha_hgb_blend_cubic"]:
                        row[key] = 0.5 * (book[key].to_numpy() + ridge[key])
                else:
                    for key in ["alpha_hgb_cardinal", "alpha_hgb_blend_cubic"]:
                        row[key] = vectors[c][key]
                row["source_model_fit_date"] = fit
                row["candidate_id"] = c
                outputs[c].append(row)
        receipts.append(
            dict(
                fit_date=fit,
                training_rows=len(sample),
                training_dates=sample.trade_date.nunique(),
                last_label_known=str(sample.label_known.max()),
                first_training_day=str(sample.trade_date.min()),
                last_training_day=str(sample.trade_date.max()),
                mean_weight=float(w.mean()),
                max_weight=float(w.max()),
                min_weight=float(w.min()),
            )
        )
    saved = {}
    for c, parts in outputs.items():
        p = out / (c + ".parquet")
        q = pd.concat(parts, ignore_index=True)
        q.to_parquet(p, index=False)
        saved[c] = dict(rows=len(q), sha256=digest(p))
    receipt = dict(
        models_fitted=10,
        holdout_opened=False,
        folds=receipts,
        outputs=saved,
        feature_partitions=[
            dict(year=y, sha256=digest(p)) for y, p in zip(range(2016, 2025), paths)
        ],
        frozen_scores_sha256=digest(scores),
    )
    (out / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def replay(inputs, quotes, master, models, output):
    from .experiment import run

    folder = Path(models)
    receipt = json.loads((folder / "training_receipt.json").read_text())
    for candidate in CANDIDATES:
        path = folder / (candidate + ".parquet")
        if digest(path) != receipt["outputs"][candidate]["sha256"]:
            raise ValueError("Changed frozen model scores")
        run(
            inputs,
            quotes,
            master,
            Path(output) / candidate,
            score_override=path,
            candidate_id=candidate,
        )


def evaluate(features, scores, baseline, experiments, models, output):
    """Evaluation reads mature development outcomes; never feeds them back to fit."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(baseline, float_precision="round_trip")
    base = old.loc[old.strategy.eq("hgb_mean_fee_only")].reset_index(drop=True)
    passive = old.loc[old.strategy.eq("passive_fee_only")].reset_index(drop=True)
    labels = pd.concat(
        [
            pd.read_parquet(
                Path(features) / f"year={y}/part.parquet",
                columns=["trade_date", "security_id", "open5d"],
            )
            for y in range(2020, 2025)
        ],
        ignore_index=True,
    )
    labels.trade_date = labels.trade_date.astype(str)
    rows = []
    comparison = []
    daily = []
    ic_rows = []
    ic_daily = []
    windows = [
        ("development", "2020", "2025"),
        ("early_development", "2020", "2023"),
        ("later_development", "2023", "2025"),
    ]
    for candidate in ["frozen_hgb_baseline", *CANDIDATES]:
        if candidate == "frozen_hgb_baseline":
            series = base
            scorefile = Path(scores)
        else:
            d = pd.read_csv(
                Path(experiments) / candidate / "daily.csv",
                float_precision="round_trip",
            )
            series = d.loc[d.strategy.eq("hgb_mean_fee_only")].reset_index(drop=True)
            if list(series.trade_date) != list(base.trade_date):
                raise ValueError("Unpaired development calendar")
            scorefile = Path(models) / (candidate + ".parquet")
            daily.append(series.assign(strategy=candidate))
            comparison.append(
                dict(
                    candidate=candidate,
                    incremental_net_annual=metrics(series, base)[
                        "geometric_net_active"
                    ],
                    blocks=[bootstrap(series, base, n) for n in [20, 60]],
                )
            )
        for window, lo, hi in windows:
            take = series.trade_date.ge(lo) & series.trade_date.lt(hi)
            rows.append(
                dict(
                    candidate=candidate,
                    window=window,
                    **metrics(series.loc[take], passive.loc[take]),
                )
            )
        book = pd.read_parquet(scorefile)
        book.trade_date = book.trade_date.astype(str)
        book["alpha"] = 0.5 * (book.alpha_hgb_cardinal + book.alpha_hgb_blend_cubic)
        merged = book[["trade_date", "security_id", "alpha"]].merge(
            labels, on=["trade_date", "security_id"], validate="one_to_one"
        )
        observations = []
        for day, g in merged.groupby("trade_date"):
            usable = g.loc[np.isfinite(g.alpha) & np.isfinite(g.open5d)]
            if len(usable) > 100:
                observations.append(
                    dict(
                        candidate=candidate,
                        trade_date=day,
                        rank_ic=usable.alpha.rank().corr(usable.open5d.rank()),
                        stocks=len(usable),
                    )
                )
        ic_daily.extend(observations)
        frame = pd.DataFrame(observations)
        for window, lo, hi in windows:
            part = frame.loc[frame.trade_date.ge(lo) & frame.trade_date.lt(hi)]
            ic_rows.append(
                dict(
                    candidate=candidate,
                    window=window,
                    dates=len(part),
                    mean_rank_ic=part.rank_ic.mean(),
                    median_rank_ic=part.rank_ic.median(),
                    mean_label_stocks=part.stocks.mean(),
                )
            )
    table = pd.DataFrame(rows)
    adjusted = holm(
        [
            max(x["net_positive_centered_one_sided_p"] for x in c["blocks"])
            for c in comparison
        ]
    )
    for c, pvalue in zip(comparison, adjusted):
        item = table.loc[table.candidate.eq(c["candidate"])].set_index("window")
        reference = table.loc[table.candidate.eq("frozen_hgb_baseline")].set_index(
            "window"
        )
        c["holm_adjusted_p"] = float(pvalue)
        c["incremental_ci_lower_positive_both"] = all(
            x["geometric_net_active_ci95"][0] > 0 for x in c["blocks"]
        )
        c["replace_baseline"] = bool(
            c["incremental_ci_lower_positive_both"]
            and pvalue <= 0.05
            and item.loc["development", "active_ir"]
            > reference.loc["development", "active_ir"]
            and item.loc["development", "realized_annual_te"] <= 0.01
            and all(
                item.loc[w, "geometric_net_active"]
                > reference.loc[w, "geometric_net_active"]
                for w in ["early_development", "later_development"]
            )
        )
    table.to_csv(out / "metrics.csv", index=False)
    pd.concat(daily, ignore_index=True).to_csv(out / "daily.csv", index=False)
    pd.DataFrame(ic_rows).to_csv(out / "rank_ic.csv", index=False)
    pd.DataFrame(ic_daily).to_csv(out / "rank_ic_daily.csv", index=False)
    result = dict(
        baseline_retained=not any(c["replace_baseline"] for c in comparison),
        comparisons=comparison,
        holdout_opened=False,
        interpretation="Descriptive development comparisons after prior selection; not independent validation",
    )
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["train", "replay", "evaluate"], default="train")
    for key in [
        "features",
        "scores",
        "inputs",
        "quotes",
        "master",
        "models",
        "baseline",
        "experiments",
    ]:
        p.add_argument("--" + key)
    p.add_argument("--output", required=True)
    args = vars(p.parse_args())
    stage = args.pop("stage")
    keys = {
        "train": ["features", "scores", "output"],
        "replay": ["inputs", "quotes", "master", "models", "output"],
        "evaluate": [
            "features",
            "scores",
            "baseline",
            "experiments",
            "models",
            "output",
        ],
    }[stage]
    if any(args[k] is None for k in keys):
        p.error(
            "Missing stage inputs: " + ", ".join(k for k in keys if args[k] is None)
        )
    {"train": train, "replay": replay, "evaluate": evaluate}[stage](
        **{k: args[k] for k in keys}
    )


if __name__ == "__main__":
    main()
