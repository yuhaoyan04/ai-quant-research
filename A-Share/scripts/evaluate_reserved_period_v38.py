"""One authorized, fixed-recipe 2025/2026 evaluation; never fit held-out labels."""

from pathlib import Path
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
import shutil
import warnings
import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from threadpoolctl import threadpool_limits

from quant_research.ingest import ROOT
from quant_research.holdout_authorization import evaluation_scope
from quant_research.research_review import checked_file, digest, freeze_plan
from quant_research.multifold_protocol import matured_mask
from quant_research.close1d_baselines import daily_slices, training_targets
from quant_research.close1d_preprocessing import (
    screen_signal_rows,
    impute_screened_day,
    transform_day,
)
from quant_research.listing_status import read_listing_notices, restrictions_at
from fit_rich_factor_study import write_json
from fit_market_exposure import FIELDS as MARKET_FIELDS
from build_close5d_sharpe_scores import ranks
import stage_close1d_research_replay as stage
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/holdout_evaluation_v38.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
P32 = ROOT / "data/processed/a_share_final_multifold_v32"
REPAIRED = ROOT / "data/processed/a_share_repaired_research_v24"
RAW = ROOT / "data/processed/a_share_daily_20100104_20261125_v1"
NOTICES = P / "notices/listing_notices.csv"
FIRST = date(2025, 1, 2)
LAST = date(2026, 11, 25)
STRATEGY = "v38_xgb_final_joint_cash_volume_impact"


def load(path):
    return json.loads(Path(path).read_text())


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)


def register():
    evaluation_scope(CONFIG, FIRST, LAST)
    files = [
        CONFIG,
        Path(__file__),
        ROOT / "config/final_multifold_v32.yaml",
        ROOT / "config/portfolio_execution_v34.yaml",
        replay.CONFIG,
        replay.EXECUTION_CONFIG,
        ROOT / "config/research_access_policy.yaml",
        ROOT / "config/close5d_framework_transfer_repaired_v24.yaml",
        P32 / "inputs/manifest.json",
        REPAIRED / "manifest.json",
        RAW / "manifest.json",
        stage.MINUTES / "manifest.json",
        ROOT / "data/a_share_full/calendar.parquet",
        ROOT / "data/a_share_full/instrument_coverage.parquet",
        ROOT / "data/a_share_full/benchmark_indices.parquet",
        ROOT / "data/processed/a_share_framework_review_v35/runs/manifest.json",
        ROOT / "data/processed/a_share_portfolio_execution_v34/risk_manifest.json",
        ROOT
        / "data/processed/a_share_market_exposure_scores_repaired_v24/manifest.json",
        ROOT
        / "data/processed/a_share_market_exposure_scores_repaired_v24/reconstruction_audit.json",
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    files += [
        ROOT / "scripts" / n
        for n in [
            "stage_close1d_research_replay.py",
            "run_close1d_research_replay.py",
            "build_portfolio_risk_v34.py",
            "fit_market_exposure.py",
            "build_close5d_sharpe_scores.py",
            "download_research_delisting_notices.py",
            "build_research_listing_notices.py",
        ]
    ]
    plan = dict(
        protocol=CFG,
        sources={str(f.relative_to(ROOT)): digest(f) for f in sorted(set(files))},
        outcomes_accessed_at_registration=False,
        provenance_commit="9d7ad0b11ef685e87a93170dfb472dea8fe0a52b",
        historical_disclosure=CFG["historical_disclosure"],
    )
    freeze_plan(P / "registered_plan.json", plan)
    for f in files:
        if f.suffix in {".py", ".yaml"}:
            target = P / "executed_sources" / f.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(f.read_bytes())
            checked_file(target, digest(f))
    print("Registered fixed reserved-period protocol before outcome access", flush=True)


def fit():
    out = P / "fit"
    if (out / "manifest.json").exists():
        for name, sha in load(out / "manifest.json")["files"].items():
            checked_file(out / name, sha)
        return
    out.mkdir(parents=True, exist_ok=True)
    im = load(P32 / "inputs/manifest.json")
    for name in ["rankx.npy", "context.npz"]:
        checked_file(P32 / "inputs" / name, im["files"][name])
    ctx = np.load(P32 / "inputs/context.npz")
    cut = CFG["training_cutoff_exclusive"]
    mask = matured_mask(ctx["dates"], ctx["known5"], ctx["y5"], cut) & matured_mask(
        ctx["dates"], ctx["known1"], ctx["y1"], cut
    )
    dates = ctx["dates"][mask]
    x = np.load(P32 / "inputs/rankx.npy", mmap_mode="r")[mask]
    target = training_targets(ctx["y5"][mask], dates, "demeaned")
    _, inv, count = np.unique(dates, return_inverse=True, return_counts=True)
    weights = len(dates) / (len(count) * count[inv])
    params = yaml.safe_load((ROOT / "config/final_multifold_v32.yaml").read_text())[
        "final_model"
    ]
    model = XGBRegressor(**params, objective="reg:squarederror", n_jobs=12)
    print(
        "Fitting single frozen XGB",
        len(dates),
        "rows; last matured label",
        ctx["known5"][mask].max(),
        flush=True,
    )
    with threadpool_limits(limits=12):
        model.fit(x, target, sample_weight=weights)
    joblib.dump(model, out / "xgb.joblib")
    del x, target, model
    market = ROOT / "data/processed/a_share_market_exposure_scores_repaired_v24"
    mm, audit = load(market / "manifest.json"), load(
        market / "reconstruction_audit.json"
    )
    checked_file(market / "audit_context.parquet", audit["context_sha256"])
    frame = pd.read_parquet(market / "audit_context.parquet")
    if "trade_date" in frame:
        frame = frame.set_index("trade_date")
    frame = frame[mm["context_columns"]]
    frame.index = pd.to_datetime(frame.index)
    if frame.index.max() >= pd.Timestamp(cut):
        raise ValueError("Market training crossed holdout")
    valid = matured_mask(ctx["dates"], ctx["known5"], ctx["y5"], cut)
    y = (
        pd.Series(ctx["y5"][valid], index=pd.to_datetime(ctx["dates"][valid]))
        .groupby(level=0)
        .mean()
        .reindex(frame.index)
    )
    m = y.notna() & (frame.index < pd.Timestamp(cut))
    med = frame.loc[m].median().fillna(0)
    filled = frame.fillna(med)
    mean, scale = filled.loc[m].mean(), filled.loc[m].std(ddof=0).replace(0, 1)
    z = ((filled - mean) / scale).clip(-8, 8).to_numpy()
    head = Ridge(alpha=0.01 * m.sum()).fit(z[m], y[m])
    lo, hi = np.quantile(head.predict(z[m]), [0.25, 0.75])
    joblib.dump(head, out / "market_ridge.joblib")
    write_json(
        out / "manifest.json",
        dict(
            training_cutoff_exclusive=cut,
            training_rows=int(mask.sum()),
            last_signal=str(dates.max()),
            last_label_known=str(ctx["known5"][mask].max()),
            market_last_label_known=str(ctx["known5"][valid].max()),
            market_training_days=int(m.sum()),
            factor_columns=im["factor_columns"],
            parameters=params,
            medians=med.to_dict(),
            means=mean.to_dict(),
            scales=scale.to_dict(),
            q25=float(lo),
            q75=float(hi),
            context_columns=mm["context_columns"],
            files={n: digest(out / n) for n in ["xgb.joblib", "market_ridge.joblib"]},
            holdout_label_fitting=False,
        ),
    )
    print("Both pre-2025 models frozen", flush=True)


def daily_source():
    out = P / "daily"
    if (out / "manifest.json").exists():
        return
    a, b = load(REPAIRED / "manifest.json"), load(RAW / "manifest.json")
    parts = {}
    for year in range(2010, 2027):
        rel = f"daily/year={year}/data.parquet"
        source, manifest = (REPAIRED, a) if year < 2025 else (RAW, b)
        checked_file(source / rel, manifest["partitions"][rel]["sha256"])
        link(source / rel, out / rel)
        parts[rel] = manifest["partitions"][rel]
    write_json(
        out / "manifest.json",
        dict(
            holdout_accessed=True,
            partitions=parts,
            end_date=str(LAST),
            parent_repaired_sha256=digest(REPAIRED / "manifest.json"),
            parent_full_sha256=digest(RAW / "manifest.json"),
            preprocessing_source_panel=dict(
                path=str(RAW), manifest_sha256=digest(RAW / "manifest.json")
            ),
        ),
    )


def notices():
    if NOTICES.exists():
        return
    import download_research_delisting_notices as download
    import build_research_listing_notices as build

    out = NOTICES.parent
    out.mkdir(parents=True, exist_ok=True)
    quarters = list(pd.date_range("2024-10-01", LAST, freq="QS").date)
    jobs = [
        (
            a,
            min(
                (quarters[i + 1] if i + 1 < len(quarters) else LAST + timedelta(days=1))
                - timedelta(days=1),
                LAST,
            ),
            term,
        )
        for i, a in enumerate(quarters)
        for term in ["终止上市", "退市整理期"]
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = [
            row
            for group in pool.map(
                partial(download.collect, output=out, reuse=None), jobs
            )
            for row in group
        ]
    rows = pd.DataFrame(rows).drop_duplicates(["announcementId", "secCode"])
    rows["published_date"] = (
        pd.to_datetime(rows.announcementTime, unit="ms", utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.date
    )
    rows["title"] = rows.announcementTitle.map(
        lambda s: __import__("re").sub(r"<[^>]*>", "", s)
    )
    rows["source_url"] = "https://static.cninfo.com.cn/" + rows.adjunctUrl.str.lstrip(
        "/"
    )
    rows[
        [
            "secCode",
            "secName",
            "orgId",
            "announcementId",
            "title",
            "published_date",
            "source_url",
        ]
    ].to_parquet(out / "announcements.parquet", index=False)
    write_json(
        out / "download_manifest.json",
        dict(
            end=str(LAST),
            start="2024-10-01",
            sha256=digest(out / "announcements.parquet"),
            rows=len(rows),
        ),
    )
    build.END, build.DAILY = LAST, P / "daily"
    build.main(out)
    old = pd.read_csv(
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv"
    )
    new = pd.read_csv(NOTICES)
    combined = pd.concat([old, new], ignore_index=True).drop_duplicates(
        ["security_id", "published_on", "closed_on", "source_url"]
    )
    combined.to_csv(NOTICES, index=False)
    write_json(
        out / "combined_manifest.json",
        dict(
            sha256=digest(NOTICES),
            rows=len(combined),
            holdout_accessed=True,
            old_sha256=digest(
                ROOT
                / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv"
            ),
        ),
    )


def predictions():
    out = P / "scores"
    if (out / "manifest.json").exists():
        return
    fm = load(P / "fit/manifest.json")
    names = fm["factor_columns"]
    model = joblib.load(P / "fit/xgb.joblib")
    coverage = ROOT / "data/a_share_full/instrument_coverage.parquet"
    c = pd.read_parquet(coverage, columns=["instrument_id", "first_trade_date"])
    first = pd.Series(
        pd.to_datetime(c.first_trade_date).to_numpy(), index=c.instrument_id
    )
    notice_tape = read_listing_notices(NOTICES, LAST)
    result, contexts, audits = [], [], []
    for year in [2025, 2026]:
        path = P / "daily" / f"daily/year={year}/data.parquet"
        cols = list(
            dict.fromkeys(
                [
                    "trade_date",
                    "security_id",
                    "instrument_id",
                    "available_date",
                    "is_st",
                    "observed_trade",
                    "trade_status",
                    *names,
                    *MARKET_FIELDS,
                ]
            )
        )
        table = pq.ParquetFile(path).read(columns=cols)
        blocked = {
            day: restrictions_at(notice_tape, pd.Timestamp(day).date()).no_buy
            for day in np.unique(table["available_date"].to_numpy())
            if not pd.isna(day)
        }
        keep, audit = screen_signal_rows(
            table,
            blocked,
            LAST + timedelta(days=1),
            require_signal_trade=True,
            first_trade_dates=first,
            minimum_listing_age_days=30,
        )
        table = table.filter(pa.array(keep)).sort_by(
            [("trade_date", "ascending"), ("security_id", "ascending")]
        )
        if "sz.000018" in table["security_id"].to_pylist():
            raise ValueError("Unexpected held-out repaired security")
        f = table.to_pandas(date_as_object=False)
        values = f[names].to_numpy(copy=True)
        scores = np.empty(len(f))
        risk = np.empty(len(f))
        for sl in daily_slices(f.trade_date.to_numpy()):
            v = values[sl].copy()
            impute_screened_day(v)
            x, _ = transform_day(v)
            scores[sl] = model.predict(x.astype("float32"))
            risk[sl] = -x[
                :,
                [
                    names.index(n)
                    for n in [
                        "volatility_60d",
                        "downside_volatility_60d",
                        "market_residual_vol_60d",
                    ]
                ],
            ].mean(axis=1)
        f["prediction_score"] = scores
        f["risk_score"] = ranks(scores, f.trade_date.to_numpy()) + 0.65 * risk
        result.append(
            f[
                [
                    "trade_date",
                    "available_date",
                    "security_id",
                    "prediction_score",
                    "risk_score",
                ]
            ]
        )
        clean = f[MARKET_FIELDS].replace([np.inf, -np.inf], np.nan).copy()
        clean["trade_date"] = f.trade_date
        clean["above20"] = (
            clean.ma_gap_20d.gt(0).astype(float).where(clean.ma_gap_20d.notna())
        )
        clean["above60"] = (
            clean.ma_gap_60d.gt(0).astype(float).where(clean.ma_gap_60d.notna())
        )
        context = clean.groupby("trade_date").agg(
            breadth20=("above20", "mean"),
            breadth60=("above60", "mean"),
            return_mean=("qfq_return_1d", "mean"),
            return_dispersion=("qfq_return_1d", "std"),
            momentum20=("momentum_20d", "median"),
            momentum60=("momentum_60d", "median"),
            vol20=("volatility_20d", "median"),
            drawdown=("max_drawdown_60d", "median"),
            turnover=("turnover_mean_20d", "median"),
            amount=("amount_mean_20d", "median"),
        )
        context["amount"] = np.log1p(context.amount)
        contexts.append(context)
        audits.append(
            dict(year=year, **audit, retained_rows=len(f), dates=f.trade_date.nunique())
        )
        print("Fixed-model predictions", year, len(f), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    all_scores = pd.concat(result, ignore_index=True)
    all_scores.to_parquet(out / "scores.parquet", index=False)
    base = dict(
        holdout_accessed=True,
        evaluation_authorization_sha256=digest(CONFIG),
        training_cutoff_exclusive=CFG["training_cutoff_exclusive"],
        last_label_known=fm["last_label_known"],
        minimum_listing_age_days=30,
        listing_notices_sha256=digest(NOTICES),
        listing_age_source_sha256=digest(coverage),
    )
    write_json(
        out / "manifest.json",
        dict(
            **base,
            strategies={"v38_xgb": "risk_score", "v38_xgb_raw": "prediction_score"},
            scores=dict(path="scores.parquet", sha256=digest(out / "scores.parquet")),
            pool_audits=audits,
        ),
    )
    base["last_label_known"] = fm["market_last_label_known"]
    frame = pd.concat(contexts).sort_index()[fm["context_columns"]]
    z = (
        (frame.fillna(pd.Series(fm["medians"])) - pd.Series(fm["means"]))
        / pd.Series(fm["scales"])
    ).clip(-8, 8)
    head = joblib.load(P / "fit/market_ridge.joblib")
    pred = head.predict(z.to_numpy())
    exposure = 0.2 + 0.8 * np.clip(
        (pred - fm["q25"]) / max(fm["q75"] - fm["q25"], 1e-8), 0, 1
    )
    control = P / "controller"
    control.mkdir(exist_ok=True)
    pd.DataFrame(dict(trade_date=frame.index, external_ridge=exposure)).to_parquet(
        control / "exposures.parquet", index=False
    )
    write_json(
        control / "manifest.json",
        dict(
            **base,
            exposure=dict(
                path="exposures.parquet", sha256=digest(control / "exposures.parquet")
            ),
        ),
    )
    inputs = P / "inputs"
    inputs.mkdir(exist_ok=True)
    pd.DataFrame(dict(trade_date=frame.index, market_mean5d=pred)).to_parquet(
        inputs / "market_views.parquet", index=False
    )
    write_json(
        inputs / "forecast_manifest.json",
        dict(
            **base,
            market_views=dict(
                path="market_views.parquet",
                sha256=digest(inputs / "market_views.parquet"),
            ),
        ),
    )


def risk():
    out = P / "inputs"
    if (out / "manifest.json").exists():
        return
    # Same equations as frozen v34; independently compare every pre-2025 cell.
    frames = [
        pq.ParquetFile(P / "daily" / f"daily/year={y}/data.parquet")
        .read(columns=["trade_date", "security_id", "amount", "qfq_return_1d"])
        .to_pandas()
        for y in range(2019, 2027)
    ]
    f = pd.concat(frames, ignore_index=True)
    r = f.pivot(
        index="trade_date", columns="security_id", values="qfq_return_1d"
    ).sort_index()
    a = (
        f.pivot(index="trade_date", columns="security_id", values="amount")
        .reindex(index=r.index, columns=r.columns)
        .fillna(0)
        .clip(lower=0)
    )
    raw = r.to_numpy().clip(-0.30, 0.30)
    market = np.nanmedian(raw, axis=1)
    values = np.where(np.isfinite(raw), raw, market[:, None])
    panel = pd.DataFrame(values, index=r.index, columns=r.columns)
    sigma = panel.rolling(60, min_periods=60).std(ddof=1).clip(lower=0.01)
    ms = pd.Series(market, index=r.index)
    mv = ms.rolling(60, min_periods=60).var(ddof=1).clip(lower=0.000025)
    cov = panel.mul(ms, axis=0).rolling(60, min_periods=60).mean() - panel.rolling(
        60, min_periods=60
    ).mean().mul(ms.rolling(60, min_periods=60).mean(), axis=0)
    cov *= 60 / 59
    beta = (0.5 + 0.5 * cov.div(mv, axis=0)).clip(lower=0, upper=2)
    residual = (sigma**2 - 2 * beta * cov + beta.pow(2).mul(mv, axis=0)).clip(
        lower=0.00005
    )
    adv = a.rolling(20, min_periods=10).median()
    positive = a.where(a.gt(0)).rolling(60, min_periods=1).median()
    fallback = adv.isna() | adv.le(0)
    adv = adv.where(~fallback, positive).fillna(0)
    arrays = dict(
        dates=r.index.to_numpy(dtype="datetime64[D]"),
        names=r.columns.to_numpy(dtype=str),
        sigma=sigma.to_numpy(dtype="float32"),
        beta=beta.to_numpy(dtype="float32"),
        residual=residual.to_numpy(dtype="float32"),
        market_variance=mv.to_numpy(dtype=float),
        adv=adv.to_numpy(dtype=float),
        adv_fallback=fallback.to_numpy(dtype=bool),
    )
    original = ROOT / "data/processed/a_share_portfolio_execution_v34"
    checked_file(
        original / "risk_inputs.npz",
        load(original / "risk_manifest.json")["cache_sha256"],
    )
    old = np.load(original / "risk_inputs.npz")
    t = pd.Index(arrays["dates"]).get_indexer(old["dates"])
    n = pd.Index(arrays["names"]).get_indexer(old["names"])
    if (t < 0).any() or (n < 0).any():
        raise ValueError("Risk history lost frozen names/dates")
    for name in ["sigma", "beta", "residual", "adv", "adv_fallback"]:
        np.testing.assert_allclose(
            arrays[name][np.ix_(t, n)], old[name], rtol=1e-6, atol=1e-10, equal_nan=True
        )
    np.testing.assert_allclose(
        arrays["market_variance"][t],
        old["market_variance"],
        rtol=1e-10,
        atol=1e-12,
        equal_nan=True,
    )
    np.savez_compressed(out / "risk_inputs.npz", **arrays)
    write_json(
        out / "risk_manifest.json",
        dict(
            holdout_accessed=True,
            end_exclusive=CFG["evaluation_end_exclusive"],
            cache_sha256=digest(out / "risk_inputs.npz"),
            pre2025_matches_frozen_cache=True,
            source_clock="observations no later than signal",
        ),
    )
    fm = load(out / "forecast_manifest.json")
    write_json(
        out / "manifest.json",
        dict(
            **fm,
            risk_cache=dict(
                path=str((out / "risk_inputs.npz").relative_to(ROOT)),
                sha256=digest(out / "risk_inputs.npz"),
            ),
            risk_builder_sha256=digest(Path(__file__)),
        ),
    )


def stage_markets():
    out = P / "market"
    if (out / "manifest.json").exists():
        return
    stage.DAILY = P / "daily"
    # Capacity forecasts need pre-2025 executed-window history; no predictions are used here.
    stage.START, stage.END = date(2024, 9, 1), LAST
    required = set(
        pd.read_parquet(
            P / "scores/scores.parquet", columns=["security_id"]
        ).security_id
    )
    frames = []
    for year in range(2024, 2027):
        f = (
            pq.ParquetFile(P / "daily" / f"daily/year={year}/data.parquet")
            .read(columns=stage.FIELDS)
            .to_pandas(date_as_object=False)
        )
        frames.append(
            f.loc[
                f.security_id.isin(required)
                & f.trade_date.between(
                    pd.Timestamp(stage.START), pd.Timestamp(stage.END)
                )
            ]
        )
    daily = pd.concat(frames, ignore_index=True)
    if daily.duplicated(stage.KEYS).any():
        raise ValueError("Duplicate staged daily keys")
    market = stage.minute_market(daily, 12)
    coverage = pd.read_parquet(
        ROOT / "data/a_share_full/instrument_coverage.parquet",
        columns=["instrument_id", "first_trade_date"],
    )
    coverage.first_trade_date = pd.to_datetime(coverage.first_trade_date)
    market = market.merge(
        coverage, on="instrument_id", how="left", validate="many_to_one"
    )
    out.mkdir(parents=True, exist_ok=True)
    market.to_parquet(out / "planning_market.parquet", index=False)
    selected = market.loc[market.trade_date.ge(pd.Timestamp(FIRST))]
    selected.to_parquet(out / "market.parquet", index=False)
    stage.START, stage.END = FIRST, LAST
    sessions = stage.get_sessions()
    targets, hashes, extra = stage.screened_score_targets(
        P / "scores",
        sessions,
        6000,
        normalize=True,
        complete_decisions=True,
        evaluation_authorization=CONFIG,
    )
    targets.to_parquet(out / "targets.parquet", index=False)
    write_json(
        out / "manifest.json",
        dict(
            **extra,
            holdout_accessed=True,
            evaluation_authorization_sha256=digest(CONFIG),
            normalized_scores=True,
            complete_decisions=True,
            first_session=str(FIRST),
            last_session=str(LAST),
            sessions=sessions.strftime("%Y-%m-%d").tolist(),
            candidate_depth=6000,
            target_rows=len(targets),
            score_hashes=hashes,
            daily_manifest_sha256=digest(P / "daily/manifest.json"),
            minute_index_manifest_sha256=digest(stage.MINUTES / "manifest.json"),
            files={n: digest(out / n) for n in ["market.parquet", "targets.parquet"]},
        ),
    )
    print("Evaluation market staged", len(selected), "security-days", flush=True)


def run_replay():
    out = P / "backtest"
    if (out / "runs/manifest.json").exists():
        return
    old = load(ROOT / "data/processed/a_share_framework_review_v35/runs/manifest.json")
    policy = dict(old["portfolios"]["v35_xgb_final__joint_cash_volume_impact"])
    policy.update(source="v38_xgb", weight_score_source="v38_xgb_raw")
    out.mkdir(exist_ok=True)
    (out / "policies.yaml").write_text(
        yaml.safe_dump({STRATEGY: policy}, sort_keys=False)
    )
    cfg = yaml.safe_load(replay.CONFIG.read_text())
    cfg.update(first_mark=FIRST, last_mark=LAST, fold="fixed_reserved_v38")
    (out / "replay.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    fees = yaml.safe_load(replay.EXECUTION_CONFIG.read_text())
    fees["research_end_exclusive"] = LAST + timedelta(days=1)
    (out / "fees.yaml").write_text(yaml.safe_dump(fees, sort_keys=False))
    replay.DAILY = P / "daily"
    replay.run(
        P / "market",
        out / "runs",
        1,
        NOTICES,
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=out / "policies.yaml",
        external_exposure=P / "controller",
        replay_config=out / "replay.yaml",
        planning_market=P / "market/planning_market.parquet",
        portfolio_inputs=P / "inputs",
        evaluation_authorization=CONFIG,
        execution_config=out / "fees.yaml",
    )


def run():
    register()
    daily_source()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(fit), pool.submit(notices)]
        for job in jobs:
            job.result()
    predictions()
    risk()
    stage_markets()
    run_replay()


if __name__ == "__main__":
    run()
