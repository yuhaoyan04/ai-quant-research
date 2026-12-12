"""Fixed V82-score research contrasts; no fitting, no reserved-period access.

Register source/data/forecast identities before replay. Every case is independently
reconciled; all ten controls must reproduce the sealed V82 winner exactly.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
import json, multiprocessing, os, shutil
from pathlib import Path

os.environ.setdefault("PAIRED_RESEARCH_CONFIG", "config/end_to_end_v60.yaml")
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files
from quant_research.research_review import freeze_plan
from quant_research.strategy_iteration_v83 import variants, blend
from quant_research.local_cache_v82 import local_copy
from build_factors_v82 import save, P
from train_modular_v82 import identifier

B = ROOT / "data/processed/a_share_research_v83"
PARENT = ROOT / "data/processed/a_share_research_v82"
PARENT_SHA = "60eeee592c09dfc43938cf3b41dbc29a8f63af4641ce4336ed7b8a412a853852"
BOOK = None
FORECASTS = {}
PLAN = None
FAMILY = {"cat": ("full", "catboost", "tree"), "rf": ("prune98", "rf", "tree"),
          "et": ("prune98", "extratrees", "tree"), "ridge": ("prune90", "ridge", "pool")}


def forecast_task(label, cut, name):
    pool, model, stage = FAMILY[name]
    return dict(label=label, cut=int(cut[:4]), pool=pool, model=model, x="rank", y="median", stage=stage)


def specs():
    original = json.loads((PARENT / "physical_plan.json").read_text())["specs"]
    controls = [s for s in original if s["variant82"] == "full_catboost"]
    require(len(controls) == 10, "Need ten sealed paired controls")
    return [dict(s, **{k: v for k, v in variation.items() if k != "name"},
                 variant83=variation["name"], id=f'iteration83__{s["label"]}__{s["cut"][:4]}__{variation["name"]}')
            for s in controls for variation in variants()]


def register():
    require(sha256(PARENT / "delivery_release.json") == PARENT_SHA, "V82 release changed")
    release = json.loads((PARENT / "delivery_release.json").read_text())["files"]
    inputs = {}
    for label in ["close5d", "open5d"]:
        for year in range(2020, 2025):
            for family in FAMILY:
                t = forecast_task(label, f"{year}-01-01", family)
                folder = PARENT / "fits" / identifier(t)
                r = json.loads((folder / "receipt.json").read_text())
                require(r["task"] == t and not r["holdout_accessed"], "Wrong source forecast")
                for p in [folder / "receipt.json", folder / "prediction.npy"]:
                    name = str(p.relative_to(ROOT)); require(name in release, "Unsealed forecast")
                    inputs[name] = release[name]
    for kind in ["raw", "rank", "z"]:
        name = str((P / f"inputs/{kind}.npy").relative_to(ROOT))
        inputs[name] = release[name]
    for name in ["scripts/research_iteration_v83.py", "src/quant_research/strategy_iteration_v83.py",
                 "scripts/analyze_iteration_v83.py"]:
        inputs[name] = sha256(ROOT / name)
    plan = dict(specs=specs(), implementation_and_forecast_files=inputs,
        parent_release_sha256=PARENT_SHA, new_fits=0, heldout_evaluation=False,
        declared_before_new_outcomes=True, research_end_exclusive="2025-01-01",
        gate="Both labels: actual Sharpe median gain >=.02, paired median gain >0, >=4/5 wins, worst DD no worse, CAGR median no worse, all mean gross >=90%, median gross no more than 1pp below control.",
        rank="Largest minimum of two label median Sharpes, stable name breaks ties; otherwise retain V82.",
        multiplicity="Common 20-session circular block max-statistic over all 22 candidate-label comparisons; 2000 draws, seed83; reused research, not independent alpha confirmation.",
        unchanged="Daily factors, maturity/purge, forecasts, fees, limits, T+1, participation5%, impact.5 and actual equity/cash ledger.")
    freeze_plan(B / "plan.json", plan)
    return plan


def forecast(label, cut, family):
    t = forecast_task(label, cut, family); key = identifier(t)
    if key not in FORECASTS:
        folder = PARENT / "fits" / key
        r = json.loads((folder / "receipt.json").read_text())
        expected = PLAN["implementation_and_forecast_files"][str((folder / "receipt.json").relative_to(ROOT))]
        require(sha256(folder / "receipt.json") == expected, "Receipt changed")
        p = folder / "prediction.npy"
        require(r["files"][p.name] == PLAN["implementation_and_forecast_files"][str(p.relative_to(ROOT))], "Forecast contract differs")
        FORECASTS[key] = (np.load(local_copy(p, r["files"][p.name]), mmap_mode="r"), r["first"], r["last"])
    return FORECASTS[key]


def predictions(spec):
    import research_end_to_end_v51 as research
    from replay_end_to_end_v51 import CTX
    from strategy_signals_v63 import features
    c = research.context(); out = {}
    vectors = {family: forecast(spec["label"], spec["cut"], family) for family in spec["model_mix"]}
    for day, s in CTX["slices"].items():
        if str(day) < spec["cut"]: continue
        require(day < date(2025, 1, 1), "Signal crossed research boundary")
        f = features(day); col = lambda n: f["rank"][:, f["names"].index(n)]
        q = np.mean([col(n) for n in ["earnings_yield_ttm", "book_to_price_mrq", "sales_yield_ttm", "roe_proxy", "net_cashflow_to_earnings_proxy"]], axis=0)
        risk = np.mean([col(n) for n in ["volatility_60d", "downside_volatility_60d", "market_residual_vol_60d"]], axis=0)
        values = {}
        for family, (v, first, last) in vectors.items():
            require(first <= s.start < s.stop <= last, "Source forecast coverage differs")
            values[family] = np.asarray(v[s.start-first:s.stop-first], float)
        score = blend(values, q, risk, col("market_beta_60d"), spec)
        ids = c["keys"].security_id.iloc[s].to_numpy()
        order = np.lexsort((ids, -score)); out[day] = list(zip(ids[order], score[order]))
    return out


def setup():
    global BOOK
    import research_account_risk_v74 as book
    import replay_strategy_v63 as binding
    BOOK = book
    writer = binding.write_json
    def routed(path, value):
        writer(B / "setup_active_snapshot.json" if Path(path).name == "active_snapshot.json" else path, value)
    binding.write_json = routed
    try: book.setup()
    finally: binding.write_json = writer
    parent = book.physical.P; dest = B / "physical"
    (dest / "inputs").mkdir(parents=True, exist_ok=True)
    for p in (parent / "inputs").iterdir():
        if p.is_file():
            target = dest / "inputs" / p.name
            if not target.exists(): shutil.copyfile(p, target)
            require(sha256(target) == sha256(p), "Equity registry copy differs")
    if not (dest / "parent_snapshot.json").exists(): shutil.copyfile(parent / "snapshot.json", dest / "parent_snapshot.json")
    freeze_plan(dest / "snapshot.json", dict(parent_snapshot_path=str((parent / "snapshot.json").relative_to(ROOT)),
        parent_snapshot_archive="parent_snapshot.json", parent_snapshot_sha256=sha256(parent / "snapshot.json"),
        plan_sha256=sha256(B / "plan.json"), implementation_sha256={k: v for k, v in PLAN["implementation_and_forecast_files"].items() if k.startswith(("scripts/", "src/"))}, holdout_accessed=False))
    book.physical.P = dest; book.physical.predictions_for = predictions
    book.physical.portfolio_weights = book.portfolio_weights
    import research_end_to_end_v51 as research
    research.CTX.clear(); research.P = P; c = research.context()
    for kind in ["raw", "rank", "z"]:
        p = P / f"inputs/{kind}.npy"; h = PLAN["implementation_and_forecast_files"][str(p.relative_to(ROOT))]
        c["x"][kind] = np.load(local_copy(p, h), mmap_mode="r")
    book.load_raw_context()


def audit_case(spec, folder):
    from stress_execution_v82 import audit_case as independent
    result = independent(spec, folder)
    r = json.loads((folder / "receipt.json").read_text())
    require(r["snapshot_sha256"] == sha256(B / "physical/snapshot.json"), "Account detached from registered snapshot")
    error = None
    if spec["variant83"] == "control":
        old = PARENT / "physical/accounts" / f'modular82__{spec["label"]}__{spec["cut"][:4]}__full_catboost'
        a = pd.read_parquet(folder / "nav.parquet"); b = pd.read_parquet(old / "nav.parquet")
        require(a.trade_date.equals(b.trade_date), "Control dates differ")
        cols = ["nav", "cash", "return", "fees", "slippage", "overnight_pnl", "intraday_pnl", "corporate_action_pnl"]
        error = float(np.max(abs(a[cols].to_numpy()-b[cols].to_numpy())))
        require(error == 0, "V82 winner did not reproduce exactly")
    result.update(variant=spec["variant83"], control_max_error=error)
    save(B / "account_audit" / (spec["id"] + ".json"), result)
    return result


def one(spec):
    result = BOOK.one(spec)
    require(result["status"] == "AUDITED", "Retained case failure: " + str(result))
    return audit_case(spec, B / "physical/accounts" / spec["id"])


def run(workers, register_only=False):
    global PLAN
    require(__debug__, "Legacy execution requires assertions enabled")
    B.mkdir(parents=True, exist_ok=True); PLAN = register()
    if register_only: return
    verify_files(ROOT, PLAN["implementation_and_forecast_files"], workers=12)
    setup(); rows = []; jobs = PLAN["specs"]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = {pool.submit(one, s): s for s in jobs}
        for f in as_completed(futures):
            rows.append(f.result())
            save(B / "progress.json", dict(completed=len(rows), planned=len(jobs), rows=rows, holdout_accessed=False))
            print("Audited", len(rows), "/", len(jobs), rows[-1]["id"], flush=True)
    require(len(rows) == len(jobs), "Incomplete paired study")
    save(B / "accounts_acceptance.json", dict(status="PASS", checked=len(rows), rows=rows,
        plan_sha256=sha256(B / "plan.json"), source_sha256=sha256(__file__), holdout_accessed=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--register-only", action="store_true")
    a = p.parse_args(); run(a.workers, a.register_only)
