"""Research-only five-fold paired depth comparison using actual shareholder accounts."""
import json
import multiprocessing
import shutil
import yaml
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from quant_research.long_signal_ablation import symmetric_rank
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files
from rebuild_research_v81 import B, save
from quant_research.research_review import freeze_plan

BOOK = None


def predictions(spec):
    import research_end_to_end_v51 as research
    from replay_end_to_end_v51 import CTX
    from strategy_signals_v63 import features
    c = research.context()
    vectors = []
    for family in ["rf", "extratrees"]:
        folder = B / "fits" / f"{spec['label']}_{spec['cut'][:4]}_{family}_d{spec['depth']}"
        r = json.loads((folder / "receipt.json").read_text())
        verify_files(folder, r["files"], workers=1)
        vectors.append((np.load(folder / "prediction.npy", mmap_mode="r"), r["first"]))
    out = {}
    for day, s in CTX["slices"].items():
        if str(day) < spec["cut"]:
            continue
        require(day.year < 2025, "Prediction outside research")
        ranks = []
        for vector, first in vectors:
            v = vector[s.start - first:s.stop - first]
            require(len(v) == s.stop - s.start, "Wrong forecast slice")
            ranks.append(symmetric_rank(v))
        f = features(day)
        col = lambda name: f["rank"][:, f["names"].index(name)]
        quality = np.mean([col(n) for n in ["earnings_yield_ttm", "book_to_price_mrq", "sales_yield_ttm",
                                          "roe_proxy", "net_cashflow_to_earnings_proxy"]], axis=0)
        risk = np.mean([col(n) for n in ["volatility_60d", "downside_volatility_60d",
                                       "market_residual_vol_60d"]], axis=0)
        score = .2 * np.mean(ranks, axis=0) + .25 * quality - .25 * risk - .3 * col("market_beta_60d")
        names = c["keys"].security_id.iloc[s].to_numpy()
        order = np.lexsort((names, -score))
        out[day] = list(zip(names[order], score[order]))
    return out


def one(spec):
    BOOK.physical.predictions_for = predictions
    return BOOK.one(spec)


def main():
    global BOOK
    import research_account_risk_v74 as book
    BOOK = book
    if not (B / "model_audit_acceptance.json").exists():
        from audit_fresh_forests_v81 import main as audit_models
        audit_models()
    require(json.loads((B / "model_audit_acceptance.json").read_text())["status"] == "PASS",
            "Fresh forest audit incomplete")
    accepted = json.loads((B / "fit_acceptance.json").read_text())
    require(accepted["models"] == 40 and accepted["status"] == "PASS", "Missing declared fits")
    source_plan = json.loads((ROOT / "data/processed/a_share_remaining_audit_v77/detail_plan.json").read_text())
    templates = []
    for path in source_plan["accounts"]:
        if "/a_share_account_risk_v74/" in path and "__control/" in path:
            r = json.loads((ROOT / path).read_text())
            templates.append((r["spec"], path))
    require(len(templates) == 10, "Need ten original paired controls")
    specs = []
    for template, _ in templates:
        for depth in [12, 16]:
            s = dict(template, id=template["id"].replace("account74", "research81") + f"__d{depth}", depth=depth)
            s["execution_scenario"] = "reference"
            specs.append(s)
    sensitivity = yaml.safe_load((ROOT / "config/execution_sensitivity_v81.yaml").read_text())
    for template, _ in templates:
        for scenario, overrides in sensitivity["scenarios"].items():
            s = dict(template, id=template["id"].replace("account74", "research81") + "__" + scenario,
                     depth=12, execution_scenario=scenario, **overrides)
            specs.append(s)
    freeze_plan(B / "replay_plan.json", dict(specs=specs, source_sha256=sha256(__file__),
                                    fit_receipt_sha256=sha256(B / "fit_acceptance.json"),
                                    sensitivity_sha256=sha256(ROOT / "config/execution_sensitivity_v81.yaml"), holdout_accessed=False))
    import replay_strategy_v63 as binding
    original_writer = binding.write_json
    def write_setup(path, value):
        destination = B / "setup_active_snapshot.json" if Path(path).name == "active_snapshot.json" else path
        original_writer(destination, value)
    binding.write_json = write_setup
    try:
        book.setup()
    finally:
        binding.write_json = original_writer
    parent = book.physical.P
    destination = B / "replay_f64"
    (destination / "inputs").mkdir(parents=True, exist_ok=True)
    for p in (parent / "inputs").iterdir():
        if p.is_file():
            shutil.copyfile(p, destination / "inputs" / p.name)
    shutil.copyfile(parent / "snapshot.json", destination / "parent_snapshot.json")
    save(destination / "snapshot.json", dict(parent_snapshot_sha256=sha256(parent / "snapshot.json"),
         parent_snapshot_archive="parent_snapshot.json", parent_snapshot_path=str((parent / "snapshot.json").relative_to(ROOT)),
         implementation_sha256={str(p.relative_to(ROOT)): sha256(p) for p in [
             ROOT / "scripts/replay_research_v81.py", ROOT / "scripts/research_account_risk_v74.py"]},
         data_sha256=sha256(B / "data_acceptance.json"), holdout_accessed=False))
    book.physical.P = destination
    book.physical.predictions_for = predictions
    book.physical.portfolio_weights = book.portfolio_weights
    import research_end_to_end_v51 as research
    research.CTX.clear()
    research.P = B
    research.context()
    book.load_raw_context()
    with ProcessPoolExecutor(max_workers=20, mp_context=multiprocessing.get_context("fork")) as pool:
        futures = [pool.submit(one, s) for s in specs]
        rows = []
        for future in as_completed(futures):
            r = future.result()
            rows.append(r)
            print("Account", r["id"], r["status"], flush=True)
            save(B / "replay_progress.json", dict(completed=rows, planned=len(specs)))
    save(B / "replay_acceptance.json", dict(status="PASS" if all(r["status"] == "AUDITED" for r in rows) else "FAIL",
                                           rows=rows, holdout_accessed=False))
    require(all(r["status"] == "AUDITED" for r in rows), "Replay failures retained")


if __name__ == "__main__":
    main()
