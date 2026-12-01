"""Run a fixed cross-model factorial, controller swaps and matched stress tests."""

import argparse
import itertools
import json
from pathlib import Path
import gzip
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from stage_close1d_research_replay import load_json
from run_close5d_framework_matrix import stage
from run_close1d_research_replay import run as replay
import run_close1d_research_replay as replay_module

CONFIG = ROOT / "config/close5d_framework_transfer_v23.yaml"


def case_specs(cfg, phase):
    policies = {}
    design = []
    families = {
        model: family for family, models in cfg["families"].items() for model in models
    }

    def add(model, d, b, w, m, tag, **overrides):
        source = f"rankx_transfer_{model}_{'defensive' if d else 'plain'}_vwap5d"
        name = f"{source}__{tag}"
        policy = {
            "source": source,
            **cfg["base"],
            **(cfg["buffer_on"] if b else {}),
            "volatility_weight_power": w,
            "exposure_mode": "external_ridge" if m else None,
            **overrides,
        }
        policies[name] = policy
        design.append(
            {
                "strategy": name,
                "model": model,
                "family": families[model],
                "defensive": d,
                "buffer": b,
                "inverse_volatility": w,
                "market": m,
                "controller": policy["exposure_mode"] or "full",
                "phase": phase,
                "slippage_multiplier": policy.get("slippage_multiplier", 1),
                "max_participation": policy["max_participation"],
            }
        )

    for model in cfg["stock_models"]:
        if phase == "factorial":
            for d, b, w, m in itertools.product((0, 1), repeat=4):
                add(model, d, b, w, m, f"d{d}b{b}w{w}m{m}")
        elif phase == "controllers":
            for controller in cfg["design"]["controller_transfer"]:
                add(model, 1, 1, 1, 1, controller, exposure_mode=controller)
        elif phase == "stress":
            for stress in cfg["design"]["stress"]:
                settings = (
                    {"slippage_multiplier": 2}
                    if stress == "cost200"
                    else {"max_participation": 0.03}
                )
                for full in (0, 1):
                    add(
                        model,
                        full,
                        full,
                        full,
                        full,
                        f"{stress}_full{full}",
                        **settings,
                    )
        else:
            raise ValueError(phase)
    assert len(policies) == len(design)
    return policies, design


def prepare(cfg):
    root = ROOT / cfg["output"]
    root.mkdir(parents=True, exist_ok=True)
    snapshot = root / "previous_report.md.gz"
    if not snapshot.exists():
        data = (ROOT / "PROJECT.md").read_bytes()
        snapshot.write_bytes(gzip.compress(data, mtime=0))
        (root / "previous_report.json").write_text(
            json.dumps(
                {
                    "uncompressed_sha256": sha256_file(ROOT / "PROJECT.md"),
                    "snapshot_sha256": sha256_file(snapshot),
                },
                indent=2,
            )
            + "\n"
        )
    controller = ROOT / cfg["external_exposure"]
    if not (controller / "manifest.json").exists():
        source = ROOT / cfg.get(
            "market_scores", "data/processed/a_share_market_exposure_scores_v21"
        )
        m = load_json(source / "manifest.json")
        audit = load_json(source / "reconstruction_audit.json")
        assert audit["original_manifest_sha256"] == sha256_file(
            source / "manifest.json"
        )
        context = pd.read_parquet(source / "audit_context.parquet")
        train = context.loc[context.used_for_fit, m["context_columns"]]
        assert train.index.max() < pd.Timestamp("2020-01-01") and pd.Timestamp(
            m["last_label_known"]
        ) < pd.Timestamp("2020-01-01")
        z = (
            (train.fillna(pd.Series(m["medians"])) - pd.Series(m["means"]))
            / pd.Series(m["scales"])
        ).clip(-8, 8)
        prediction = (
            z @ pd.Series(audit["ridge_coefficients"]) + audit["ridge_intercept"]
        )
        q = m["calibration"]["external_ridge"]
        constant = float(
            (
                0.2 + 0.8 * ((prediction - q["q25"]) / (q["q75"] - q["q25"])).clip(0, 1)
            ).mean()
        )
        frame = pd.read_parquet(source / m["exposure"]["path"])
        assert sha256_file(source / m["exposure"]["path"]) == m["exposure"]["sha256"]
        frame["external_constant"] = constant
        controller.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(controller / "exposures.parquet", index=False)
        receipt = {
            **m,
            "exposure": {
                "path": "exposures.parquet",
                "sha256": sha256_file(controller / "exposures.parquet"),
            },
            "parent_manifest_sha256": sha256_file(source / "manifest.json"),
            "constant_exposure": constant,
            "constant_estimation": "mean of pre-2020 matured training-date Ridge exposures; no test-date calibration",
            "training_context_sha256": sha256_file(source / "audit_context.parquet"),
        }
        (controller / "manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
    design = []
    for phase in ("factorial", "controllers", "stress"):
        policies, records = case_specs(cfg, phase)
        (root / f"{phase}.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
        design.extend(records)
    pd.DataFrame(design).to_csv(root / "design.csv", index=False)
    protocol = {
        "protocol": cfg["protocol"],
        "config_sha256": sha256_file(CONFIG),
        "design_sha256": sha256_file(root / "design.csv"),
        "case_counts": {
            p: sum(r["phase"] == p for r in design)
            for p in ("factorial", "controllers", "stress")
        },
        "model_count": len(cfg["stock_models"]),
        "family_count": len(cfg["families"]),
        "exposure_manifest_sha256": sha256_file(controller / "manifest.json"),
        "holdout_used_for_model_selection_or_evaluation": False,
        "evaluation": "Previously reused 2020-2024 research period, not independent confirmation",
        "criteria": {
            "systematic_support": "At least 6/9 stock baselines improve and at least 3/4 family means improve under full package; report all failures, CAGRs, cash, turnover, subperiods and common-date paired bootstrap uncertainty.",
            "component_attribution": "Average marginal paired contrast across all other binary factors. Buffer is a three-setting package, not one-variable attribution.",
            "do_not_select_by_maximum_sharpe": True,
        },
    }
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(protocol["case_counts"], flush=True)


def run(phase, workers):
    cfg = yaml.safe_load(CONFIG.read_text())
    root = ROOT / cfg["output"]
    if phase == "prepare":
        prepare(cfg)
        return
    if (root / phase / "manifest.json").exists():
        return
    protocol = load_json(root / "protocol.json")
    assert protocol["config_sha256"] == sha256_file(CONFIG) and protocol[
        "design_sha256"
    ] == sha256_file(root / "design.csv")
    source = ROOT / cfg["scores"]
    m = load_json(source / "manifest.json")
    execution = dict(cfg["execution"])
    if cfg.get("daily"):
        from prepare_repaired_replay_market import seed_market

        execution["reuse_market"] = str(seed_market(cfg).relative_to(ROOT))
        execution["daily"] = cfg["daily"]
        replay_module.DAILY = ROOT / cfg["daily"]
    stage([source], root / "market", execution, workers, list(m["strategies"]))
    replay(
        root / "market",
        root / phase,
        workers,
        ROOT / cfg["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=root / f"{phase}.yaml",
        external_exposure=ROOT / cfg["external_exposure"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase",
        choices=["prepare", "factorial", "controllers", "stress"],
        required=True,
    )
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--config", type=Path, default=CONFIG)
    a = p.parse_args()
    CONFIG = a.config.resolve()
    run(a.phase, a.workers)
