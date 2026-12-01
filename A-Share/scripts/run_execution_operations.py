"""Fixed cross-model execution comparisons; reuse repaired forecasts, never refit."""

import argparse
from pathlib import Path
import gzip
import json
import subprocess
import sys
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import require_sealed_research_policy
import run_close1d_research_replay as replay

CONFIG = ROOT / "config/execution_operations_v25.yaml"


def prepare(cfg):
    output = ROOT / cfg["output"]
    output.mkdir(exist_ok=True, parents=True)
    if not (output / "previous_report.md.gz").exists():
        (output / "previous_report.md.gz").write_bytes(
            gzip.compress((ROOT / "PROJECT.md").read_bytes(), mtime=0)
        )
    previous = yaml.safe_load((ROOT / cfg["framework_config"]).read_text())
    policies = {}
    design = []
    for model in previous["stock_models"]:
        for name, settings in cfg["variants"].items():
            key = f"rankx_operational_{model}__{name}"
            source = f"rankx_transfer_{model}_defensive_vwap5d"
            policy = {
                "source": source,
                **previous["base"],
                **previous["buffer_on"],
                "volatility_weight_power": 1,
                "exposure_mode": "external_ridge",
                **settings,
            }
            policies[key] = policy
            design.append(dict(strategy=key, model=model, variant=name, source=source))
    (output / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    import pandas as pd

    pd.DataFrame(design).to_csv(output / "design.csv", index=False)
    save = {
        "config_sha256": sha256_file(CONFIG),
        "policies_sha256": sha256_file(output / "policies.yaml"),
        "design_sha256": sha256_file(output / "design.csv"),
        "stock_scores_sha256": sha256_file(ROOT / previous["scores"] / "manifest.json"),
        "market_controller_sha256": sha256_file(
            ROOT / previous["external_exposure"] / "manifest.json"
        ),
        "cases": len(policies),
        "evaluation": previous["evaluation"],
        "holdout_used": False,
        "hypothesis": "Separate aggregate-average pricing, cash sequencing, child-fee scenarios and window residual lifecycle; no strategy selection by peak Sharpe.",
    }
    (output / "protocol.json").write_text(json.dumps(save, indent=2) + "\n")
    return policies


def run(workers):
    cfg = yaml.safe_load(CONFIG.read_text())
    require_sealed_research_policy(cfg)
    output = ROOT / cfg["output"]
    if (output / "runs/manifest.json").exists():
        saved = json.loads((output / "protocol.json").read_text())
        if saved["config_sha256"] != sha256_file(CONFIG):
            raise ValueError(
                "Changed execution configuration requires a new output version"
            )
        return
    if (
        cfg.get("complete_decisions")
        and not (ROOT / cfg["market"] / "manifest.json").exists()
    ):
        parent = yaml.safe_load((ROOT / cfg["framework_config"]).read_text())
        args = [
            sys.executable,
            str(ROOT / "scripts/stage_close1d_research_replay.py"),
            "--output",
            str(ROOT / cfg["market"]),
            "--daily",
            str(ROOT / cfg["daily"]),
            "--reuse-market",
            str(ROOT / parent["output"] / "market"),
            "--screened-scores",
            str(ROOT / parent["scores"]),
            "--depth",
            "2400",
            "--normalize-scores",
            "--complete-decisions",
            "--workers",
            str(workers),
        ]
        for model in parent["stock_models"]:
            args.extend(["--strategy", f"rankx_transfer_{model}_defensive_vwap5d"])
        subprocess.run(args, cwd=ROOT, check=True)
    prepare(cfg)
    replay.DAILY = ROOT / cfg["daily"]
    replay.run(
        ROOT / cfg["market"],
        output / "runs",
        workers,
        ROOT / cfg["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=output / "policies.yaml",
        external_exposure=ROOT / cfg["controller"],
    )
    assert (
        sha256_file(CONFIG)
        == json.loads((output / "protocol.json").read_text())["config_sha256"]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args()
    CONFIG = args.config.resolve()
    run(args.workers)
