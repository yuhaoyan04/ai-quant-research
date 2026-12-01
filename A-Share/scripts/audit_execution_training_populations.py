"""Independently reconstruct label-maturity masks and correct inherited fit metadata."""

import json
from pathlib import Path
import numpy as np
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.close1d_baselines import load_study
from fit_close1d_screened_rf import research_target
from stage_close1d_research_replay import load_json


def run():
    cfg = yaml.safe_load((ROOT / "config/close1d_seasoned.yaml").read_text())
    prepared = ROOT / cfg["prepared_research"]
    m = load_json(prepared / "manifest.json")
    assert not m["holdout_materialized"] and all(int(y) < 2025 for y in m["partitions"])
    study = load_study(prepared, m, "rankx")
    old, _ = research_target(study, m, "vwap5d")
    aligned, _ = research_target(
        study, m, "vwap5d", ROOT / "data/processed/a_share_execution_window_labels_v8"
    )
    long, _ = research_target(
        study, m, "vwap20d", ROOT / "data/processed/a_share_long_execution_labels_v8"
    )
    morning, _ = research_target(
        study, m, "vwap5d", ROOT / "data/processed/a_share_morning_execution_labels_v9"
    )
    groups = [
        (
            old,
            aligned,
            [
                "a_share_execution_window_scores_v8",
                "a_share_execution_quantile_scores_v8",
                "a_share_execution_risk_scores_v8",
            ],
        ),
        (
            aligned,
            long,
            [
                "a_share_long_execution_scores_v8",
                "a_share_long_execution_risk_scores_v8",
            ],
        ),
        (
            aligned,
            morning,
            [
                "a_share_morning_execution_scores_v9",
                "a_share_morning_execution_risk_scores_v9",
            ],
        ),
    ]
    for a, b, names in groups:
        mask = a.masks["2020"] & b.masks["2020"]
        audit = {
            "rows": int(mask.sum()),
            "dates": len(np.unique(study.dates[mask])),
            "last_signal": str(study.dates[mask].max()),
            "last_known_old": str(a.known[mask].max()),
            "last_known_new": str(b.known[mask].max()),
            "cutoff_exclusive": "2020-01-01",
        }
        assert a.known[mask].max() < np.datetime64("2020-01-01") and b.known[
            mask
        ].max() < np.datetime64("2020-01-01")
        for name in names:
            root = ROOT / "data/processed" / name
            r = load_json(root / "manifest.json")
            assert not r["holdout_accessed"] and r["training_rows"] == audit["rows"]
            corrected = {
                "manifest_sha256": sha256_file(root / "manifest.json"),
                "holdout_used_for_model_or_selection": False,
                "training_audit": audit,
                "superseded_inherited_parent_training_audit": r.get("training_audit"),
                "note": "Existing immutable receipt inherited its reference model training_audit. Its top-level training_rows was correct. This independently reconstructed mask supersedes that inherited nested field.",
                "runner_sha256": sha256_file(Path(__file__)),
            }
            (root / "training_audit_v2.json").write_text(
                json.dumps(corrected, indent=2) + "\n"
            )
        print(names, audit, flush=True)


if __name__ == "__main__":
    run()
