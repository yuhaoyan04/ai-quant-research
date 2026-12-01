"""Fail closed on attempts to use held-out outcomes in the active research chain."""

from pathlib import Path
import numpy as np
import yaml
from quant_research.ingest import ROOT

POLICY = ROOT / "config/research_access_policy.yaml"


def assert_research_dates(values, *, end="2025-01-01", allow_missing=False):
    dates = np.asarray(values, dtype="datetime64[D]")
    present = ~np.isnat(dates)
    if (not allow_missing and not present.all()) or np.any(
        dates[present] >= np.datetime64(end)
    ):
        raise ValueError(
            "Research observations/outcomes crossed the sealed 2025/2026 boundary"
        )


def assert_research_manifest(manifest):
    if manifest.get("holdout_accessed", False) or manifest.get(
        "holdout_materialized", False
    ):
        raise ValueError("A research artifact reports held-out data materialization")
    for key in manifest.get("partitions", {}):
        import re

        years = re.findall(r"(?:^|year=)(\d{4})(?:/|$)", key)
        if len(years) != 1 or int(years[0]) >= 2025:
            raise ValueError(f"Nonresearch partition: {key}")


def require_sealed_research_policy(config, *, policy_path=POLICY):
    policy = yaml.safe_load(Path(policy_path).read_text())
    holdout = policy["holdout"]
    if holdout["state"] != "SEALED" or any(
        holdout[k]
        for k in [
            "outcome_evaluation_enabled",
            "model_fitting_enabled",
            "model_selection_enabled",
        ]
    ):
        raise ValueError(
            "The active repair pipeline requires a sealed 2025/2026 policy"
        )
    evaluation = config.get("evaluation", {})
    if evaluation and (
        evaluation["last"] >= "2025-01-01"
        or evaluation.get("holdout_start_exclusive") != "2025-01-01"
    ):
        raise ValueError("Requested evaluation extends into the sealed period")
    return policy


def evaluate_holdout(*args, **kwargs):
    raise PermissionError(
        "2025/2026 performance evaluation is disabled until the user confirms the final protocol and explicitly authorizes opening it"
    )
