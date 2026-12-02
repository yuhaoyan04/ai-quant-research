"""Narrow evaluation authorization; historical research remains sealed by default."""

from pathlib import Path
import pandas as pd
import yaml
from quant_research.research_review import checked_file, digest


def evaluation_scope(path, first, last):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    a = cfg["authorization"]
    if (
        a["state"] != "AUTHORIZED_EVALUATION"
        or not a["user_instruction"]
        or a["model_selection_enabled"]
        or a["holdout_label_fitting_enabled"]
    ):
        raise PermissionError(
            "Evaluation requires explicit fixed-protocol authorization"
        )
    start, end, cutoff = map(
        pd.Timestamp,
        [
            cfg["evaluation_start_inclusive"],
            cfg["evaluation_end_exclusive"],
            cfg["training_cutoff_exclusive"],
        ],
    )
    if not (
        cutoff == start == pd.Timestamp("2025-01-01")
        and start
        <= pd.Timestamp(first)
        <= pd.Timestamp(last)
        < end
        <= pd.Timestamp("2027-01-01")
    ):
        raise PermissionError("Requested dates exceed the fixed evaluation scope")
    return dict(config_sha256=digest(path), start=start, end=end, cutoff=cutoff)


def validate_frozen_forecast(dates, manifest, scope):
    dates = pd.DatetimeIndex(dates)
    cutoff, known = pd.Timestamp(manifest["training_cutoff_exclusive"]), pd.Timestamp(
        manifest["last_label_known"]
    )
    if (
        not manifest.get("holdout_accessed")
        or not len(dates)
        or dates.isna().any()
        or not known < cutoff == scope["cutoff"] <= dates.min()
        or dates.max() >= scope["end"]
        or dates.min() < scope["start"]
        or manifest.get("evaluation_authorization_sha256") != scope["config_sha256"]
        or "training_segments" in manifest
    ):
        raise ValueError(
            "Evaluation forecasts must use one immutable pre-holdout model"
        )


def frozen_exposures(root, last, scope):
    import json
    import numpy as np

    root = Path(root)
    m = json.loads((root / "manifest.json").read_text())
    path = root / m["exposure"]["path"]
    checked_file(path, m["exposure"]["sha256"])
    f = pd.read_parquet(path)
    f.trade_date = pd.to_datetime(f.trade_date)
    validate_frozen_forecast(f.trade_date, m, scope)
    if (
        f.trade_date.duplicated().any()
        or list(f.columns) != ["trade_date", "external_ridge"]
        or not np.isfinite(f.external_ridge).all()
        or not f.external_ridge.between(0, 1).all()
    ):
        raise ValueError("Invalid frozen market exposures")
    f = f.loc[f.trade_date.le(pd.Timestamp(last))]
    return {"external_ridge": dict(zip(f.trade_date.dt.date, f.external_ridge))}, dict(
        manifest_sha256=digest(root / "manifest.json"),
        training_cutoff_exclusive=m["training_cutoff_exclusive"],
        last_label_known=m["last_label_known"],
        evaluation_authorization_sha256=scope["config_sha256"],
    )
