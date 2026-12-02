"""Explicit evaluation cannot unlock fitting or broaden historical defaults."""

import numpy as np
import pandas as pd
import pytest
import yaml
from quant_research.holdout_authorization import (
    evaluation_scope,
    validate_frozen_forecast,
)
from quant_research.research_boundary import assert_research_dates, evaluate_holdout
from quant_research.intraday_backtest import CONFIG, load_settings


def protocol(tmp_path):
    path = tmp_path / "authorized.yaml"
    config = dict(
        authorization=dict(
            state="AUTHORIZED_EVALUATION",
            user_instruction="evaluate fixed strategy",
            model_selection_enabled=False,
            holdout_label_fitting_enabled=False,
        ),
        training_cutoff_exclusive="2025-01-01",
        evaluation_start_inclusive="2025-01-01",
        evaluation_end_exclusive="2026-11-26",
    )
    path.write_text(yaml.safe_dump(config))
    return path, config


def test_explicit_scope_is_bounded_and_cannot_authorize_selection(tmp_path):
    path, config = protocol(tmp_path)
    evaluation_scope(path, "2025-01-02", "2026-11-25")
    with pytest.raises(PermissionError):
        evaluation_scope(path, "2024-12-31", "2026-11-25")
    with pytest.raises(PermissionError):
        evaluation_scope(path, "2025-01-02", "2026-11-26")
    config["authorization"]["model_selection_enabled"] = True
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(PermissionError):
        evaluation_scope(path, "2025-01-02", "2026-11-25")


def test_frozen_forecast_rejects_holdout_refit_and_mismatched_receipt(tmp_path):
    path, _ = protocol(tmp_path)
    scope = evaluation_scope(path, "2025-01-02", "2026-11-25")
    m = dict(
        holdout_accessed=True,
        training_cutoff_exclusive="2025-01-01",
        last_label_known="2024-12-31",
        evaluation_authorization_sha256=scope["config_sha256"],
    )
    dates = pd.to_datetime(["2025-01-02", "2026-11-25"])
    validate_frozen_forecast(dates, m, scope)
    for mutation in [
        dict(training_cutoff_exclusive="2026-01-01"),
        dict(last_label_known="2025-01-01"),
        dict(evaluation_authorization_sha256="different"),
        dict(holdout_accessed=False),
        dict(training_segments=[]),
    ]:
        with pytest.raises(ValueError):
            validate_frozen_forecast(dates, {**m, **mutation}, scope)


def test_historical_default_guards_remain_closed():
    with pytest.raises(ValueError):
        assert_research_dates(["2025-01-01"])
    with pytest.raises(PermissionError):
        evaluate_holdout()


def test_extended_fee_contract_is_explicit_and_bounded(tmp_path):
    from datetime import date
    from decimal import Decimal

    config = yaml.safe_load(CONFIG.read_text())
    config["research_end_exclusive"] = date(2026, 11, 26)
    path = tmp_path / "fees.yaml"
    path.write_text(yaml.safe_dump(config))
    fees = load_settings(path=path).fees
    for day in [date(2025, 1, 2), date(2026, 11, 25)]:
        f = fees.quote(day, "sh.600519", "sell", Decimal("100000"))
        assert f.stamp == Decimal("50.00") and f.transfer == Decimal("1.00")
    with pytest.raises(ValueError):
        fees.quote(date(2026, 11, 26), "sh.600519", "sell", Decimal("100000"))
