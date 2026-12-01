import numpy as np
import pandas as pd

from quant_research.close5d_risk_controls import exposures_from_prices


def test_exposure_controls_use_only_completed_prices_and_stay_long_only():
    dates = pd.bdate_range("2018-01-01", periods=600)
    rng = np.random.default_rng(42)
    close = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0.0002, 0.012, size=(600, 2)), axis=0)) * 1000,
        index=dates.date,
        columns=["sh.000852", "sh.000905"],
    )
    before = exposures_from_prices(close)
    close.iloc[450:] *= 3
    after = exposures_from_prices(close)
    for mode, exposure in before.items():
        a = pd.Series(exposure)
        b = pd.Series(after[mode])
        np.testing.assert_array_equal(a.iloc[:450], b.iloc[:450])
        assert np.isfinite(a).all() and a.between(0, 1).all()


def test_new_controls_remain_finite_on_constant_prices():
    dates = pd.bdate_range("2018-01-01", periods=300)
    close = pd.DataFrame(100.0, index=dates.date, columns=["sh.000852", "sh.000905"])
    for values in exposures_from_prices(close).values():
        assert np.isfinite(list(values.values())).all()


def test_stock_gates_use_each_signal_day_and_treat_missing_as_ineligible():
    from quant_research.close5d_risk_controls import stock_gate_sets

    frame = pd.DataFrame(
        {
            "security_id": ["a", "b", "a"],
            "trade_date": pd.to_datetime(
                ["2023-01-03", "2023-01-03", "2023-01-04"]
            ).date,
            "ma_gap_20d": [0.1, -0.1, 0.8],
            "ma_gap_60d": [-0.1, 0.1, 0.8],
            "max_drawdown_60d": [0.05, 0.15, 0.3],
            "close": [6.0, 3.0, 10.0],
        }
    )
    before = stock_gate_sets(frame)
    frame.loc[2, ["ma_gap_20d", "ma_gap_60d", "max_drawdown_60d", "close"]] = np.nan
    after = stock_gate_sets(frame)
    day = frame.trade_date.iloc[0]
    for name in before:
        assert before[name].get(day) == after[name].get(day)
    assert before["above20"][day] == frozenset(["a"])
    assert before["dd20"][day] == frozenset(["a", "b"])
    assert before["dd10"][day] == frozenset(["a"])
    assert before["price5"][day] == frozenset(["a"])


def test_external_controller_rejects_unbounded_or_future_values(tmp_path):
    import json
    from quant_research.close5d_risk_controls import external_exposures
    from quant_research.experiment_registry import sha256_file
    from datetime import date
    import pytest

    for day, value, valid in [
        ("2020-01-02", 0.5, True),
        ("2020-01-02", -0.1, False),
        ("2020-01-02", 1.1, False),
        ("2020-01-02", np.inf, False),
        ("2025-01-02", 0.5, False),
    ]:
        pd.DataFrame(
            {"trade_date": pd.to_datetime([day]), "external_ridge": [value]}
        ).to_parquet(tmp_path / "exposures.parquet", index=False)
        receipt = {
            "holdout_accessed": False,
            "research_end_exclusive": "2025-01-01",
            "last_label_known": "2019-12-31",
            "training_cutoff_exclusive": "2020-01-01",
            "exposure": {
                "path": "exposures.parquet",
                "sha256": sha256_file(tmp_path / "exposures.parquet"),
            },
        }
        (tmp_path / "manifest.json").write_text(json.dumps(receipt))
        if valid:
            exposures, provenance = external_exposures(tmp_path, date(2024, 12, 31))
            assert exposures["external_ridge"][date(2020, 1, 2)] == 0.5
            assert provenance["last_label_known"] == "2019-12-31"
        else:
            with pytest.raises(ValueError):
                external_exposures(tmp_path, date(2024, 12, 31))
    receipt["last_label_known"] = "2020-01-01"
    (tmp_path / "manifest.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="mature"):
        external_exposures(tmp_path, date(2024, 12, 31))
