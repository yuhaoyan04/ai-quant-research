from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from quant_research.close1d_preprocessing import (
    CONFIG, build, impute_screened_day, industry_relative, raw_units, read_split, screen_signal_rows, sector_context,
    tail_context, transform_day, unadjusted_endpoints,
)
from quant_research.experiment_registry import sha256_file


def test_sector_context_excludes_unavailable_classifications():
    day, later = date(2024, 6, 3), date(2024, 6, 4)
    table = pa.table({
        "trade_date": [day] * 6, "industry_broad_code": ["A"] * 6, "industry_snapshot_date": [day] * 6,
        "industry_update_date": [day] * 5 + [later], "momentum_20d": [1., 2., 3., 4., 5., 100.],
        "qfq_return_1d": [-1., 0., 1., 2., -2., 100.], "turnover_surprise_20d": [8., 7., 6., 5., 4., 100.],
    })
    result = sector_context(table)
    np.testing.assert_allclose(result[:5], np.tile([3., .4, np.sqrt(2), 6.], (5, 1)))
    assert np.isnan(result[5]).all()


def test_tail_context_joins_only_endpoints_on_each_stocks_signal_date():
    d, tomorrow = pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-04")
    table = pa.table({"trade_date": [d, tomorrow], "instrument_id": ["A", "A"], "amount": [950., 2000.],
                      "volume": [100., 100.], "close": [10., 20.], "high": [11., 20.], "low": [9., 20.]})
    endpoints = pd.DataFrame({"instrument_id": ["A"], "trade_date": [tomorrow],
                              "preclose1455": [19.], "tail_vwap": [20.]})
    result = tail_context(table, endpoints)
    np.testing.assert_allclose(result[0], [np.nan, np.nan, np.nan, 0, 10 / 9.5 - 1])
    np.testing.assert_allclose(result[1], [0, 20 / 19 - 1, 20 / 19 - 1, 0, 0])


def test_tail_prices_are_restored_to_raw_scale_before_daily_ratios():
    d = pd.Timestamp("2024-06-03")
    quotes = pd.DataFrame({"instrument_id": ["A"], "trade_date": [d], "preclose1455": [8.],
                           "tail_vwap": [10.]})
    scale = pd.DataFrame({"instrument_id": ["A"], "trade_date": [d], "qfq_multiplier": [.5]})
    raw = unadjusted_endpoints(quotes, scale)
    np.testing.assert_allclose(raw[["preclose1455", "tail_vwap"]], [[16., 20.]])


def test_cross_section_ties_constant_factors_and_signed_infinities():
    values = np.array([[1., -np.inf, 2., -np.inf], [1., 3., 2., np.inf], [4., np.inf, 2., np.inf]])
    rank, z = transform_day(values)
    np.testing.assert_array_equal(rank, [[-.5, -1., 0., -1.], [-.5, 0., 0., .5], [1., 1., 0., .5]])
    np.testing.assert_allclose(z[:, 0], [-1 / np.sqrt(2), -1 / np.sqrt(2), np.sqrt(2)])
    np.testing.assert_array_equal(z[:, 1:], [[-1., 0., -1.], [0., 0., 1.], [1., 0., 1.]])
    rank_one, z_one = transform_day(values[:1])
    np.testing.assert_array_equal(rank_one, [[0., 0., 0., 0.]])
    np.testing.assert_array_equal(z_one, [[0., -1., 0., -1.]])


def test_raw_transform_preserves_finite_values_and_infinity_order():
    values = np.array([[-np.inf, -5.], [1500., -3.], [np.inf, np.inf]])
    result = raw_units(values).astype(np.float32)
    np.testing.assert_array_equal(result[np.isfinite(values)], values[np.isfinite(values)])
    assert np.isfinite(result).all()
    assert (np.diff(result, axis=0) > 0).all()


def test_industry_median_uses_only_that_days_available_classifications():
    day, later = date(2024, 6, 3), date(2024, 6, 4)
    table = pa.table({
        "trade_date": [day, day, day, day, later],
        "industry_broad_code": ["12"] * 5,
        "industry_snapshot_date": [day, day, day, later, later],
        "industry_update_date": [day, day, later, day, later],
        "value": [5., 9., 200., 100., 20.],
    })
    np.testing.assert_allclose(industry_relative(table, ["value"]).ravel(), [-2., 2., np.nan, np.nan, 0.])


def test_screen_excludes_bad_status_before_estimating_cross_section():
    day = date(2024, 6, 4)
    end = date(2025, 1, 1)
    table = pa.table({"security_id": ["A", "B", "ST", "DELIST", "UNKNOWN", "AFTER"],
                      "available_date": [day] * 5 + [end], "is_st": [0, 0, 1, 0, None, 0]})
    values = np.array([[2., -np.inf], [np.nan, np.nan], [500., 1.], [600., 1.], [900., 1.], [900., 1.]])
    keep, audit = screen_signal_rows(table, {day: frozenset({"DELIST"})}, end)
    assert table.filter(pa.array(keep))["security_id"].to_pylist() == ["A", "B"]
    assert [audit[key] for key in ("st", "unknown_st", "known_listing_restriction", "execution_outside_research")] == [1] * 4
    screened = values[keep]
    impute_screened_day(screened)
    np.testing.assert_array_equal(screened, [[2., -np.inf], [2., 0.]])
    rank, _ = transform_day(screened)
    np.testing.assert_array_equal(rank, [[0., -1.], [0., 1.]])


def test_screen_uses_signal_trade_and_execution_listing_age():
    signal, execution = date(2024, 6, 3), date(2024, 6, 4)
    ids = ["eligible", "halted", "recent", "unknown"]
    table = pa.table({"security_id": ids, "instrument_id": ids, "trade_date": [signal] * 4,
                      "available_date": [execution] * 4, "is_st": [0] * 4,
                      "trade_status": [1, 0, 1, 1], "observed_trade": [True, False, True, True]})
    coverage = pd.to_datetime(pd.Series(["2024-05-05", "2024-05-01", "2024-05-06"], index=ids[:3]))
    keep, audit = screen_signal_rows(table, {}, date(2025, 1, 1), require_signal_trade=True,
                                     first_trade_dates=coverage, minimum_listing_age_days=30)
    assert keep.tolist() == [True, False, False, False]
    assert audit["excluded_signal_halt_or_no_trade"] == 1
    assert audit["excluded_recent_listing"] == 1
    assert audit["excluded_unknown_listing_age"] == 1


def test_split_build_uses_full_cross_section_and_seals_holdout(tmp_path: Path):
    source, output = tmp_path / "source", tmp_path / "prepared"
    input_days = {
        2019: [("2019-12-26", "2019-12-27", "2019-12-30", "2019-12-31"),
               ("2019-12-30", "2019-12-31", "2020-01-02", "2020-01-03")],
        2020: [("2020-12-28", "2020-12-29", "2020-12-30", "2020-12-31"),
               ("2020-12-29", "2020-12-30", "2020-12-31", "2021-01-04")],
    }
    partitions = {"daily/year=2021/data.parquet": {"sha256": "must-not-read", "rows": 3}}
    for year, days in input_days.items():
        relative = f"daily/year={year}/data.parquet"
        path = source / relative
        path.parent.mkdir(parents=True)
        table = pa.table({
            "security_id": ["A", "B", "C"] * 2, "instrument_id": ["A", "B", "C"] * 2,
            "canonical_security_day": [True] * 6, "observed_trade": [True, False, True] * 2,
            "factor": [2., 8., 4.] * 2, "close1d": [0.125, None, 0.25] * 2,
            **{key: [date.fromisoformat(day[i]) for day in days for _ in range(3)] for i, key in enumerate(
                ("trade_date", "entry_date", "exit1d_date", "label1d_known_date"))},
            "available_date": [date.fromisoformat(day[1]) for day in days for _ in range(3)],
        })
        pq.write_table(table, path)
        partitions[relative] = {"sha256": sha256_file(path), "rows": len(table)}
    (source / "manifest.json").write_text(json.dumps({
        "factor_columns": ["factor"], "target_columns": ["close1d"], "partitions": partitions,
    }))
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["panel"] = str(source)
    cfg["research"].update(start_inclusive=date(2019, 1, 1), end_exclusive=date(2021, 1, 1),
                           train_test_boundaries=[date(2020, 1, 1)])
    cfg["holdout"]["start_inclusive"] = date(2021, 1, 1)
    config = tmp_path / "protocol.yaml"
    config.write_text(yaml.safe_dump(cfg))
    manifest = build(output, config, workers=1)
    (output / "manifest.json").write_text(json.dumps(manifest))
    assert set(manifest["partitions"]) == {"2019", "2020"}
    assert not manifest["holdout_materialized"]
    assert manifest["folds"]["2020"]["train"]["eligible_rows"] == 2
    train, = read_split(output, "2020", "train", "rankx")
    assert train[0]["factor"].to_pylist() == [-1., 0.]
    assert train[1]["close1d"].to_pylist() == [0.125, 0.25]
    test, = read_split(output, "2020", "test", "rankx")
    assert test[0]["factor"].to_pylist() == [-1., 1., 0.] * 2
    assert test[0]["observed_trade"].to_pylist() == [True, False, True] * 2
    assert test[1]["close1d"].to_pylist() == [0.125, None, 0.25, None, None, None]
    assert test[1]["score_eligible"].to_pylist() == [True, False, True, False, False, False]
