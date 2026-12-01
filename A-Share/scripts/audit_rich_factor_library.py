"""Verify raw inheritance, availability, and cross-sectional formulas independently."""

import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file

P = ROOT / "data/processed/a_share_factor_library_v29"


def rank_available(x):
    result = np.full(len(x), np.nan)
    valid = ~np.isnan(x)
    v = x[valid]
    if not len(v):
        return result
    _, ix, counts = np.unique(v, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - counts + (counts + 1) / 2
    result[valid] = 2 * (ranks[ix] - 1) / (len(v) - 1) - 1 if len(v) > 1 else 0
    return result


def run():
    m = json.loads((P / "manifest.json").read_text())
    c = json.loads((P / "catalog.json").read_text())
    assert (
        sha256_file(P / "catalog.json") == m["catalog_sha256"]
        and not m["holdout_accessed"]
        and not m["labels_read"]
    )
    names = m["factor_columns"]
    assert len(names) == len(set(names)) == 261
    assert not set(names) & {x["name"] for x in c["pending_financial"]}
    parent = ROOT / "data/processed/a_share_repaired_research_v24"
    pm = json.loads((parent / "manifest.json").read_text())
    old = ROOT / "data/processed/a_share_feature_expansion_v28"
    vm = json.loads((old / "manifest.json").read_text())
    inherited = 0
    cross_checked = 0
    rows = 0
    infinite = 0
    for year, part in sorted(m["partitions"].items()):
        assert int(year) < 2025
        path = P / part["path"]
        assert sha256_file(path) == part["sha256"]
        data = pq.ParquetFile(path).read().to_pandas()
        rows += len(data)
        assert (
            len(data) == part["rows"]
            and not data.duplicated(["security_id", "trade_date"]).any()
        )
        assert (
            pd.to_datetime(data.trade_date).dt.year.eq(int(year)).all()
            and pd.to_datetime(data.available_date)
            .gt(pd.to_datetime(data.trade_date))
            .all()
        )
        assert set(data.columns) == set(
            [
                "security_id",
                "trade_date",
                "instrument_id",
                "available_date",
                "research_eligible",
                *names,
            ]
        )
        infinite += int(np.isinf(data[names].to_numpy()).sum())
        # Full original 61 columns: exact cell preservation including missingness.
        base = (
            pq.ParquetFile(parent / f"daily/year={year}/data.parquet")
            .read(columns=["security_id", "trade_date", *pm["factor_columns"]])
            .to_pandas()
            .sort_values(["trade_date", "security_id"], ignore_index=True)
        )
        assert data[["security_id", "trade_date"]].equals(
            base[["security_id", "trade_date"]]
        )
        np.testing.assert_array_equal(
            data[pm["factor_columns"]], base[pm["factor_columns"]]
        )
        inherited += len(data) * len(pm["factor_columns"])
        # v28's published 32 columns on its eligible universe are exact controls.
        original = (
            pq.ParquetFile(old / vm["partitions"][year]["path"])
            .read()
            .to_pandas()
            .sort_values(["trade_date", "security_id"], ignore_index=True)
        )
        current = data.loc[data.research_eligible].reset_index(drop=True)
        assert current[["security_id", "trade_date"]].equals(
            original[["security_id", "trade_date"]]
        )
        np.testing.assert_array_equal(
            current[vm["factor_columns"]], original[vm["factor_columns"]]
        )
        inherited += len(current) * len(vm["factor_columns"])
        columns = [
            "earnings_yield_ttm",
            "momentum_120d",
            "roe_proxy",
            "book_to_price_mrq",
            "momentum_60d",
            "log_float_mcap",
            "turnover_mean_20d",
            "amihud_20d",
        ]
        pairs = [
            ("value_momentum_interaction", 0, 1),
            ("quality_value_interaction", 2, 3),
            ("quality_momentum_interaction", 2, 4),
            ("size_liquidity_interaction", 5, 6),
            ("value_illiquidity_interaction", 0, 7),
        ]
        for _, day in current.groupby("trade_date", sort=False):
            ranks = [rank_available(day[x].to_numpy()) for x in columns]
            for name, a, b in pairs:
                np.testing.assert_allclose(
                    day[name],
                    ranks[a] * ranks[b],
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                )
            size = day.log_float_mcap.to_numpy()
            valid = np.isfinite(size)
            if valid.sum() >= 3 and size[valid].std() > 1e-12:
                z = (size[valid] - size[valid].mean()) / size[valid].std()
                cube = z**3
                residual = cube - cube.mean() - z * (z @ cube) / (z @ z)
                np.testing.assert_allclose(
                    day.nonlinear_size_residual.to_numpy()[valid],
                    residual,
                    rtol=1e-10,
                    atol=1e-10,
                )
            cross_checked += len(day) * 6
        print("Independent library audit", year, len(data), flush=True)
    audit = {
        "holdout_accessed": False,
        "labels_read": False,
        "rows": rows,
        "factors": len(names),
        "raw_cells": rows * len(names),
        "raw_infinite_cells": infinite,
        "inherited_cells_verified_exactly": inherited,
        "cross_section_formula_cells_checked": cross_checked,
        "new_time_series_backend_cells_checked": m[
            "independent_backend_verified_finite_cells"
        ],
        "backend_maximum_normalized_error": m["maximum_normalized_error"],
        "all_available_dates_after_signal": True,
        "pending_columns_materialized": 0,
        "manifest_sha256": sha256_file(P / "manifest.json"),
        "catalog_sha256": sha256_file(P / "catalog.json"),
    }
    (P / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    run()
