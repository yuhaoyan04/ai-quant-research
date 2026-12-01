import numpy as np
import pytest
from quant_research.factor_pool_selection import select, read_pool_year


def catalog():
    return [
        dict(name=n, family=f, status="computed", lookback_observations=w)
        for n, f, w in [
            ("a", "momentum", 20),
            ("b", "reversal", 20),
            ("c", "value", 1),
            ("d", "risk", 60),
        ]
    ]


def test_negative_aliases_and_coverage_are_selected_without_labels():
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = -1
    r = select(
        catalog(), {"a": 1, "b": 1, "c": 0.9, "d": 0.1}, ["a", "b", "c", "d"], corr
    )
    assert r["selected"] == ["a", "c"]
    assert (
        r["excluded"]["b"] == "rankx_redundant_with:a"
        and r["excluded"]["d"] == "training_coverage_below_threshold"
    )
    assert not r["uses_outcomes"]


def test_correlation_pruning_can_be_disabled_for_other_input_spaces():
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = -1
    out = select(
        catalog(),
        dict.fromkeys("abcd", 1.0),
        list("abcd"),
        corr,
        maximum_correlation=None,
    )
    assert set(out["selected"]) == set("abcd")


def test_family_request_does_not_drop_its_only_feature_due_to_an_excluded_alias():
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = -1
    r = select(
        catalog(), dict.fromkeys("abcd", 1.0), list("abcd"), corr, families=["reversal"]
    )
    assert r["selected"] == ["b"]


def test_unknown_and_pending_sources_cannot_silently_enter():
    with pytest.raises(ValueError):
        select(
            catalog(),
            dict.fromkeys("abcd", 1),
            list("abcd"),
            np.eye(4),
            families=["imaginary"],
        )
    items = catalog()
    items[0]["status"] = "awaiting_statement_source"
    with pytest.raises(ValueError):
        select(items, dict.fromkeys("abcd", 1), list("abcd"), np.eye(4))


def test_budget_and_thresholds():
    items = catalog()
    items[1]["family"] = "momentum"
    r = select(
        items, dict.fromkeys("abcd", 1.0), list("abcd"), np.eye(4), max_per_family=1
    )
    assert r["family_counts"]["momentum"] == 1
    with pytest.raises(ValueError):
        select(
            items,
            dict.fromkeys("abcd", 1.0),
            list("abcd"),
            np.eye(4),
            minimum_coverage=1.1,
        )


def test_sealed_year_rejected_before_any_source_open(tmp_path):
    with pytest.raises(PermissionError):
        read_pool_year(tmp_path / "does_not_exist", 2025)


def test_constant_feature_never_consumes_family_budget():
    items = catalog()
    items[1]["family"] = "momentum"
    corr = np.eye(4)
    corr[0, :] = np.nan
    corr[:, 0] = np.nan
    out = select(
        items, dict.fromkeys("abcd", 1.0), list("abcd"), corr, max_per_family=1
    )
    assert "a" not in out["selected"] and "b" in out["selected"]


def test_projected_reader_preserves_missing_and_rejects_target(tmp_path):
    import json, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
    from datetime import date
    from quant_research.experiment_registry import sha256_file

    path = tmp_path / "raw/year=2019/data.parquet"
    path.parent.mkdir(parents=True)
    data = pd.DataFrame(
        dict(
            security_id=["a", "b"],
            trade_date=[date(2019, 1, 2)] * 2,
            instrument_id=["a", "b"],
            available_date=[date(2019, 1, 3)] * 2,
            research_eligible=[True, False],
            factor_a=[np.nan, 2.0],
            factor_b=[1.0, 3.0],
        )
    )
    pq.write_table(pa.Table.from_pandas(data, preserve_index=False), path)
    manifest = dict(
        holdout_accessed=False,
        research_end_exclusive="2025-01-01",
        factor_columns=["factor_a", "factor_b"],
        partitions={
            "2019": {
                "path": str(path.relative_to(tmp_path)),
                "sha256": sha256_file(path),
            }
        },
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    out = read_pool_year(tmp_path, 2019, ["factor_a"])
    assert len(out) == 1 and out.factor_a.isna().all() and "factor_b" not in out
    with pytest.raises(ValueError):
        read_pool_year(tmp_path, 2019, ["vwap5d"])
