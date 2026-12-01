import importlib
import json
from datetime import date
from pathlib import Path
import sys
import pandas as pd
from types import SimpleNamespace
import pyarrow as pa
import pyarrow.parquet as pq
from quant_research.experiment_registry import sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_liquidity_filter_uses_repaired_run_source(tmp_path, monkeypatch):
    r = importlib.import_module("run_close1d_research_replay")
    file = tmp_path / "daily/year=2020/data.parquet"
    file.parent.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "security_id": ["a", "b"],
            "trade_date": [date(2020, 1, 2)] * 2,
            "amount_mean_20d": [200e6, 50e6],
        }
    )
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), file)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "partitions": {
                    "daily/year=2020/data.parquet": {"sha256": sha256_file(file)}
                }
            }
        )
    )
    monkeypatch.setattr(r, "DAILY", tmp_path)
    result = r.read_liquidity([date(2020, 1, 2)], {100000000})
    assert result[100000000][date(2020, 1, 2)] == frozenset({"a"})


def test_recipes_are_unique_and_paired_before_fitting():
    fit = importlib.import_module("fit_platform_study")
    run = importlib.import_module("run_platform_study")
    jobs = fit.recipes()
    names, rows = run.design()
    assert len(jobs) == 33 and len({j["name"] for j in jobs}) == 33
    assert len(names) == 39 and len(rows) == 66
    assert len({r["strategy"] for r in rows}) == 66
    for model in (
        "factor",
        "ols",
        "ridge",
        "lasso",
        "elasticnet",
        "rf",
        "extratrees",
        "xgboost",
    ):
        a = next(j for j in jobs if j["name"] == "base_" + model)
        b = next(j for j in jobs if j["name"] == "pool_" + model)
        assert {k: v for k, v in a.items() if k not in ("name", "feature")} == {
            k: v for k, v in b.items() if k not in ("name", "feature")
        }
    assert all(r["settings"].get("smooth_impact_bps", 0) >= 0 for r in rows)


def test_liquid_eligibility_shortfall_leaves_unused_slots():
    r = importlib.import_module("run_close1d_research_replay")
    ordered = tuple(f"s{i}" for i in range(300))
    liquid = frozenset(ordered[:25])
    chosen = r.select_portfolio(
        ordered, {}, {}, 1300, liquid=liquid, allow_shortfall=True
    )
    assert chosen == list(ordered[:25])
    # A planned 40-slot basket with only 25 eligible names cannot become 100% invested.
    from quant_research.close1d_allocation import target_weights

    assert sum(target_weights(40, "equal")[: len(chosen)]) == 0.625
