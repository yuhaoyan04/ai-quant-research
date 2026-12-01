from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal as D
import pytest
from quant_research.intraday_backtest import (
    Replay,
    Order,
    Bar,
    load_settings,
    split_parent_quantity,
)

DAY = date(2024, 6, 19)
SID = "sh.600000"


def order(q, side="buy", code=SID, limit=None):
    return Order(
        "one",
        code,
        code,
        side,
        q,
        DAY - timedelta(days=1),
        datetime.combine(DAY, time(14, 49)),
        datetime.combine(DAY, time(14, 45)),
        5.0,
        limit,
    )


def bar(price=5.0, q=100000, code=SID):
    return Bar(
        code,
        code,
        datetime.combine(DAY, time(14, 55)),
        q,
        float(D(str(price)) * q),
        float(price) - 0.02,
        float(price) + 0.02,
        True,
        True,
        4.0,
        6.0,
    )


@pytest.mark.parametrize(
    "code,q,closing,expected",
    [
        (SID, 1000100, False, (1000000, 100)),
        ("sh.688001", 100001, False, (99801, 200)),
        (SID, 1000017, True, (1000000, 17)),
        ("bj.920001", 1000001, False, (999901, 100)),
    ],
)
def test_parent_children_respect_configured_quantity_limits(code, q, closing, expected):
    assert split_parent_quantity(code, q, closing=closing) == expected
    assert sum(expected) == q


def test_average_fill_rounds_total_cash_instead_of_every_share_price():
    settings = replace(
        load_settings(slippage="vwap_with_impact"),
        max_participation=D(".05"),
        average_fill_price=True,
    )
    r = Replay(settings, initial_cash=D("100000"))
    r.begin(DAY)
    r.submit(order(1000))
    (f,) = r.execute([bar()])
    assert f.price == D("5.001") and f.notional == D("5001")
    assert f.execution_slippage == D("1.000")
    assert r.cash == D("100000") - f.notional - f.fees.total
    old = Replay(replace(settings, average_fill_price=False), initial_cash=D("100000"))
    old.begin(DAY)
    old.submit(order(1000))
    (legacy,) = old.execute([bar()])
    assert legacy.price == D("5.01") and legacy.execution_slippage == D("10.00")


def test_average_price_still_respects_order_limit_and_volume():
    r = Replay(
        replace(
            load_settings(slippage="vwap_with_impact"),
            average_fill_price=True,
            max_participation=D(".05"),
        )
    )
    r.begin(DAY)
    r.submit(order(1000, limit=5.0))
    assert not r.execute([bar()])
    assert r.pending == {"one": 1000}


def test_expire_window_keeps_actual_fills_and_never_carries_a_live_remainder():
    r = Replay(load_settings(slippage="vwap_only"))
    r.begin(DAY)
    r.submit(order(1000))
    (f,) = r.execute([bar(q=10000)])
    assert f.shares == 500
    before = (r.cash, r.positions.copy())
    assert r.expire_window_orders() == 500
    assert r.pending == {} and before == (r.cash, r.positions)
    e = r.events[-1]
    assert (e.status, e.reason, e.remaining) == ("expired", "execution_window_end", 500)
    r.close({SID: 5.0})
    r.begin(date(2024, 6, 20))
    assert not r.execute([])


def test_child_fee_minimum_sums_child_charges_with_exact_total_notional():
    settings = replace(
        load_settings(slippage="vwap_only"), fee_scope="child", split_parent_orders=True
    )
    r = Replay(settings)
    r.begin(DAY)
    o = order(1000100)
    price = D("5.0000001")
    fees, count = r._fees(o, 1000100, price, 0)
    assert count == 2
    total = (price * 1000100).quantize(D(".01"))
    # Most of the trade is one large child; the last 100 shares incur a separate minimum.
    assert fees.commission > D("5")
    assert fees.total == fees.commission + fees.stamp + fees.transfer + fees.fixed
    parent = settings.fees.quote(DAY, SID, "buy", total)
    assert fees.commission > parent.commission


def test_cash_search_can_afford_exact_minimum_star_quantity():
    settings = replace(
        load_settings(slippage="vwap_only"), fee_scope="child", split_parent_orders=True
    )
    r = Replay(settings, initial_cash=D("1005.1"))
    r.begin(DAY)
    r.submit(order(201, code="sh.688001"))
    (f,) = r.execute([bar(code="sh.688001")])
    assert f.shares == 200 and r.cash >= 0


def test_low_price_spread_floor_is_a_cost_scenario_not_per_share_rounding():
    settings = replace(
        load_settings(slippage="vwap_with_impact"),
        average_fill_price=True,
        half_spread_tick_floor=D(".5"),
        max_participation=D(".05"),
    )
    r = Replay(settings)
    r.begin(DAY)
    r.submit(order(1000))
    (f,) = r.execute([bar()])
    assert f.half_spread_bps == D("10") and f.price == D("5.005")
    assert f.execution_slippage == D("5")


def test_archived_execution_refuses_changed_config_in_same_output(
    tmp_path, monkeypatch
):
    import json
    import sys
    from pathlib import Path
    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_execution_operations as operations

    output = tmp_path / "results"
    (output / "runs").mkdir(parents=True)
    (output / "runs/manifest.json").write_text("{}")
    (output / "protocol.json").write_text(
        json.dumps({"config_sha256": "previous-version"})
    )
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"output": str(output)}))
    monkeypatch.setattr(operations, "CONFIG", config)
    with pytest.raises(ValueError, match="new output version"):
        operations.run(1)


def test_backtest_decisions_do_not_require_future_labels_at_year_end(tmp_path):
    import json
    import pandas as pd
    from quant_research.experiment_registry import sha256_file
    from stage_close1d_research_replay import screened_score_targets

    days = pd.bdate_range("2024-12-20", periods=6)
    frame = pd.DataFrame(
        {
            "security_id": ["sh.600000"] * 5,
            "trade_date": days[:-1],
            "available_date": days[1:],
            "score": [1.0] * 5,
        }
    )
    frame.to_parquet(tmp_path / "scores.parquet", index=False)
    receipt = {
        "holdout_accessed": False,
        "listing_notices_sha256": "fixture",
        "strategies": {"rankx_dummy": "score"},
        "scores": {
            "path": "scores.parquet",
            "sha256": sha256_file(tmp_path / "scores.parquet"),
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(receipt))
    legacy, _, _ = screened_score_targets(tmp_path, days, 100)
    complete, _, _ = screened_score_targets(
        tmp_path, days, 100, complete_decisions=True
    )
    assert legacy.trade_date.tolist() == days[1:-2].tolist()
    assert complete.trade_date.tolist() == days[1:].tolist()
    assert complete.trade_date.max() < pd.Timestamp("2025-01-01")
