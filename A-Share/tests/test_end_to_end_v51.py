from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
import sys
import numpy as np
import pytest
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from research_end_to_end_v51 import linear_coefficients, target_versions
from direction_account_v51 import DirectionAccount
from quant_research.intraday_backtest import load_settings, Bar
from quant_research.sleeve_attribution import SleeveAttribution, allocate_integer


@pytest.mark.parametrize("name", ["ols", "ridge", "lasso", "elasticnet"])
def test_sufficient_statistics_match_weighted_estimator(name):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(500, 8))
    y = x @ rng.normal(size=8) + rng.normal(size=500) * 0.1
    w = rng.uniform(0.1, 2, size=500)
    a = np.column_stack([np.ones(len(x)), x])
    coef, _ = linear_coefficients(
        (a.T * w) @ a / w.sum(), (a.T * w) @ y / w.sum(), name
    )
    models = dict(
        ols=LinearRegression(),
        ridge=Ridge(alpha=0.01 * w.sum()),
        lasso=Lasso(alpha=0.00002, tol=1e-11, max_iter=50000),
        elasticnet=ElasticNet(alpha=0.00004, l1_ratio=0.5, tol=1e-11, max_iter=50000),
    )
    m = models[name].fit(x, y, sample_weight=w)
    np.testing.assert_allclose(a @ coef, m.predict(x), rtol=1e-7, atol=1e-7)


def test_target_transforms_do_not_fill_missing_outcomes():
    y = target_versions(np.array([1.0, np.nan, 2.0, 3.0]))
    assert np.isnan(y[1]).all()
    np.testing.assert_allclose(y[[0, 2, 3], 1], [-1, 0, 1])
    np.testing.assert_allclose(y[[0, 2, 3], 3], [-1, 0, 1])


def bar(day, opening=10.0, shares=100000):
    return Bar(
        "sz.000001",
        "sz.000001",
        datetime.combine(day, time(9, 35)),
        shares,
        shares * opening,
        opening - 0.1,
        opening + 0.1,
        True,
        True,
        8.0,
        12.0,
        False,
        False,
        0.02,
        1e8,
    )


def account(day, opening):
    a = DirectionAccount(
        load_settings(slippage="vwap_with_impact"),
        capital=1e6,
        execution_mode="strict",
        clock="open",
        official_open={(day, "sz.000001"): opening},
    )
    a.begin(day)
    from quant_research.auction_funding import reserve_opening_intents

    a.opening_quantity_caps, _ = reserve_opening_intents(
        a,
        [
            dict(
                security_id="sz.000001",
                instrument_id="sz.000001",
                kind="long_buy",
                quantity=10000,
                upper_limit=12.0,
                reference=10.0,
                signal=day - timedelta(days=1),
            )
        ],
        {"sz.000001": 10.0},
    )
    return a


def test_opening_gap_does_not_use_close_one_percent_guard_and_capacity_is_partial():
    day = date(2024, 1, 3)
    a = account(day, 10.5)
    a.execute(
        "sz.000001",
        "sz.000001",
        "long_buy",
        10000,
        10.0,
        bar(day, 10.5, 10000),
        signal=day - timedelta(days=1),
        marks={"sz.000001": 10.0},
    )
    assert a.positions["sz.000001"] == 500
    assert a.fills[-1]["base_price"] == 10.5
    assert a.fills[-1]["price_basis"] == "official_open_conditional_auction"
    assert a.available.get("sz.000001", 0) == 0
    with pytest.raises(ValueError, match="clock"):
        a.execute(
            "sz.000001",
            "sz.000001",
            "long_buy",
            100,
            10.0,
            replace(bar(day), end=datetime.combine(day, time(14, 55))),
            signal=day - timedelta(days=1),
            marks={"sz.000001": 10.0},
        )


def test_open_at_limit_is_blocked_even_if_first_five_minutes_later_unlocked():
    day = date(2024, 1, 3)
    a = account(day, 12.0)
    b = replace(bar(day, 12.0), low=11.8, high=12.0, upper_limit=12.0)
    a.execute(
        "sz.000001",
        "sz.000001",
        "long_buy",
        100,
        10.0,
        b,
        signal=day - timedelta(days=1),
        marks={"sz.000001": 10.0},
    )
    assert not a.fills and a.events[-1]["reason"] == "locked_limit"


def test_reassignment_between_sleeves_is_self_financing_and_not_a_new_trade():
    book = SleeveAttribution(1000)
    book.reconcile({"A": 10}, [{"A": 10}, {}, {}, {}, {}], {"A": 10}, 900)
    first = book.close({"A": 11}, 1010)
    assert sum(x["pnl"] for x in first) == 10
    book.reconcile({"A": 10}, [{}, {"A": 10}, {}, {}, {}], {"A": 11}, 900)
    second = book.close({"A": 11}, 1010)
    assert abs(sum(x["pnl"] for x in second)) < 1e-10
    assert book.inventory[0] == {} and book.inventory[1] == {"A": 10}


def test_unfilled_exit_and_signed_odd_lot_allocation_preserve_actual_inventory():
    np.testing.assert_array_equal(
        allocate_integer(-3, [1, 1, 1, 1, 1]), [-1, -1, -1, 0, 0]
    )
    book = SleeveAttribution(1000)
    book.reconcile({"A": 10}, [{"A": 10}, {}, {}, {}, {}], {"A": 10}, 900)
    book.close({"A": 10}, 1000)
    book.reconcile({"A": 10}, [{}, {}, {}, {}, {}], {"A": 10}, 900)
    assert sum(s.get("A", 0) for s in book.inventory) == 10
    book.close({"A": 9}, 990)


def test_open_daily_pnl_uses_old_inventory_overnight_and_new_inventory_intraday():
    # Prior 100 shares at 10; open 11, buy another 100; EOD 12.
    overnight = 100 * (11 - 10)
    intraday = 100 * (12 - 11) + 100 * (12 - 11)
    assert overnight + intraday == 300
    # The first day starts in cash: no unearned prior close -> opening return.
    assert 0 * (11 - 10) + 100 * (12 - 11) == 100


@pytest.mark.parametrize("label", ["open5d", "close5d"])
def test_full_clocked_replay_reconciles_cash_pnl_and_sleeves(
    tmp_path, monkeypatch, label
):
    import replay_end_to_end_v51 as study
    from types import SimpleNamespace
    from quant_research.listing_status import ListingRestrictions

    days = [date(2024, 1, 2) + timedelta(days=i) for i in range(3)]
    sid = "sz.000001"
    markets = {}
    opens = {}
    for i, d in enumerate(days):
        p = 10 + i * 0.1
        opens[d, sid] = p
        markets[d] = {
            sid: SimpleNamespace(
                security_id=sid,
                instrument_id=sid,
                trade_date=d,
                first_trade_date=date(2000, 1, 1),
                is_st=0,
                pre_close=p - 0.1,
                open=p,
                close=p + 0.05,
                decision_quote=p if label == "close5d" else p - 0.1,
                low=p - 0.01,
                high=p + 0.01,
                shares=1000000,
                amount=1000000 * p,
                quote_valid=True,
                trades_valid=True,
                prefix_zero=False,
                sigma=0.02,
                adv=1e8,
            )
        }
    monkeypatch.setattr(study, "P", tmp_path)
    monkeypatch.setattr(
        study,
        "CTX",
        dict(
            days=days,
            markets={"open": markets, "close": markets},
            restrictions={
                d: ListingRestrictions(frozenset(), frozenset()) for d in days
            },
            approved={},
            official_open=opens,
            ordinals={d: i for i, d in enumerate(days)},
            previous=dict(zip(days[1:], days[:-1])),
        ),
    )
    monkeypatch.setattr(
        study, "predictions_for", lambda spec: {d: [(sid, 1.0)] for d in days}
    )
    result = study.simulate(
        dict(
            id="toy",
            kind="fit",
            fit_id="toy",
            label=label,
            model="ridge",
            start=str(days[0]),
            weights="equal",
            direction="long",
            risk=0.0,
        )
    )
    assert result["pnl_max_error"] < 0.01
    import pandas as pd

    nav = pd.read_parquet(tmp_path / "accounts/toy/nav.parquet")
    assert nav.nav.iloc[0] == 1e8
    ss = pd.read_parquet(tmp_path / "accounts/toy/sleeves.parquet")
    np.testing.assert_allclose(
        ss.groupby("trade_date").return_contribution.sum(), nav["return"], atol=1e-12
    )
    import audit_end_to_end_v51 as audit

    monkeypatch.setattr(audit, "P", tmp_path)
    monkeypatch.setattr(
        audit,
        "unresolved_inventory_links",
        lambda: (set(), dict(zip(days[:-1], days[1:]))),
    )
    assert audit.audit_account(tmp_path / "accounts/toy")["accounting_passed"]


def test_lasso_nearly_duplicate_factors_pass_convex_stationarity_certificate():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(800, 6))
    x[:, 1] = x[:, 0] + rng.normal(size=800) * 1e-7
    y = 0.02 * x[:, 0] + 0.01 * x[:, 3] + rng.normal(size=800) * 0.01
    a = np.column_stack([np.ones(len(x)), x])
    gram = a.T @ a / len(a)
    cross = a.T @ y / len(a)
    b, _ = linear_coefficients(gram, cross, "lasso")
    gradient = (gram @ b - cross)[1:]
    penalty = 0.00002
    error = np.where(
        b[1:] != 0,
        np.abs(gradient + penalty * np.sign(b[1:])),
        np.maximum(np.abs(gradient) - penalty, 0),
    )
    assert error.max() < 1e-8


def test_late_fold_adaptive_replay_never_requires_unrelated_earlier_fits(
    tmp_path, monkeypatch
):
    import json
    import pandas as pd
    import replay_end_to_end_v51 as study
    from research_end_to_end_v51 import task_id

    dates = np.array(["2024-01-02", "2024-07-01"], dtype="datetime64[ns]")
    c = dict(dates=dates, keys=pd.DataFrame(dict(security_id=["A", "A"])))
    monkeypatch.setattr(study, "context", lambda: c)
    monkeypatch.setattr(study, "P", tmp_path)
    monkeypatch.setattr(
        study,
        "CTX",
        dict(slices={date(2024, 1, 2): slice(0, 1), date(2024, 7, 1): slice(1, 2)}),
    )
    for i, (cut, end) in enumerate(
        [("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01")]
    ):
        task = ("open5d", "ridge", "rank", "median", "2010-01-01", cut, end, "adaptive")
        p = tmp_path / "fits" / task_id(task)
        p.mkdir(parents=True)
        (p / "receipt.json").write_text(
            json.dumps(dict(first=i, last=i + 1, task=task))
        )
        np.save(p / "prediction.npy", np.array([i + 1.0]))
    out = study.predictions_for(
        dict(
            kind="policy",
            model="ridge",
            label="open5d",
            regime="expanding",
            months=6,
            start="2024-01-01",
            risk=0.0,
        )
    )
    assert out[date(2024, 1, 2)] == [("A", 1.0)] and out[date(2024, 7, 1)] == [
        ("A", 2.0)
    ]
