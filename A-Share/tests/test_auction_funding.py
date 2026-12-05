from datetime import date
from quant_research.auction_funding import reserve_opening_intents
from quant_research.intraday_backtest import load_settings
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from direction_account_v51 import DirectionAccount


def make_account(capital):
    a = DirectionAccount(
        load_settings(slippage="vwap_with_impact"),
        capital=capital,
        execution_mode="strict",
        clock="open",
    )
    a.begin(date(2024, 1, 3))
    return a


def intent(sid, kind="long_buy", quantity=100, upper=11.0):
    return dict(
        security_id=sid,
        instrument_id=sid,
        kind=kind,
        quantity=quantity,
        upper_limit=upper,
        reference=10.0,
        signal=date(2024, 1, 2),
    )


def test_known_limit_reservation_does_not_use_favorable_unknown_open():
    a = make_account(1000.0)
    caps, records = reserve_opening_intents(
        a, [intent("sz.000001")], {"sz.000001": 10.0}
    )
    assert caps["sz.000001", "long_buy"] == 0
    # A future opening price of 9 would make 100 shares affordable, but is not an input.
    assert records[0]["reserved_total_cash"] == 0


def test_same_auction_sale_proceeds_are_not_available_to_bids():
    a = make_account(100.0)
    a.positions = {"sz.000001": 1000}
    a.available = {"sz.000001": 1000}
    a.prices = {"sz.000001": 10.0}
    caps, records = reserve_opening_intents(
        a,
        [intent("sz.000001", "long_sell", 1000), intent("sz.000002")],
        {"sz.000001": 10.0, "sz.000002": 10.0},
    )
    assert caps["sz.000001", "long_sell"] == 1000
    assert caps["sz.000002", "long_buy"] == 0
    assert records[0]["same_auction_sale_proceeds_used"] is False


def test_unfilled_or_cheaper_bid_does_not_release_budget_to_other_auction_orders():
    a = make_account(1200.0)
    caps, records = reserve_opening_intents(
        a,
        [intent("sz.000001"), intent("sz.000002")],
        {"sz.000001": 10.0, "sz.000002": 10.0},
    )
    assert caps["sz.000001", "long_buy"] == 100 and caps["sz.000002", "long_buy"] == 0
    assert sum(r["reserved_total_cash"] for r in records) <= 1200
    assert (
        a.cash == 1200
    )  # Reservation never fabricates a fill or changes account cash.


def test_cover_can_use_own_collateral_but_other_bids_cannot_reuse_its_release():
    a = make_account(2000.0)
    a.positions = {"sz.000001": -100}
    a.available = {"sz.000001": 100}
    a.restricted = {"sz.000001": 1000.0}
    a.prices = {"sz.000001": 10.0}
    caps, records = reserve_opening_intents(
        a,
        [intent("sz.000001", "cover"), intent("sz.000002")],
        {"sz.000001": 10.0, "sz.000002": 10.0},
    )
    assert caps["sz.000001", "cover"] == 100
    assert caps["sz.000002", "long_buy"] == 0
    assert sum(r["reserved_free_cash"] for r in records) == 0
