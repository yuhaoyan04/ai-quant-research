from decimal import Decimal as D
from quant_research.close1d_allocation import cap_account_targets


def test_cap_applies_across_sleeves_preserves_integer_total():
    desired = [{"a": 1000, "b": 200}, {"a": 2000}, {"a": 3000}]
    clipped, stats = cap_account_targets(
        desired, {}, {"a": D(10), "b": D(5)}, D(1000000), D(".015")
    )
    assert [t.get("a", 0) for t in clipped] == [250, 500, 750]
    assert clipped[0]["b"] == 200
    assert desired[0]["a"] == 1000
    assert stats["name_cap_clipped"] == 1
    assert stats["pretrade_target_max_weight"] == 0.015


def test_unknown_quote_cannot_create_new_inventory():
    clipped, stats = cap_account_targets(
        [{"a": 200, "b": 100}, {"a": 200}], {"a": 100}, {}, D(10000), D(".015")
    )
    assert sum(t.get("a", 0) for t in clipped) == 100
    assert all("b" not in t for t in clipped)
    assert stats["name_cap_unpriced"] == 2


def test_cap_is_intent_not_fabricated_fill():
    holdings = {"a": 1000}
    clipped, _ = cap_account_targets(
        [holdings], holdings, {"a": D(10)}, D(10000), D(".015")
    )
    assert clipped == [{"a": 15}]
    assert holdings == {
        "a": 1000
    }  # an unfillable sale must leave the actual holdings alone


def test_zero_and_fractional_share_limits():
    clipped, stats = cap_account_targets(
        [{"a": 100}, {"a": 100}], {}, {"a": D(99999)}, D(100000), D(".015")
    )
    assert clipped == [{}, {}]
    assert stats["pretrade_target_max_weight"] == 0
