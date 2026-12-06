import numpy as np
import pandas as pd
import pytest

from index_build.execution_costs import CostModel, execute_funded, reserve_auction_buys
from index_build.opening_research import five_session_labels, paired_scores


def test_real_ex_reference_and_open_gap_are_separate_in_both_labels():
    sessions = pd.bdate_range("2024-01-02", periods=9)
    quotes = pd.DataFrame({"security_id": "A", "trade_date": sessions, "open": 10.,
                           "close": 10., "pre_close": 10., "observed_trade": True, "qfq_status": "linked"})
    # Cash ex-date: 10 previous close, 9 reference, 9.2 actual opening.
    quotes.loc[2, ["open", "close", "pre_close"]] = [9.2, 9.4, 9.]
    # Stock split: no economic move when both prices halve.
    quotes.loc[3, ["open", "close", "pre_close"]] = [4.7, 4.7, 4.7]
    quotes.loc[4:, ["open", "close", "pre_close"]] = 4.7
    # Ordinary exit day sharply gaps down and recovers before the close.
    quotes.loc[6, "open"] = 4.23
    result = five_session_labels(quotes, sessions).iloc[0]
    assert result.close5d == pytest.approx(9.4 / 9 - 1)
    assert result.open5d == pytest.approx(9.4 / 9 * .9 - 1)
    assert result.label_known_date == sessions[7]
    assert five_session_labels(quotes.drop(index=3), sessions).iloc[0][["open5d", "close5d"]].isna().all()
    quotes.loc[3, "qfq_status"] = "unconfirmed_action_break"
    assert five_session_labels(quotes, sessions).iloc[0][["open5d", "close5d"]].isna().all()


def test_ridge_pair_purges_maturity_and_scores_rows_with_unknown_future_targets():
    dates = pd.bdate_range("2024-01-02", periods=5)
    x = pd.MultiIndex.from_product([dates, ["A", "B", "C"]],
                                   names=["trade_date", "security_id"]).to_frame(index=False)
    x["available_date"] = x.trade_date
    x["factor"] = np.tile([-1., 0., 1.], len(dates))
    mature = x.trade_date.lt(dates[2])
    labels = x[["trade_date", "security_id"]].assign(
        label_known_date=dates[-1], close5d=-x.factor, open5d=x.factor)
    labels.loc[mature, "label_known_date"] = dates[2]
    scores, audit = paired_scores(x, labels, ["factor"], dates[-1], first_train=dates[0])
    assert audit["train_rows"] == 6
    assert set(scores.security_id) == {"A", "B", "C"}
    assert np.allclose(scores.close5d, -scores.open5d)
    labels.loc[~mature, ["open5d", "close5d"]] = np.nan
    changed, _ = paired_scores(x, labels, ["factor"], dates[-1], first_train=dates[0])
    pd.testing.assert_frame_equal(scores, changed)


def test_opening_sale_cannot_fund_a_same_auction_buy():
    holdings, cash, buys, sells, costs = execute_funded(
        [1_000., 0.], 0., [0., 1.], [True, True], [True, True], [1_000.] * 2,
        [20_000.] * 2, [.02, .02], day="2023-08-28", model=CostModel(add_exchange_fees=True),
        reuse_sale_proceeds=False)
    assert holdings.sum() == buys.sum() == 0.
    assert sells.sum() == 1_000.
    assert cash + costs.sum() == pytest.approx(1_000.)
    assert costs[0] == pytest.approx(1_000. * 3.541 / 10_000)
    assert CostModel(add_exchange_fees=True).effective_commission_bp("2023-08-25") == pytest.approx(3.687)


def test_auction_buys_stay_capped_at_preopen_reserved_size():
    model = CostModel(commission_bp=0, half_spread_bp=0, impact_coefficient=0)
    fraction = reserve_auction_buys(np.array([110.]), 100., np.array([10_000.]), np.array([.02]),
                                   day="2024-01-02", model=model)
    holding, cash, buys, _, _ = execute_funded(
        [0.], 100., [.9], [True], [True], [100.], [10_000.], [.02], day="2024-01-02",
        model=model, reserved_buy_fraction=fraction, reuse_sale_proceeds=False,
    )
    assert fraction == pytest.approx(100 / (110 * 1.00001))
    assert buys[0] == pytest.approx(90. * fraction)
    assert holding[0] == pytest.approx(buys[0])
    assert cash > 10.
