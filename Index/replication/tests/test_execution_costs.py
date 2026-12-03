import numpy as np
import pandas as pd
import pytest

from index_build.execution_costs import CostModel, execute_funded, public_rates


def test_dated_stamp_duty_and_transfer_fee():
    days = pd.to_datetime(["2022-04-28", "2022-04-29", "2023-08-25", "2023-08-28"])
    stamp, transfer = public_rates(days)
    np.testing.assert_array_equal(stamp, [10., 10., 10., 5.])
    np.testing.assert_array_equal(transfer, [.2, .1, .1, .1])


def test_estimated_costs_reduce_buys_before_cash_goes_negative():
    holdings, cash, buys, sells, costs = execute_funded(
        [1_000_000., 0.], 0., [0., 1.], [True, True], [True, True],
        [1_000_000., 1_000_000.], [5_000_000., 10_000_000.], [.02, .02],
        day="2024-01-02", model=CostModel())
    assert sells[0] == 1_000_000.
    assert 0. < buys[1] < 1_000_000.
    assert cash == pytest.approx(0., abs=1e-5)
    assert costs[1] == pytest.approx(500.)
    assert costs[4] == pytest.approx(.5 * .02 * (sells[0] * np.sqrt(.2)
                                               + buys[1] * np.sqrt(buys[1] / 10_000_000)))
    assert holdings.sum() + cash + costs.sum() == pytest.approx(1_000_000.)


def test_blocked_sell_and_missing_impact_estimate_do_not_free_up_cash():
    holdings, cash, buys, sells, costs = execute_funded(
        [100., 200., 0.], 0., [0., 0., 1.], [True] * 3, [False, True, True],
        [200.] * 3, [200.] * 3, [.02, np.nan, .02], day="2024-01-02", model=CostModel())
    np.testing.assert_array_equal(holdings, [100., 200., 0.])
    assert cash == buys.sum() == sells.sum() == costs.sum() == 0.
