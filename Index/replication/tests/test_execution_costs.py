import numpy as np
import pandas as pd
import pytest

from index_build.execution_costs import CostModel, cost_aware_scale, execute_funded, public_rates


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


def test_cost_aware_tilt_keeps_the_target_already_held():
    scale, saving = cost_aware_scale([.5, .5], [.54, .46], [540_000., 460_000.], 0.,
                                    [1e7, 1e7], [.025, .025], day="2024-01-02",
                                    model=CostModel(), target_penalty_bp=3.)
    assert (scale, saving) == (1., 0.)


def test_cost_aware_tilt_scales_down_when_switching_has_costs():
    scale, saving = cost_aware_scale([.5, .5], [.54, .46], [460_000., 540_000.], 0.,
                                    [1e6, 1e6], [.05, .05], day="2024-01-02",
                                    model=CostModel(), target_penalty_bp=3.)
    assert 0 <= scale < 1
    assert saving > 0


def test_fill_shortfall_reconciles_four_reasons():
    detail = {}
    execute_funded([200., 200., 200., 0., 0.], 0., [0., 0., 0., .5, .5],
                   [True] * 5, [True, False, True, True, True], [100.] * 5,
                   [1_000.] * 5, [np.nan, .01, .01, .01, .01],
                   day="2024-01-02", model=CostModel(), diagnostics=detail)
    assert detail["missing_input_cny"] == pytest.approx(200.)
    assert detail["direction_blocked_cny"] == pytest.approx(200.)
    assert detail["capacity_blocked_cny"] == pytest.approx(500.)
    assert detail["cash_blocked_cny"] > 100.
    accounted = sum(detail[key] for key in ("missing_input_cny", "direction_blocked_cny", "capacity_blocked_cny",
                                            "cash_blocked_cny", "filled_cny"))
    assert accounted == pytest.approx(detail["desired_cny"])
