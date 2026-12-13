import numpy as np
import pandas as pd

from index_research.statistics import bootstrap, drawdown, holm, metrics


def account(r):
    n = len(r)
    return pd.DataFrame(
        dict(
            trade_date=pd.date_range("2023-01-01", periods=n).astype(str),
            net_return=r,
            nav=100 * np.cumprod(1 + r),
            fees_cny=np.ones(n),
            cost_fraction=np.ones(n) * 0.0001,
            turnover_one_way=np.ones(n) * 0.001,
        )
    )


def test_relative_geometric_and_top_days_are_compounded_ratios():
    b = account(np.array([0.01, -0.03, 0.02, 0.01, -0.01, 0.03, -0.02]))
    s = account(
        b.net_return.to_numpy()
        + np.array([0.003, -0.001, 0.002, -0.004, 0.001, 0.002, -0.001])
    )
    m = metrics(s, b)
    relative = (1 + s.net_return.to_numpy()) / (1 + b.net_return.to_numpy())
    assert np.isclose(m["geometric_net_active"], relative.prod() ** (252 / len(b)) - 1)
    z = np.sort(np.log(relative))
    assert np.isclose(
        m["top5_log_relative_neutralized_geometric_net_active"],
        np.expm1(z[:-5].sum() * 252 / len(b)),
    )
    assert np.isclose(
        m["realized_annual_te"], (s.net_return - b.net_return).std() * np.sqrt(252)
    )


def test_holm_and_initial_peak_drawdown():
    assert np.allclose(holm([0.03, 0.01, 0.2]), [0.06, 0.03, 0.2])
    assert np.isclose(drawdown([0.9, 1.2, 0.5]), -0.5)
    assert np.isclose(drawdown([0.9]), -0.1)


def test_paired_bootstrap_reproducible_and_centered_null():
    r = np.sin(np.arange(90)) * 0.01
    b = account(r)
    s = account(r + 0.001 + np.cos(np.arange(90)) * 0.0001)
    a = bootstrap(s, b, 20, draws=200, seed=852)
    assert a == bootstrap(s, b, 20, draws=200, seed=852)
    assert a["net_positive_centered_one_sided_p"] == 1 / 201
    assert a["geometric_net_active_ci95"][0] > 0
    assert a["active_ir_ci95"][0] > 2
