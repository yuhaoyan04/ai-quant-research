import numpy as np
import pandas as pd

from index_build.replication import Rule, banded_shares, cap_weights, daily_valuation, review_dates, select


def test_ex_dividend_and_bonus_keep_cash_out_of_price_index():
    quotes = pd.DataFrame({
        'observed_trade': [True, True, False], 'return_reference_consistent': [True, True, False],
        'pre_close': [9.5, 5., np.nan], 'quote': [9.5, 5., np.nan], 'trade_status': [1, 1, 0],
        'cash': [.5, 0., np.nan], 'bonus': [0., 1., np.nan], 'rights': [0., 0., np.nan],
        'rights_proceeds': [0., 0., np.nan],
    })
    quote, price_basis, total_basis, shares, halt, missing, unknown = daily_valuation(quotes, pd.Series([10., 10., 10.]))
    np.testing.assert_allclose(quote / price_basis - 1, [-.05, 0., 0.])
    np.testing.assert_allclose(quote / total_basis - 1, [0., 0., 0.])
    np.testing.assert_allclose(shares, [1., 2., 1.])
    assert halt.tolist() == [False, False, True]
    assert not missing.any() and not unknown.any()


def test_csi_share_bands_and_chinext_weight_cap():
    circulating = np.array([9., 15., 15.1, 43.8, 80., 80.1])
    np.testing.assert_allclose(banded_shares(circulating, np.full(6, 100.)), [9, 15, 20, 50, 80, 100])
    weights = cap_weights(pd.Series([65., 22., 5., 4., 2., 1., 1.]), .20)
    assert np.isclose(weights.sum(), 1)
    assert weights.max() <= .20
    assert np.isclose(weights.iloc[-2] / weights.iloc[-3], .5)


def test_small_cash_per_share_difference_preserves_price_return():
    quotes = pd.DataFrame({
        'observed_trade': [True], 'return_reference_consistent': [True], 'trade_status': [1],
        'pre_close': [204.62], 'quote': [202.60], 'cash': [5.028], 'bonus': [0.], 'rights': [0.],
        'rights_proceeds': [0.],
    })
    _, price_basis, total_basis, _, _, _, unknown = daily_valuation(quotes, pd.Series([209.63]))
    assert price_basis.iloc[0] == 209.63
    assert total_basis.iloc[0] == 204.62
    assert not unknown.iloc[0]


def test_old_sample_liquidity_buffer_and_turnover_limit():
    ranked = pd.DataFrame({'avg_amount': [90, 80, 70, 60, 50, 40, 30, 20, 10, 100, 55, 45]},
                          index=list('abcdefghijkl'))
    incumbents = pd.Index(list('bcdefghikl'))
    rule = Rule('test', 10, .83, 1., 8, 15)
    chosen = select(ranked, rule, incumbents)
    assert len(chosen) == 10
    assert len(chosen.index.difference(incumbents)) == 1
    assert 'i' in chosen.index


def test_review_uses_next_actual_trading_session():
    sessions = pd.bdate_range('2023-01-01', '2024-06-30').difference(pd.DatetimeIndex(['2024-06-17']))
    reviews = review_dates(sessions, pd.Timestamp('2024-06-18'), sessions[-1])
    assert reviews[-1] == (pd.Timestamp('2024-04-30'), pd.Timestamp('2024-06-14'), pd.Timestamp('2024-06-18'))
