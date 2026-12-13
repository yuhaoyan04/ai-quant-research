"""Hand-calculated ledger examples test the maintained implementation directly."""
import numpy as np
import pandas as pd
import pytest
from quant_research.account_audit_v89 import reconcile, metrics


def account():
    dates = ['2025-01-02', '2025-01-03']
    nav = pd.DataFrame(dict(trade_date=dates, nav=[1e8, 1e8 + 45],
        cash=[1e8, 1e8 - 1005], return_=[0, 45 / 1e8],
        overnight_pnl=[0, 0], intraday_pnl=[0, 50], corporate_action_pnl=[0, 0],
        fees=[0, 5], borrow_fee=[0, 0])).rename(columns={'return_': 'return'})
    pos = pd.DataFrame([dict(trade_date=dates[1], security_id='A', shares=100,
        mark=10.5, value=1050, **{f'sleeve_{i}_shares': 100 if i == 0 else 0 for i in range(5)})])
    fills = pd.DataFrame([dict(signal_date=dates[0], trade_date=dates[1], security_id='A',
        reference_at=dates[1]+' 09:29:00', submitted_at=dates[1]+' 09:29:59',
        fill_at=dates[1]+' 09:30:00', side='buy', shares=100, old_shares=0, new_shares=100,
        fee=5, commission=5, stamp=0, transfer=0, fixed_fee=0, notional=1000,
        fill_price=10, cash_before=1e8, cash_after=1e8-1005)])
    sleeves = pd.DataFrame([dict(trade_date=d, sleeve=i,
        nav=2e7 + (45 if k == 1 and i == 0 else 0),
        cash=2e7 - (1005 if k == 1 and i == 0 else 0),
        return_contribution=45/1e8 if k == 1 and i == 0 else 0)
        for k, d in enumerate(dates) for i in range(5)])
    return nav, pos, fills, pd.DataFrame(), pd.DataFrame(), sleeves


def test_single_buy_marks_to_close_and_charges_fee_once():
    errors = reconcile(*account())
    assert max(errors.values()) < 1e-6


@pytest.mark.parametrize('corruption', ['cash', 'position', 'fee', 'clock'])
def test_corrupted_account_is_rejected(corruption):
    nav, pos, fills, claims, flows, sleeves = account()
    if corruption == 'cash': nav.loc[1, 'cash'] -= 5
    if corruption == 'position': pos.loc[0, 'value'] += 10
    if corruption == 'fee': fills.loc[0, 'fee'] += 5
    if corruption == 'clock': fills.loc[0, 'signal_date'] = fills.loc[0, 'trade_date']
    with pytest.raises(ValueError): reconcile(nav, pos, fills, claims, flows, sleeves)


def test_metrics_use_initial_capital_and_include_first_day_loss():
    result = metrics([90., 99.], ['2025-01-02', '2025-01-03'], initial=100.)
    assert result['max_drawdown'] == pytest.approx(.1)
    assert result['sharpe'] == pytest.approx(0, abs=1e-12)
    assert result['cagr'] == pytest.approx(np.expm1(np.log(.99)*365.25))
