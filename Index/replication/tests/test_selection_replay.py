import numpy as np
import pandas as pd

from index_build.selection_replay import apply_a_share_capital, halt_exclusions


def test_class_capital_uses_effective_and_disclosed_history():
    market = pd.DataFrame({
        'instrument_id': 'sh.688347', 'trade_date': pd.to_datetime(['2024-01-02', '2024-01-03', '2024-01-04']),
        'mark': 10., 'total_shares': 150., 'circulating_shares': 40., 'size': 1500.,
    })
    equity = {'sh.688347': pd.DataFrame({
        'effective_date': pd.to_datetime(['2024-01-01', '2024-01-04']),
        'available_date': pd.to_datetime(['2024-01-03', '2024-01-02']),
        'issued_a': [55., 65.], 'TOTAL_SHARES': 150.,
    })}
    coverage = apply_a_share_capital(market, equity)
    np.testing.assert_allclose(market['size'], [1500., 550., 650.])
    assert coverage['observations'].iat[0] == 2


def test_long_halt_screen_uses_only_sessions_before_cutoff():
    sessions = pd.bdate_range('2006-01-04', '2024-12-31').difference(pd.DatetimeIndex(['2024-06-17']))
    panels = []
    for stock, start, end in [('ongoing', '2024-02-19', '2024-05-15'),
                              ('recent', '2024-02-19', '2024-04-12'),
                              ('future', '2024-04-15', '2024-06-10')]:
        dates = pd.bdate_range('2024-01-01', '2024-07-01')
        dates = dates.intersection(sessions)
        halted = (dates >= start) & (dates <= end)
        panels.append(pd.DataFrame({'security_id': stock, 'trade_date': dates, 'available_date': dates,
                                    'trade_status': np.where(halted, 0, 1), 'observed_trade': ~halted}))
    exclusions, _ = halt_exclusions(pd.concat(panels), sessions, sessions[-1])
    assert set(exclusions[pd.Timestamp('2024-06-18')]) == {'ongoing', 'recent'}
