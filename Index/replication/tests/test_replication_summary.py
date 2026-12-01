import numpy as np
import pandas as pd

from index_build.replication_summary import nav_series


def test_adjusted_official_nav_uses_baseline_dividend_factor_and_independent_final_nav():
    dates = pd.bdate_range('2024-01-01', periods=127)
    base = pd.DataFrame({'trade_date': dates, 'variant': 'baseline', 'official_price_return': 0.,
                         'official_total_return': 0., 'price_return': 0., 'total_return': 0.})
    columns = ['official_price_return', 'official_total_return', 'price_return', 'total_return']
    base.loc[0, columns] = np.nan
    base.loc[1, columns] = [-.04, 0., -.05, 0.]
    final = base.assign(variant='final')
    final.loc[1, ['price_return', 'total_return']] = [-.03, .001]
    actual = nav_series(pd.concat([base, final]), 'baseline', 'final')
    np.testing.assert_allclose(actual.loc[1, ['official_price_nav', 'adjusted_official_nav', 'replica_total_nav']]
                               .astype(float), [96., 96. / .95, 100.1])
