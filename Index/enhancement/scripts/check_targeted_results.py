"""Independently reconcile public targeted results, timing, attribution and accounting."""

import json

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import INDEX


ROOT = INDEX / 'enhancement/analysis/csi1000-targeted-iteration-v2'


def check_metrics(daily, table, control):
    wide = daily.pivot(index='trade_date', columns='strategy', values='net_return')
    if control == 'official':
        wide[control] = daily.groupby('trade_date').official_return.first()
    for row in table.itertuples(index=False):
        sample = wide.loc[row.first:row.last]
        r, b = sample[row.strategy], sample[control]
        active = r-b
        te = active.std()*np.sqrt(252)
        geo = np.expm1(252*(np.log1p(r)-np.log1p(b)).mean())
        if (len(sample) != row.days or sample.isna().any(axis=None)
                or not np.isclose(te, row.tracking_error, atol=1e-13)
                or not np.isclose(geo, row.geometric_net_excess, atol=1e-13)
                or te > 1e-14 and not np.isclose(252*active.mean()/te, row.active_sharpe, atol=1e-10)):
            raise ValueError(f'Metric differs from daily P&L: {row.strategy} {row.window}')


def main():
    manifest = json.loads((ROOT/'manifest.json').read_text())
    assert not manifest['formal_trading_admission'] and not manifest['holdout_accessed']
    for filename, expected in manifest['files'].items():
        assert digest(ROOT/filename) == expected, filename
    index = pd.read_csv(ROOT/'index/daily.csv')
    for row in pd.read_csv(ROOT/'index/acceptance.csv').itertuples(index=False):
        part = index.loc[index.variant.eq(row.variant)]
        active = part.total_active.dropna()
        rolling = active.rolling(row.rolling_sessions).std()*np.sqrt(252)
        assert len(part) == 2934 and len(active) == row.returns == 2933
        assert not part.trade_date.duplicated().any()
        assert np.isclose(active.std()*np.sqrt(252), row.annual_tracking_error, atol=1e-13)
        assert np.isclose(rolling.max(), row.maximum_rolling_te, atol=1e-13)
        assert int(rolling.gt(.005).sum()) == row.windows_above_0_5pct
        assert np.isclose(active.mean()*252, row.annual_mean_bias, atol=1e-13)
        assert np.isclose(part.total_nav.iloc[-1]/part.official_total_nav.iloc[-1]-1,
                          row.ending_relative_gap, atol=1e-13)
    wide = index.pivot(index='trade_date', columns='variant', values='total_return')
    affected = (wide.index.to_series().between('2014-12-15', '2014-12-31')
                | wide.index.to_series().between('2015-06-15', '2015-06-30'))
    for variant in ['exact_provider_early', 'rule_inferred_early']:
        np.testing.assert_allclose(wide.loc[~affected, variant],
                                   wide.loc[~affected, 'corrected_official_events'], atol=1e-12, rtol=0)
    inference = json.loads((ROOT/'sources/interpretation.json').read_text())
    assert len(inference['conflicting_securities']) == 2
    assert not inference['source_bytes_modified'] and not inference['original_official_early_annex_recovered']
    assert inference['old_weekly_basket_sha256'] == inference['new_weekly_basket_sha256']
    phases = json.loads((ROOT/'phase_history.json').read_text())
    assert not phases['new_independent_out_of_sample_claim']
    assert not phases['frozen_trading_policy_automatically_promoted']
    for phase in phases['phases']:
        assert digest(INDEX/'enhancement/config'/phase['spec_file']) == phase['spec_sha256']

    coverage = pd.read_csv(ROOT/'strategy/coverage.csv')
    assert coverage.signal_date.lt(coverage.trade_date).all()
    assert coverage.risk_date.lt(coverage.trade_date).all()
    assert coverage.maximum_exposure_date.lt(coverage.risk_date).all()
    forecasts = pd.read_csv(ROOT/'risk/paired_forecasts.csv')
    forecasts = forecasts.loc[forecasts.model.eq('slow')]
    calibration = pd.read_csv(ROOT/'strategy/risk_calibration.csv')
    for row in calibration.itertuples(index=False):
        past = forecasts.loc[forecasts.label_end.lt(row.risk_date)]
        expected = max(1., past.realized_variance.sum()/past.forecast_variance.sum()) if len(past) else 1.
        assert np.isclose(expected, row.variance_multiplier, atol=1e-13)
        assert len(past) == row.matured_windows
        if len(past): assert past.label_end.max() == row.latest_label_end < row.risk_date
    audit = pd.read_csv(ROOT/'strategy/target_audit.csv')
    assert audit.groupby('strategy').size().eq(257).all()
    assert audit.predicted_te.max() <= .008+1e-7 and audit.active_share.max() <= .05+1e-7
    neutral = audit.loc[audit.strategy.eq('style_neutral_cost'), ['size','value','momentum']]
    assert neutral.abs().to_numpy().max() < 1e-7
    calibrated = audit.loc[audit.strategy.str.contains('calibrated')].merge(
        calibration, on='trade_date', suffixes=('_actual','_expected'), validate='many_to_one')
    np.testing.assert_allclose(calibrated.variance_multiplier_actual, calibrated.variance_multiplier_expected)

    daily = pd.read_csv(ROOT/'strategy/daily.csv')
    stress = pd.read_csv(ROOT/'diagnostics/cost_stress_daily.csv')
    for frame in [daily, stress]:
        assert frame.groupby('strategy').size().eq(1212).all()
        assert frame.missing_weight.max() == 0 and frame.cash_cny.min() >= 0
        previous = frame.groupby('strategy').nav.shift().fillna(1e9)
        fees = frame[['commission_cny','stamp_cny','transfer_cny','half_spread_cny','impact_cny']].sum(axis=1)
        assert (frame.nav-previous-frame.overnight_pnl_cny-frame.intraday_pnl_cny+fees).abs().max() < 1e-5
        np.testing.assert_allclose(frame.nav/previous-1, frame.net_return, atol=1e-13, rtol=0)
    previous = pd.read_csv(INDEX/'enhancement/analysis/csi1000-retrospective-enhancement-v6/daily.csv')
    before = previous.pivot(index='trade_date', columns='strategy', values='net_return')
    now = daily.pivot(index='trade_date', columns='strategy', values='net_return')
    np.testing.assert_allclose(now.cost_reference, before.cost_projected_tails, atol=2e-12, rtol=0)
    np.testing.assert_allclose(now.passive_weekly, before.passive_weekly, atol=2e-12, rtol=0)
    check_metrics(daily, pd.read_csv(ROOT/'strategy/metrics.csv'), 'passive_weekly')
    check_metrics(daily, pd.read_csv(ROOT/'strategy/official_metrics.csv'), 'official')
    check_metrics(daily, pd.read_csv(ROOT/'diagnostics/paired_improvement.csv'), 'cost_reference')
    check_metrics(stress, pd.read_csv(ROOT/'diagnostics/cost_stress_metrics.csv'), 'passive_weekly')
    monthly = pd.read_csv(ROOT/'diagnostics/monthly_attribution.csv')
    gross = (daily.pivot(index='trade_date', columns='strategy', values='net_return')
             + daily.pivot(index='trade_date', columns='strategy', values='cost_fraction'))
    gross = gross.drop(columns='passive_weekly').sub(gross.passive_weekly, axis=0)
    expected = gross.groupby(gross.index.str[:7]).sum().stack().sort_index()
    for _, rows in monthly.groupby('group_type'):
        actual = rows.groupby(['month','strategy']).gross_active.sum().sort_index()
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    net = now.drop(columns='passive_weekly').sub(now.passive_weekly, axis=0)
    expected = net.groupby(net.index.str[:7]).sum().stack().sort_index()
    actual = pd.read_csv(ROOT/'diagnostics/monthly_net_active.csv').set_index(['month','strategy'])
    np.testing.assert_allclose(actual.arithmetic_net_active.sort_index(), expected, atol=1e-12, rtol=0)
    print('Targeted sources, same-window TE, matured-only calibration, paired returns and ledger reconciled')


if __name__ == '__main__':
    main()
