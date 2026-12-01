from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_close5d_pipeline import gaussian, target_values
from quant_research.intraday_backtest import Replay, load_settings


def test_gaussian_transform_keeps_ties_finite_and_column_order():
    a = np.array([[0., 9.], [0., 8.], [1., 7.], [2., 6.]])
    result = gaussian(a)
    assert np.isfinite(result).all()
    assert result[0, 0] == result[1, 0] < result[2, 0] < result[3, 0]
    np.testing.assert_allclose(result[:, 1], -result[::-1, 1])
    np.testing.assert_allclose(gaussian(np.ones((5, 2))), 0)


@pytest.mark.parametrize('mode', ['raw', 'winsor', 'zscore', 'gaussian'])
def test_label_transform_cannot_use_future_dates(mode):
    y = np.array([-.2, .01, .1, -.1, .02, .2])
    dates = np.array(['2019-12-20'] * 3 + ['2019-12-23'] * 3, dtype='datetime64[D]')
    before = target_values(y, dates, mode)
    y[3:] = [100, 200, 300]
    after = target_values(y, dates, mode)
    np.testing.assert_array_equal(before[:3], after[:3])


def test_integrated_market_impact_is_invariant_to_splitting_before_price_rounding():
    r = Replay(load_settings(slippage='vwap_with_impact'))
    from decimal import Decimal
    _, full, _ = r._price('buy', 1200, 500, 0, Decimal(10), Decimal(0))
    _, first, _ = r._price('buy', 400, 500, 0, Decimal(10), Decimal(0))
    _, second, _ = r._price('buy', 800, 500, 400, Decimal(10), Decimal(0))
    assert float(full) == pytest.approx(float((400*first + 800*second)/1200), rel=1e-12)


def test_cached_scores_reject_changed_training_settings(tmp_path):
    import yaml
    from run_close5d_pipeline import fit
    cfg = {'scores': str(tmp_path), 'inputs': 'frozen.yaml', 'variants': {'ridge': 'raw'}, 'xgb': {}, 'seed': 42}
    (tmp_path/'manifest.json').write_text('{}')
    (tmp_path/'training_config.yaml').write_text(yaml.safe_dump(cfg))
    fit(cfg, 1)
    cfg['variants'] = {'ridge': 'gaussian'}
    with pytest.raises(ValueError, match='Training settings changed'):
        fit(cfg, 1)
