import numpy as np
import pandas as pd

from index_build.broad_replay import a50_caps, review_plan
from index_build.broad_inputs import COUNTS, validate_snapshots


def test_review_applies_published_changes_to_an_earlier_snapshot(monkeypatch):
    monkeypatch.setitem(COUNTS, '000905', 2)
    first, effective, observed = '2026-05-29', '2026-06-15', '2026-06-30'
    weights = {first: {'a', 'b'}, observed: {'a', 'c'}}
    changes = pd.DataFrame({'effective_date': [effective, effective], 'action': ['remove', 'add'],
                            'instrument_id': ['b', 'd'], 'source': 'CSI notice'})
    reviews, check = review_plan('000905', [first, effective, observed], weights, changes)
    assert reviews[effective].tolist() == ['a', 'd']
    assert check['next_snapshot_overlap'].iat[0] == 1


def test_a50_proxy_cap_respects_both_limits_and_preserves_remaining_ratios():
    values = pd.Series([25., 18., 15., 14., 10.] + list(np.linspace(.1, 1., 45)))
    capped = a50_caps(values)
    assert np.isclose(capped.sum(), 1)
    assert capped.max() <= .1
    assert capped.nlargest(5).sum() <= .4 + 1e-12
    assert np.isclose(capped.iloc[-1] / capped.iloc[-2], values.iloc[-1] / values.iloc[-2])


def test_recode_duplicate_requires_matching_weights(monkeypatch):
    monkeypatch.setitem(COUNTS, '000905', 2)
    weights = pd.DataFrame({'index_code': '000905', 'weight_as_of': '2024-03-29', 'source': 'DoltHub close archive',
                            'instrument_id': ['sz.300114', 'sz.302132', 'sh.600999'], 'raw_weight': [.3, .3, .7]})
    selected, checks = validate_snapshots(weights)
    assert selected['instrument_id'].tolist() == ['sz.300114', 'sh.600999']
    assert checks['raw_rows'].iat[0] == 3 and checks['unique_rows'].iat[0] == 2
