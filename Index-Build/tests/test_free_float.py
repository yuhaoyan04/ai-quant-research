import json

import numpy as np
import pandas as pd

from index_build.free_float import corrected_shares, match_groups, paired_metrics, read_disclosures, reported_control_groups
from index_build.ownership_replay import a_share_fallback


def test_holder_identity_matches_alias_only_for_unambiguous_anchored_code():
    rows = pd.DataFrame({
        'holder': ['甲集团有限公司', '甲集团', '甲投资', '乙集团有限公司', '旧投资', '无数据'],
        'HOLDER_CODE': ['123', '123', '999', '999', '999', None],
    })
    rules = pd.DataFrame({
        'instrument_id': 'sh.600001', 'holder_group': ['a', 'a', 'b'],
        'name_pattern': ['^甲集团有限公司$', '^甲投资$', '^乙集团有限公司$'],
    })
    groups = match_groups(rows, rules, holder_ids=True)
    assert groups.iloc[:4].tolist() == ['a', 'a', 'a', 'b']
    assert groups.iloc[4:].isna().all()
    assert match_groups(rows, rules.iloc[:0], holder_ids=True).isna().all()


def test_reported_controller_links_only_in_scope_coordinated_holder():
    rows = pd.DataFrame({
        'holder': ['控股人', '一致行动人', '指数基金', '旧战略方', '其他人'],
        'group': pd.Series([None, None, None, 'legacy', None], dtype='string'),
        'SHARES_TYPE': ['A股', 'A股', 'A股', 'A股', 'H股'],
        'IS_SJKZR': ['1', '0', '0', '0', '1'],
        'HOLDER_TYPE': ['个人', '其它', '证券投资基金', '其它', '个人'],
        'CAMRELATION_GROUP_LABEL': ['一致行动人(1)', '一致行动人(1)', '一致行动人(1)', '', ''],
    })
    result = reported_control_groups(rows)
    assert result.loc[[0, 1, 3]].tolist() == ['controller:控股人', 'controller:控股人', 'legacy']
    assert result.loc[[2, 4]].isna().all()


def test_issuer_class_fallback_requires_public_and_compatible_a_capital():
    date = pd.to_datetime
    cap = {'sh.600001': pd.DataFrame({
        'effective_date': date(['2012-01-01', '2020-01-01']),
        'available_date': date(['2013-01-01', '2021-01-01']),
        'issued_a': [98., 98.], 'unrestricted_a': [60., 60.], 'TOTAL_SHARES': [200., 98.],
    })}
    plans = pd.DataFrame({
        'instrument_id': 'sh.600001',
        'ref': date(['2012-06-30', '2014-06-29', '2014-06-29', '2024-06-27']),
        'effective_date': date(['2012-07-01', '2014-06-30', '2014-06-30', '2024-06-28']),
        'raw_float': [60., 60., 72., 60.],
        'banded': [72., 72., 72., 72.],
    })
    audit = a_share_fallback(plans, cap, 'ref', 'raw_float', 'banded')
    np.testing.assert_allclose(plans['banded'], [72., 68.6, 72., 72.])
    assert audit[0].index.tolist() == [1]

def test_shareholder_deduction_uses_announced_unrestricted_a_shares_only():
    positions = pd.DataFrame({
        'instrument_id': ['sh.600000'] * 3,
        'ref': pd.to_datetime(['2015-06-11', '2015-06-12', '2015-06-15']),
        'effective': pd.to_datetime(['2015-06-12', '2015-06-15', '2015-06-16']),
        'raw': [90., 90., 90.], 'banded': [90., 90., 90.],
    })
    reports = pd.DataFrame({
        'instrument_id': 'sh.600000',
        'report_date': pd.to_datetime(['2015-03-31', '2015-06-01']),
        'available_date': pd.to_datetime(['2015-06-12', '2015-06-15']),
        'issued_a_shares': [100., 100.], 'strategic_a_shares': [77.1, 0.],
        'holder_groups': ['parent', ''], 'source': ['q1', 'update'],
    })
    result, used = corrected_shares(positions, reports, 'ref', 'effective', 'raw', 'banded')
    np.testing.assert_allclose(result['start_shares'], [90., 13., 90.])
    assert used['ref'].iat[0] == pd.Timestamp('2015-06-12')


def test_cumulative_difference_is_only_calculated_over_contiguous_returns():
    dates = pd.date_range('2024-01-02', periods=4)
    frame = pd.DataFrame({
        'index_code': '000852', 'trade_date': dates, 'model': 'dated_bands',
        'price_return': [np.nan, .02, np.nan, .03], 'total_return': [np.nan, .02, np.nan, .03],
        'official_price_return': [np.nan, .01, .01, .01],
        'official_total_return': [np.nan, .01, .01, .01],
    })
    contender = frame.assign(model='shareholder_bands', price_return=[np.nan, .015, np.nan, .02],
                             total_return=[np.nan, .015, np.nan, .02])
    summary, segments = paired_metrics(frame, contender)
    assert summary['paired_days'].eq(2).all()
    total = segments.loc[segments['basis'].eq('total')]
    assert total['anchor'].tolist() == [dates[0], dates[2]]
    np.testing.assert_allclose(total['baseline_difference_pp'], [1., 2.])
    np.testing.assert_allclose(total['new_difference_pp'], [.5, 1.])


def test_mixed_class_holder_deducts_only_a_shares(tmp_path):
    date = '2026-03-31'
    known = '2026-04-30'
    common = dict(SECUCODE='601998.SH', END_DATE=date, NOTICE_DATE=known, UPDATE_DATE=known, IS_REPORT='1')
    raw = [
        {**common, 'HOLDER_NAME': name, 'SHARES_TYPE': share_class, 'HOLD_NUM': amount,
         'LISTED_SHARES_RATIO': ratio}
        for name, share_class, amount, ratio in [
            ('parent', 'A股,H股', 600, 50), ('a', 'A股', 100, 12.5),
            ('b', 'A股', 40, 5), ('c', 'A股', 8, 1),
        ]
    ]
    (tmp_path / 'holders-601998.json').write_text(json.dumps({'records': raw}))
    equity = {'sh.601998': pd.DataFrame({
        'effective_date': [pd.Timestamp(date)], 'available_date': [pd.Timestamp(known)],
        'issued_a': [1000], 'unrestricted_a': [800],
    })}
    rules = pd.DataFrame({'instrument_id': ['sh.601998'], 'holder_group': ['group'], 'name_pattern': ['^parent$']})
    disclosures = read_disclosures(tmp_path, rules, equity)
    assert disclosures['issued_a_shares'].iat[0] == 1000
    assert disclosures['strategic_a_shares'].iat[0] == 400
