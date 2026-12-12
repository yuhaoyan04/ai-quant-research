"""Verify the reader presentation and preserve all parent financial evidence."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from check_research_v2 import INDEX, current_release, public_path, sha

ALLOWED_SUPERSEDED = {'PROJECT.md', 'README.md', 'verify_public.py',
                      'enhancement/scripts/check_research_v2.py'}


def verify_parent(index, release):
    parent_path = index/release['parent_release']
    if sha(parent_path) != release['parent_release_sha256']:
        raise ValueError('Historical publication contract changed')
    parent = json.loads(parent_path.read_text())['public_files_sha256']
    current = release['public_files_sha256']
    changed = {n for n, pin in parent.items() if current.get(n) != pin}
    snapshots = release['superseded_files']
    if changed != set(snapshots) or not changed <= ALLOWED_SUPERSEDED:
        raise ValueError('Reader revision changes a financial/scientific artifact')
    for name, archived in snapshots.items():
        p = Path(archived)
        if p.is_absolute() or '..' in p.parts or not archived.startswith('enhancement/analysis/csi1000-reader-report-20261212-v1/previous/'):
            raise ValueError('Unexpected historical snapshot path')
        if sha(index/p) != parent[name]:
            raise ValueError('Historical snapshot does not match original contract')
    return len(parent)-len(changed)


def main():
    release = json.loads(current_release().read_text())
    assert release['presentation_only'] and release['strategy_replayed'] is False
    unchanged = verify_parent(INDEX, release)
    for name, pin in release['public_files_sha256'].items():
        assert sha(public_path(name)) == pin, name
    report = (INDEX/'PROJECT.md').read_text()
    assert '冻结v1未通过' not in report and '研究如何递进' not in report
    assert '<!-- READER_MAIN_METRICS -->' not in report
    images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', report)
    assert len(images) == 5 and all((INDEX/p).is_file() for p in images)
    for number in range(1, 6):
        assert f'*图{number}｜' in report
    for link in re.findall(r'\]\(([^)]+)\)', report):
        if '://' in link or link.startswith('#'):
            continue
        assert (INDEX/link.split('#')[0]).exists(), link
    evidence = INDEX/'enhancement/analysis/csi1000-reader-strategy-evidence-20261212-v1'
    metrics = pd.read_csv(evidence/'metrics.csv', float_precision='round_trip')
    assert len(metrics) == 9 and metrics.strategy.eq('hgb_mean_fast20').all()
    for window in ['2020-2024', '2025-2026_to_Nov25', '2025', '2026_YTD']:
        row = metrics.loc[metrics.window.eq(window)].iloc[0]
        expected = (f'| {row.days} | {row.active_ir:.4f} | {row.geometric_net_active*100:+.4f}% | '
                    f'{row.realized_annual_te*100:.4f}% | {row.relative_max_drawdown*100:.4f}% |')
        assert expected in report, window
    cases = pd.read_csv(INDEX/'enhancement/analysis/csi1000-reader-data-cost-figures-20261212-v1/action_cases.csv')
    assert len(cases) == 2
    np.testing.assert_allclose(cases.raw_open_gap, cases.observed_open/cases.prior_close-1, atol=1e-14)
    np.testing.assert_allclose(cases.reference_open_gap, cases.observed_open/cases.official_reference-1, atol=1e-14)
    fees = pd.read_csv(INDEX/'enhancement/analysis/csi1000-reader-data-cost-figures-20261212-v1/fee_schedule.csv')
    parts = fees[['commission_bp','regulatory_bp','handling_bp','transfer_bp','half_spread_bp']].sum(axis=1)
    np.testing.assert_allclose(fees.buy_bp, parts, atol=1e-14)
    np.testing.assert_allclose(fees.sell_bp, parts+fees.sell_stamp_bp, atol=1e-14)
    print(json.dumps(dict(passed=True, presentation_figures=5,
                         unchanged_parent_files=unchanged, historical_snapshots=4,
                         strategy_replayed=False, private_files_opened=0)))


if __name__ == '__main__':
    main()
