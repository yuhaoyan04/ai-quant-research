"""Read-only verification of the published v2 aggregates; never opens private data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

INDEX = Path(__file__).resolve().parents[2]
RELEASE = INDEX / 'enhancement/analysis/csi1000-research-v2-release-20261211-v1/release.json'
EVAL = INDEX / 'enhancement/analysis/csi1000-research-v2-complete-evaluation-20261211-v1'
PASSIVE, OLD = 'passive_weekly', 'hgb_mean_fast20'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_path(relative):
    p = Path(relative)
    forbidden = {'.parquet', '.pkl', '.joblib'}
    if p.is_absolute() or '..' in p.parts or 'data' in p.parts or p.suffix.lower() in forbidden:
        raise ValueError('Not a public Index artifact: ' + relative)
    target = (INDEX / p).resolve()
    if not target.is_relative_to(INDEX.resolve()):
        raise ValueError('Path escapes Index')
    resolved = target.relative_to(INDEX.resolve())
    if 'data' in resolved.parts or resolved.suffix.lower() in forbidden:
        raise ValueError('Resolved target is private: ' + relative)
    return target


def current_release():
    """Follow a hash-bound publication pointer; historical contracts stay intact."""
    pointer = INDEX / 'enhancement/config/publication.json'
    if not pointer.exists():
        return RELEASE
    binding = json.loads(pointer.read_text())
    target = public_path(binding['release'])
    if target.suffix != '.json' or sha(target) != binding['sha256']:
        raise ValueError('Publication pointer does not match its release')
    return target


def close(x, y, label):
    if not np.allclose(x, y, rtol=1e-10, atol=1e-12, equal_nan=True):
        raise ValueError('Aggregate mismatch: ' + label)


def main():
    release = json.loads(current_release().read_text())
    assert release['development_only'] and release['post2024_new_candidates_accessed'] is False
    assert release['independent_holdout_validated'] is False and release['formal_trading_admission'] is False
    for name, pin in release['public_files_sha256'].items():
        assert sha(public_path(name)) == pin, name
    d = pd.read_csv(EVAL / 'daily.csv', float_precision='round_trip')
    r = d.pivot(index='trade_date', columns='strategy', values='net_return').sort_index()
    assert r.shape == (1212, 16) and r.index[0] == '2020-01-02' and r.index[-1] == '2024-12-31'
    assert not r.isna().any(axis=None) and not d.duplicated(['trade_date', 'strategy']).any()
    assert np.isfinite(r).all(axis=None) and (r > -1).all(axis=None)
    m = pd.read_csv(EVAL / 'metrics.csv', float_precision='round_trip')
    assert len(m) == 90 and not m.duplicated(['candidate', 'window']).any()
    for row in m.itertuples(index=False):
        selected = r if row.window == 'full' else r.loc[r.index.str.startswith(str(row.window))]
        a = selected[row.candidate].to_numpy() - selected[PASSIVE].to_numpy()
        z = np.log1p(selected[row.candidate]) - np.log1p(selected[PASSIVE])
        close(row.active_ir, np.sqrt(252) * a.mean() / a.std(ddof=1), row.candidate + ' IR')
        close(row.realized_annual_te, np.sqrt(252) * a.std(ddof=1), row.candidate + ' TE')
        close(row.geometric_net_active, np.expm1(252 * z.mean()), row.candidate + ' relative return')
        stress = z.to_numpy().copy()
        stress[np.argsort(-stress, kind='stable')[:5]] = 0
        close(row.top5_log_relative_neutralized_geometric_net_active,
              np.expm1(252 * stress.mean()), row.candidate + ' concentration')
        assert row.days == len(selected)
    for arm, q in d.groupby('strategy'):
        q = q.sort_values('trade_date').set_index('trade_date')
        close(q.net_active, r[arm] - r[PASSIVE], arm + ' active bridge')
        close(q.gross_active - q.incremental_cost, q.net_active, arm + ' cost bridge')
        previous_nav = q.prior_stock_cny + q.prior_cash_cny
        close(q.net_return + q.cost_fraction,
              (q.overnight_pnl_cny + q.intraday_pnl_cny) / previous_nav, arm + ' fee addition')
    summary = json.loads((EVAL / 'summary.json').read_text())
    full = m.loc[m.window.eq('full')].set_index('candidate')
    for g in summary['gates']:
        arm = g['candidate']; f = full.loc[arm]
        a = r[arm] - r[PASSIVE]
        max252 = a.rolling(252).std().max() * np.sqrt(252)
        expected = dict(ir_at_least2=bool(f.active_ir >= 2), positive_net=bool(f.geometric_net_active > 0),
                        actual_te_within008=bool(f.realized_annual_te <= .008),
                        max252_within008=bool(max252 <= .008),
                        no_outer_flags=not any(g['outer_counts'].values()),
                        all_years_positive=bool(m.loc[m.candidate.eq(arm) & m.window.ne('full'), 'geometric_net_active'].gt(0).all()))
        for k, v in expected.items(): assert g[k] == v, (arm, k)
        assert g['numeric_target_met'] == all(expected.values())
        assert g['independent_holdout_validated'] is False
        close(g['max252'], max252, arm + ' rolling risk')
    pairs = pd.read_csv(EVAL / 'paired.csv')
    assert len(pairs) == 56 and pairs.groupby('block_sessions').size().eq(28).all()
    assert set(pairs.block_sessions) == {20, 60} and pairs.draws.eq(2000).all()
    for n in [16, 20, 26, 28]:
        assert f'holm{n}_net' in pairs and f'holm{n}_delta_ir' in pairs
    # Historical validation is an immutable separate result, never the new winner's test.
    old = pd.read_csv(INDEX / 'enhancement/analysis/csi1000-final-evaluation-20261211-v1/metrics.csv')
    old_full = old.loc[old.window.eq('full')].iloc[0]
    assert .7797 < old_full.active_ir < .7798 and old_full.days == 459
    print(json.dumps(dict(passed=True, public_files=len(release['public_files_sha256']),
                         development_accounts=16, account_days=len(d), metrics=len(m),
                         independent_holdout_validated=False, private_files_opened=0)))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
