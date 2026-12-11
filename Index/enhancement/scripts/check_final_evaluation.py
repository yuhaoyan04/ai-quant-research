"""Read-only public reconciliation of the final historical evaluation.

Licensed inputs are not opened. Their independent stock-level audit is separately
hash-bound; public validation does not pretend to rerun that private audit.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

INDEX = Path(__file__).resolve().parents[2]
ANALYSIS = INDEX/'enhancement/analysis'
STUDY = ANALYSIS/'csi1000-final-reserved-20261211-v1'
STATS = ANALYSIS/'csi1000-final-evaluation-20261211-v1'
FREEZE = ANALYSIS/'csi1000-final-freeze-20261211-v1'
AUDIT = ANALYSIS/'csi1000-final-reserved-independent-audit-20261211-v1'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def near(a, b, atol=1e-11):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=atol, equal_nan=True)


def bundle(p):
    m = read(p/'manifest.json')
    for n, h in m.get('files_sha256', {}).items():
        assert sha(p/n) == h, (p, n)
    return m


def check(require_seal=False):
    attempt = read(FREEZE/'attempt-001.json')
    assert attempt['attempt'] == 1 and attempt['legacy_test_exposure'] is True
    assert attempt['pristine_holdout_claim'] is False
    assert sha(FREEZE/'pretest-packet.json') == attempt['pretest_packet_sha256']
    packet = read(FREEZE/'pretest-packet.json')
    for name, h in packet['files_sha256'].items():
        assert sha(INDEX/name) == h, name
    assert sha(STUDY/'inputs-v2.json') == attempt['inputs_sha256']
    assert sha(FREEZE/'protocol.json') == attempt['protocol_sha256']
    assert sha(Path(__file__).with_name('summarize_final_reserved.py')) == attempt['statistics_source_sha256']
    lock = read(STUDY/'inputs-v2.json')
    public_bound_files = 0
    for original, h in lock['files_sha256'].items():
        if '/Index/' not in original:
            continue
        relative = original.split('/Index/', 1)[1]
        if relative.startswith(('enhancement/data/', 'replication/data/')):
            continue
        assert sha(INDEX/relative) == h, relative
        public_bound_files += 1
    for pkg, h in lock['public_manifest_sha256'].items():
        assert sha(ANALYSIS/pkg/'manifest.json') == h, pkg
        bundle(ANALYSIS/pkg)
    assert read(STUDY/'consumed.json')['attempt_sha256'] == sha(FREEZE/'attempt-001.json')
    assert not (STUDY/'failure.log').exists()
    source, results, audited = bundle(STUDY), bundle(STATS), bundle(AUDIT)
    assert results['producer_sha256'] == attempt['statistics_source_sha256']
    assert results['source_manifest_sha256'] == sha(STUDY/'manifest.json')
    assert audited['study_manifest_sha256'] == sha(STUDY/'manifest.json') and audited['passed'] is True
    assert audited['source_sha256'] == sha(Path(__file__).with_name('audit_final_reserved.py'))
    audit = read(AUDIT/'receipt.json')
    assert audit['passed'] and (audit['accounts'], audit['account_days'], audit['decision_groups']) == (4, 1836, 392)
    assert audit['private_files_sha256'] == source['private_files_sha256']
    assert not (AUDIT/'failure.log').exists()
    from check_final_reserved_statistics import verify as verify_statistics
    statistical_receipt = ANALYSIS/'csi1000-final-statistics-independent-audit-20261211-v1/receipt.json'
    assert verify_statistics() == read(statistical_receipt)
    d = pd.read_csv(STUDY/'daily.csv', float_precision='round_trip')
    assert set(d.strategy) == {'hgb_mean_fast20', 'passive_weekly'} and len(d) == 918
    assert not d.duplicated(['strategy', 'trade_date']).any()
    for _, x in d.groupby('strategy'):
        x = x.sort_values('trade_date')
        prior = x.prior_stock_cny+x.prior_cash_cny
        near(x.nav, x.close_stock_cny+x.post_trade_cash_cny, 1e-4)
        near(x.nav, prior+x.overnight_pnl_cny+x.intraday_pnl_cny-x.fees_cny, 1e-4)
        near(x.post_trade_cash_cny, x.prior_cash_cny+x.sell_cny-x.buy_cny-x.fees_cny, 1e-4)
        near(x.post_trade_stock_cny, x.opening_stock_cny+x.buy_cny-x.sell_cny, 1e-4)
        near(x.net_return, x.nav/prior-1)
        near(x.cost_fraction, x.fees_cny/prior)
        near(prior.iloc[1:], x.nav.iloc[:-1], 1e-4)
        assert (x.post_trade_cash_cny >= -1e-4).all()
    s = d[d.strategy.eq('hgb_mean_fast20')].sort_values('trade_date').reset_index(drop=True)
    b = d[d.strategy.eq('passive_weekly')].sort_values('trade_date').reset_index(drop=True)
    assert s.trade_date.equals(b.trade_date) and len(s) == 459
    assert (s.trade_date.iat[0], s.trade_date.iat[-1]) == ('2025-01-02', '2026-11-25')
    table = pd.read_csv(STATS/'metrics.csv').set_index('window')
    for name in ['full', '2025', '2026_YTD']:
        mask = np.ones(len(s), bool) if name == 'full' else s.trade_date.str.startswith(name[:4])
        ss, bb = s[mask], b[mask]
        a = ss.net_return.to_numpy()-bb.net_return.to_numpy()
        z = np.log1p(ss.net_return.to_numpy())-np.log1p(bb.net_return.to_numpy())
        m = table.loc[name]
        near(m.realized_annual_te, a.std(ddof=1)*np.sqrt(252))
        near(m.active_ir, a.mean()/a.std(ddof=1)*np.sqrt(252))
        near(m.geometric_net_active, np.expm1(z.mean()*252))
        near(m.cumulative_relative, np.expm1(z.sum()))
        stress = z.copy(); stress[np.argsort(-stress, kind='stable')[:5]] = 0
        near(m.top5_log_relative_neutralized_geometric_net_active, np.expm1(stress.mean()*252))
        assert int(m.days) == len(ss)
        for field, gross in [('absolute_max_drawdown', 1+ss.net_return.to_numpy()),
                             ('relative_max_drawdown', (1+ss.net_return.to_numpy())/(1+bb.net_return.to_numpy()))]:
            wealth = np.r_[1, np.cumprod(gross)]
            near(m[field], np.min(wealth/np.maximum.accumulate(wealth)-1))
    rolling = pd.read_csv(STATS/'realized_risk.csv')
    active = s.net_return-b.net_return
    for span in [20, 252]:
        near(rolling[f'realized_te_{span}'], active.rolling(span).std()*np.sqrt(252))
    summary = read(STATS/'summary.json')
    dec = pd.read_csv(STUDY/'decisions.csv')
    dec = dec[dec.strategy.eq('hgb_mean_fast20')]
    assert len(dec) == 98 and dec.trade_date.iat[0] == '2025-01-06'
    breaches = {c: int(dec[c].sum()) for c in summary['postfill_outer_breach_counts']}
    f = table.loc['full']
    gates = dict(full_geometric_net_active_positive=bool(f.geometric_net_active > 0),
        full_active_ir_at_least_2=bool(f.active_ir >= 2),
        full_realized_annual_te_at_most_0_8pct=bool(f.realized_annual_te <= .008),
        year2025_net_active_positive=bool(table.loc['2025'].geometric_net_active > 0),
        year2026_ytd_net_active_positive=bool(table.loc['2026_YTD'].geometric_net_active > 0),
        maximum_complete252_te_at_most_0_8pct=bool(rolling.realized_te_252.max() <= .008),
        no_new_postfill_existing_outer_breach=not any(breaches.values()))
    assert gates == summary['performance_gates'] and all(gates.values()) == summary['performance_gates_all_passed']
    assert breaches == summary['postfill_outer_breach_counts']
    stage = read(INDEX/'enhancement/config/final-evaluation-stage.json')
    assert stage['attempts_started'] == 1 and stage['registered_attempt_sha256'] == sha(FREEZE/'attempt-001.json')
    assert stage['formal_trading_admission'] is False and stage['pristine_independent_holdout_claim'] is False
    assert stage['test_based_model_selection_allowed'] is False
    if require_seal:
        seal = read(STATS/'seal.json')
        assert seal['research_conclusion_sealed'] is True and seal['accounting_and_input_audits_passed'] is True
        assert seal['performance_gates'] == gates and seal['strategy_target_validated'] == all(gates.values())
        assert seal['independent_audit_manifest_sha256'] == sha(AUDIT/'manifest.json')
        assert seal['statistics_manifest_sha256'] == sha(STATS/'manifest.json')
        assert seal['independent_statistics_receipt_sha256'] == sha(statistical_receipt)
        assert stage['research_conclusion_sealed'] and stage['outcomes_revealed']
        assert stage['strategy_target_validated'] == all(gates.values())
        assert stage['conclusion_seal_sha256'] == sha(STATS/'seal.json')
    print(json.dumps(dict(passed=True, public_days=918, private_audit_days=1836,
        private_audit_stock_rows=audit['stock_rows'], performance_gates=gates,
        strategy_target_validated=all(gates.values()), public_bound_code_and_inputs=public_bound_files, private_inputs_opened=0)))
    return gates


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--require-seal', action='store_true')
    check(p.parse_args().require_seal)
