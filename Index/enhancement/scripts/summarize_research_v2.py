"""Fixed full-period development comparisons, all20 registered contrasts retained."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_final_reserved import metrics, holm
from index_paths import ENHANCEMENT as ROOT

STUDY = ROOT/'analysis/csi1000-research-v2-portfolios-20261211-v1'
OUT = ROOT/'analysis/csi1000-research-v2-evaluation-20261211-v1'
PASSIVE, OLD = 'passive_weekly', 'hgb_mean_fast20'
NEW = ['old_mean_horizon5', *[f'N{i}' for i in range(9)]]
FIRST_EIGHT = ['old_mean_horizon5', *[f'N{i}' for i in range(7)]]


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def put(p, v):
    with p.open('x') as f: json.dump(v, f, indent=2, allow_nan=False); f.write('\n')


def ir(x, axis=None):
    a = np.asarray(x, float)
    mean, sd = a.mean(axis=axis), a.std(axis=axis, ddof=1)
    # A deterministic zero active return has no active risk and is assigned0,
    # rather than treated as an infinite Sharpe candidate.
    return np.divide(np.sqrt(252)*mean, sd, out=np.zeros_like(mean), where=sd > 1e-15)


def compare_all(returns, block, draws=2000, seed=852):
    """Paired block sample of ALL accounts, preserving cross-account dependence."""
    n = len(returns); rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, (n+block-1)//block))
    ix = ((starts[..., None]+np.arange(block)) % n).reshape(draws, -1)[:, :n]
    passive = returns[PASSIVE].to_numpy()
    actual_ir, sample_ir, actual_log, sample_log = {}, {}, {}, {}
    for name in returns:
        r = returns[name].to_numpy()
        a = r-passive; z = np.log1p(r)-np.log1p(passive)
        actual_ir[name], sample_ir[name] = float(ir(a)), ir(a[ix], axis=1)
        actual_log[name], sample_log[name] = float(z.mean()), z[ix].mean(axis=1)
    rows = []
    for arm in NEW:
        for reference in [OLD, PASSIVE]:
            observed_ir = actual_ir[arm]-actual_ir[reference]
            boot_ir = sample_ir[arm]-sample_ir[reference]
            observed_log = actual_log[arm]-actual_log[reference]
            boot_log = sample_log[arm]-sample_log[reference]
            rows.append(dict(candidate=arm, reference=reference, block_sessions=block, draws=draws, seed=seed,
                delta_active_ir=observed_ir,
                delta_ir_ci_low=float(np.quantile(boot_ir,.025)), delta_ir_ci_high=float(np.quantile(boot_ir,.975)),
                delta_ir_centered_one_sided_p=float((1+np.count_nonzero(boot_ir-observed_ir >= observed_ir))/(draws+1)),
                geometric_net_increment=float(np.expm1(252*observed_log)),
                net_increment_ci_low=float(np.expm1(252*np.quantile(boot_log,.025))),
                net_increment_ci_high=float(np.expm1(252*np.quantile(boot_log,.975))),
                net_centered_one_sided_p=float((1+np.count_nonzero(boot_log-observed_log >= observed_log))/(draws+1))))
    for name in ['delta_ir', 'net']:
        pcol = name+'_centered_one_sided_p'
        for row, p in zip(rows, holm([r[pcol] for r in rows])): row['holm20_'+name] = p
        original = [r for r in rows if r['candidate'] in FIRST_EIGHT]
        for row, p in zip(original, holm([r[pcol] for r in original])): row['original_holm16_'+name] = p
    return rows


def summarize():
    mf = json.loads((STUDY/'manifest.json').read_text())
    for name, h in mf['files_sha256'].items(): assert sha(STUDY/name) == h, name
    d = pd.read_csv(STUDY/'daily.csv', float_precision='round_trip')
    returns = d.pivot(index='trade_date', columns='strategy', values='net_return').sort_index()
    assert len(returns) == 1212 and not returns.isna().any(axis=None)
    assert set(returns) == set([PASSIVE, OLD, *NEW])
    assert (returns.index[0],returns.index[-1]) == ('2020-01-02','2024-12-31')
    by = {name:g.sort_values('trade_date').reset_index(drop=True) for name,g in d.groupby('strategy')}
    passive = by[PASSIVE]; rows = []; risks = []
    for arm in [OLD, *NEW]:
        s = by[arm]; assert s.trade_date.equals(passive.trade_date)
        for window in ['full', '2020','2021','2022','2023','2024']:
            mask = np.ones(len(s), bool) if window == 'full' else s.trade_date.str.startswith(window)
            ss, pp = s.loc[mask].reset_index(drop=True), passive.loc[mask].reset_index(drop=True)
            with np.errstate(divide='ignore', invalid='ignore'):
                measured = metrics(ss, pp)
            measured['active_ir'] = float(ir(ss.net_return.to_numpy()-pp.net_return.to_numpy()))
            rows.append(dict(candidate=arm, window=window, **measured))
        active = s.net_return-passive.net_return
        for span in [20,252]:
            path = active.rolling(span, min_periods=span).std()*np.sqrt(252)
            risks.append(pd.DataFrame(dict(trade_date=s.trade_date, candidate=arm, window=span, realized_te=path)))
    paired = []
    for block in [20,60]: paired.extend(compare_all(returns, block))
    dec = pd.read_csv(STUDY/'decisions.csv')
    flags = ['used_risk_breach','base_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']
    full = pd.DataFrame(rows).query('window=="full"').set_index('candidate')
    risk = pd.concat(risks, ignore_index=True)
    gates = []
    for arm in NEW:
        f = full.loc[arm]; decisions = dec.loc[dec.strategy.eq(arm)]
        assert len(decisions) == 257
        rolling = risk.loc[risk.candidate.eq(arm)&risk.window.eq(252),'realized_te']
        flag_counts = {c:int(decisions[c].sum()) for c in flags}
        numeric = dict(ir_at_least2=bool(f.active_ir >= 2), net_active_positive=bool(f.geometric_net_active > 0),
            actual_te_at_most008=bool(f.realized_annual_te <= .008), max252_te_at_most008=bool(rolling.max() <= .008),
            no_postfill_outer_flags=not any(flag_counts.values()))
        contrasts = [r for r in paired if r['candidate']==arm and r['reference']==OLD]
        robust = all(r['geometric_net_increment']>0 and r['net_increment_ci_low']>0 and r['holm20_net']<.05 for r in contrasts)
        gates.append(dict(candidate=arm, numeric_target_met=all(numeric.values()), **numeric,
            max252_te=float(rolling.max()), postfill_flag_counts=flag_counts,
            robust_net_increment_to_old_mean=robust, independent_holdout_validated=False))
    if OUT.exists(): raise FileExistsError('New evaluation destination required')
    OUT.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired.csv', index=False)
    risk.to_csv(OUT/'realized_risk.csv', index=False)
    pd.DataFrame(gates).to_csv(OUT/'gates.csv', index=False)
    put(OUT/'summary.json', dict(development_only=True, pristine_sample_claim=False, formal_trading_admission=False,
        first=returns.index[0], last=returns.index[-1], days=len(returns), new_accounts=NEW,
        reported_contrasts_per_block=20, original_contrasts_preserved=16,
        annual_metrics_descriptive_only=True, source_manifest_sha256=sha(STUDY/'manifest.json'),
        gates=gates, independent_new_holdout_available=False,
        conclusion='Development comparisons only. Old2025–2026 results remain exposed and archived; no strategy is promoted as independently validated from this study.'))
    put(OUT/'manifest.json', dict(source_manifest_sha256=sha(STUDY/'manifest.json'), producer_sha256=sha(Path(__file__)),
        files_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}))
    print(pd.DataFrame(rows).query('window=="full"')[['candidate','active_ir','geometric_net_active','realized_annual_te']].to_string(index=False))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args(); summarize()
