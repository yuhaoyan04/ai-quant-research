"""Precommitted statistics for one frozen historical reserved-period evaluation.

Only the registered selected and same-execution passive accounts are compared.
No candidate selection, tuning, retraining or alternative execution is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'enhancement/analysis/csi1000-final-reserved-20261211-v1'
OUT = ROOT / 'enhancement/analysis/csi1000-final-evaluation-20261211-v1'
MEAN, PASSIVE = 'hgb_mean_fast20', 'passive_weekly'
BLOCKS, DRAWS, SEED = (20, 60), 2000, 852


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def drawdown(gross):
    nav = np.r_[1., np.cumprod(gross)]
    return float(np.min(nav / np.maximum.accumulate(nav) - 1))


def metrics(s, b):
    a = s.net_return.to_numpy() - b.net_return.to_numpy()
    gs, gb = 1+s.net_return.to_numpy(), 1+b.net_return.to_numpy()
    logrel = np.log(gs)-np.log(gb)
    te = np.std(a, ddof=1)*np.sqrt(252)
    sd = s.net_return.std(ddof=1)*np.sqrt(252)
    top = np.argsort(-logrel, kind='stable')[:min(5, len(a))]
    stress = logrel.copy()
    stress[top] = 0
    total_annual = float(np.expm1(252*np.mean(np.log(gs))))
    relative_annual = float(np.expm1(252*np.mean(logrel)))
    total_dd, relative_dd = drawdown(gs), drawdown(gs/gb)
    return dict(days=len(a), first=str(s.trade_date.iat[0]), last=str(s.trade_date.iat[-1]),
        active_ir=float(252*np.mean(a)/te), realized_annual_te=float(te),
        annual_arithmetic_active=float(252*np.mean(a)),
        geometric_net_active=relative_annual,
        cumulative_relative=float(np.expm1(np.sum(logrel))),
        annual_total_return=total_annual,
        annual_passive_return=float(np.expm1(252*np.mean(np.log(gb)))),
        total_sharpe_zero_rf=float(252*s.net_return.mean()/sd), annual_total_vol=float(sd),
        absolute_max_drawdown=total_dd, passive_max_drawdown=drawdown(gb),
        relative_max_drawdown=relative_dd,
        total_calmar=total_annual/abs(total_dd) if total_dd < 0 else None,
        relative_calmar=relative_annual/abs(relative_dd) if relative_dd < 0 else None,
        strategy_fees_cny=float(s.fees_cny.sum()), passive_fees_cny=float(b.fees_cny.sum()),
        annual_strategy_cost_fraction=float(252*s.cost_fraction.mean()),
        annual_passive_cost_fraction=float(252*b.cost_fraction.mean()),
        annual_oneway_turnover=float(252*s.turnover_one_way.mean()),
        passive_annual_oneway_turnover=float(252*b.turnover_one_way.mean()),
        top5_log_relative_neutralized_geometric_net_active=float(np.expm1(252*np.mean(stress))),
        top5_log_relative_contribution=float(logrel[top].sum()),
        top5_days=[str(s.trade_date.iat[i]) for i in top],
        start_nav_cny=float(s.nav.iat[0]/gs[0]), end_nav_cny=float(s.nav.iat[-1]),
        passive_start_nav_cny=float(b.nav.iat[0]/gb[0]), passive_end_nav_cny=float(b.nav.iat[-1]))


def bootstrap(s, b, block, draws=DRAWS, seed=SEED):
    """Paired circular blocks; centered log-relative null, descriptive percentile CIs."""
    rng = np.random.default_rng(seed)
    x, y = s.net_return.to_numpy(), b.net_return.to_numpy()
    n = len(x)
    starts = rng.integers(0, n, size=(draws, (n+block-1)//block))
    ix = ((starts[..., None]+np.arange(block)) % n).reshape(draws, -1)[:, :n]
    a = (x-y)[ix]
    z = np.log1p(x)-np.log1p(y)
    zb = z[ix]
    geom = np.expm1(252*zb.mean(axis=1))
    ir = np.sqrt(252)*a.mean(axis=1)/a.std(axis=1, ddof=1)
    # Center BEFORE block sampling, retaining serial structure and pairing.
    null = (z-z.mean())[ix].mean(axis=1)
    p = (1+np.count_nonzero(null >= z.mean()))/(draws+1)
    return dict(block=block, draws=draws, seed=seed,
        geometric_net_active_ci95=[float(v) for v in np.quantile(geom, [.025, .975])],
        active_ir_ci95=[float(v) for v in np.quantile(ir, [.025, .975])],
        net_positive_centered_one_sided_p=float(p),
        interpretation='Descriptive circular-block inference after development selection and known legacy test exposure; not pristine holdout significance')


def holm(values):
    p = np.asarray(values, float)
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum(1, np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    out = np.empty(len(p)); out[order] = adjusted
    return out.tolist()


def summarize():
    if (SOURCE/'failure.log').exists():
        raise ValueError('Preserve and resolve economic failure before summarizing')
    manifest = json.loads((SOURCE/'manifest.json').read_text())
    for name, h in manifest['files_sha256'].items():
        assert sha(SOURCE/name) == h, name
    d = pd.read_csv(SOURCE/'daily.csv', float_precision='round_trip')
    s = d[d.strategy.eq(MEAN)].sort_values('trade_date').reset_index(drop=True)
    b = d[d.strategy.eq(PASSIVE)].sort_values('trade_date').reset_index(drop=True)
    assert s.trade_date.equals(b.trade_date) and len(s) == 459
    assert s.trade_date.iat[0] == '2025-01-02' and s.trade_date.iat[-1] == '2026-11-25'
    assert not d.duplicated(['strategy', 'trade_date']).any()
    windows = {'full': np.ones(len(s), bool), '2025': s.trade_date.str.startswith('2025'),
               '2026_YTD': s.trade_date.str.startswith('2026')}
    rows, inf = [], []
    for name, mask in windows.items():
        ss, bb = s.loc[mask].reset_index(drop=True), b.loc[mask].reset_index(drop=True)
        rows.append(dict(window=name, **metrics(ss, bb)))
        inf.extend(dict(window=name, **bootstrap(ss, bb, block)) for block in BLOCKS)
    for block in BLOCKS:
        group = [r for r in inf if r['block'] == block]
        for r, p in zip(group, holm([r['net_positive_centered_one_sided_p'] for r in group])):
            r['holm3_net_positive_p'] = p
    risk = pd.DataFrame(dict(trade_date=s.trade_date, active_return=s.net_return-b.net_return))
    for span in (20, 252):
        risk[f'realized_te_{span}'] = risk.active_return.rolling(span, min_periods=span).std()*np.sqrt(252)
    decisions = pd.read_csv(SOURCE/'decisions.csv')
    mean_dec = decisions[decisions.strategy.eq(MEAN)]
    assert len(mean_dec) == 98
    breach_cols = ['used_risk_breach', 'base_risk_breach', 'whole_share_breach', 'whole_name_breach',
                   'whole_industry_breach', 'whole_beta_breach']
    breaches = {c: int(mean_dec[c].sum()) for c in breach_cols}
    full, y25, y26 = rows
    gates = dict(full_geometric_net_active_positive=full['geometric_net_active'] > 0,
        full_active_ir_at_least_2=full['active_ir'] >= 2.,
        full_realized_annual_te_at_most_0_8pct=full['realized_annual_te'] <= .008,
        year2025_net_active_positive=y25['geometric_net_active'] > 0,
        year2026_ytd_net_active_positive=y26['geometric_net_active'] > 0,
        maximum_complete252_te_at_most_0_8pct=bool(risk.realized_te_252.max() <= .008),
        no_new_postfill_existing_outer_breach=not any(breaches.values()))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv', index=False, mode='x')
    pd.DataFrame(inf).to_csv(OUT/'inference.csv', index=False, mode='x')
    risk.to_csv(OUT/'realized_risk.csv', index=False, mode='x')
    quality = pd.read_csv(SOURCE/'quality.csv')
    qa = {c: float(quality[c].max()) for c in ['st_held_weight', 'unknown_st_held_weight',
                                              'missing_held_return_weight', 'outside_weight']}
    put(OUT/'summary.json', dict(candidate=MEAN, comparison=PASSIVE, metrics=rows, inference=inf,
        performance_gates=gates, performance_gates_all_passed=all(gates.values()),
        accounting_and_input_audits='Pending independent audit; statistical gates alone cannot seal validation',
        postfill_outer_breach_counts=breaches, max_complete252_te=float(risk.realized_te_252.max()),
        quality_maxima=qa, economic_attempts=1, test_based_selection=False,
        formal_trading_admission=False, pristine_holdout=False,
        source_manifest_sha256=sha(SOURCE/'manifest.json'), source_inputs_sha256=sha(SOURCE/'inputs-v2.json')))
    put(OUT/'manifest.json', dict(source_manifest_sha256=sha(SOURCE/'manifest.json'),
        producer_sha256=sha(Path(__file__)), files_sha256={p.name: sha(p) for p in OUT.iterdir() if p.is_file()}))
    print(json.dumps(dict(performance_gates=gates, metrics=rows), ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    summarize()
