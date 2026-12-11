"""Independent read-only verification of the two public final accounts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / 'analysis'
RUN = BASE / 'csi1000-final-reserved-20261211-v1'
EVAL = BASE / 'csi1000-final-evaluation-20261211-v1'
OUT = BASE / 'csi1000-final-statistics-independent-audit-20261211-v1'
PINS = ['383b4cf79ea9cff1b655a5197b1df6e6b8b0ef71f08ac6feca91bbd97485e6bf',
        '55982047dec3b4f25a76d59c2a9ce77bb89d88563b8db26c797b9bca529c6d8c']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    for path, pin in zip([RUN, EVAL], PINS):
        assert sha(path / 'manifest.json') == pin
        for file, expected in json.loads((path / 'manifest.json').read_text())['files_sha256'].items():
            assert sha(path / file) == expected
    frozen = json.loads((EVAL / 'summary.json').read_text())
    read = lambda name: pd.read_csv(RUN / name, float_precision='round_trip').set_index(['trade_date', 'strategy']).sort_index()
    daily, quality = read('daily.csv'), read('quality.csv')
    assert quality.index.equals(daily.index) and quality.index.is_unique and len(quality) == 918
    assert np.array_equal(quality[['outside_weight','missing_held_return_weight']], daily[['outside_weight','missing_held_return_weight']])
    exposure = []
    for arm, g in quality.groupby(level='strategy'):
        for field, col in g.droplevel('strategy').items():
            assert col.notna().all() and col.between(0,1).all()
            exposure.append(dict(strategy=arm, measure=field, positive_days=int((col>0).sum()),
                                 maximum=float(col.max()), maximum_dates=col.index[col.eq(col.max())].tolist()))
    returns = daily.net_return.unstack()
    results, inference = [], []
    eq = lambda a,b: np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-13)
    for expected in frozen['metrics']:
        win = expected['window']
        g = returns if win=='full' else returns[returns.index.str.startswith(win[:4])]
        x,y = g.hgb_mean_fast20.to_numpy(),g.passive_weekly.to_numpy()
        active = x-y
        logs = np.log1p(x)-np.log1p(y)
        n = len(g)
        top = sorted(range(n),key=lambda i:-logs[i])[:5]
        relative = (np.prod((1+x)/(1+y)))**(252/n)-1
        te = np.sqrt(252)*np.std(active,ddof=1)
        checks = dict(active_ir=np.mean(active)*252/te,realized_annual_te=te,
                      annual_arithmetic_active=252*np.mean(active),geometric_net_active=relative,
                      cumulative_relative=np.prod((1+x)/(1+y))-1,
                      top5_log_relative_neutralized_geometric_net_active=np.expm1(252*(logs.sum()-logs[top].sum())/n),
                      top5_log_relative_contribution=logs[top].sum())
        for key,val in checks.items():
            eq(expected[key],val)
        assert expected['top5_days']==g.index[top].tolist() and expected['days']==n
        results.append(dict(window=win,days=n,**checks))
        for length in [20,60]:
            rng = np.random.default_rng(852)
            distribution = []
            exceed = 0
            for _ in range(2000):
                start = rng.integers(n,size=(n+length-1)//length)
                idx = np.concatenate([np.arange(t,t+length)%n for t in start])[:n]
                z, a = logs[idx], active[idx]
                distribution.append([np.expm1(z.mean()*252),a.mean()/a.std(ddof=1)*np.sqrt(252)])
                exceed += int(z.mean()-logs.mean() >= logs.mean())
            cis = np.percentile(distribution,[2.5,97.5],axis=0)
            row = dict(window=win,block=length,p=(1+exceed)/2001,
                       geometric_net_active_ci95=cis[:,0].tolist(), active_ir_ci95=cis[:,1].tolist())
            inf = next(v for v in frozen['inference'] if v['window']==win and v['block']==length)
            assert inf['draws']==2000 and inf['seed']==852 and row['p']==inf['net_positive_centered_one_sided_p']
            for key in ['geometric_net_active_ci95','active_ir_ci95']:
                eq(inf[key],row[key])
            inference.append(row)
    for length in [20,60]:
        prev = 0.
        for i,row in enumerate(sorted((r for r in inference if r['block']==length),key=lambda r:r['p'])):
            prev = min(1.,max(prev,(3-i)*row['p']))
            inf = next(v for v in frozen['inference'] if v['window']==row['window'] and v['block']==length)
            assert prev == inf['holm3_net_positive_p']
            row['holm3']=prev
    a=(returns.hgb_mean_fast20-returns.passive_weekly).to_numpy()
    rolling = pd.read_csv(EVAL/'realized_risk.csv',float_precision='round_trip')
    assert rolling.trade_date.tolist()==returns.index.tolist()
    for span in [20,252]:
        direct = np.std(np.lib.stride_tricks.sliding_window_view(a,span),axis=1,ddof=1)*np.sqrt(252)
        assert rolling[f'realized_te_{span}'].iloc[:span-1].isna().all()
        eq(rolling[f'realized_te_{span}'].iloc[span-1:],direct)
    eq(direct.max(),frozen['max_complete252_te'])
    flags=read('decisions.csv').xs('hgb_mean_fast20',level='strategy')
    assert len(flags)==98
    counts={k:int(flags[k].sum()) for k in frozen['postfill_outer_breach_counts']}
    assert counts==frozen['postfill_outer_breach_counts']
    gates=[relative_row['geometric_net_active']>0 for relative_row in results]
    assert all(gates) and results[0]['active_ir']<2 and results[0]['realized_annual_te']<=.008 and direct.max()<=.008 and not any(counts.values())
    assert [k for k,v in frozen['performance_gates'].items() if not v]==['full_active_ir_at_least_2']
    return dict(passed=True,source_manifests=PINS,checker_sha256=sha(Path(__file__)),statistics=results,inference=inference,
                max_complete252_te=direct.max(),breach_counts=counts,quality=exposure,
                scope='Public selected and passive accounts only. Missing-return marks carry prior valuation; exit proceeds are unknown.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=verify()
    path=OUT/'receipt.json'
    if args.check:
        assert result==json.loads(path.read_text())
    else:
        OUT.mkdir(exist_ok=True)
        with path.open('x') as handle:
            json.dump(result,handle,indent=2,allow_nan=False)
            handle.write('\n')
    print(sha(path))
