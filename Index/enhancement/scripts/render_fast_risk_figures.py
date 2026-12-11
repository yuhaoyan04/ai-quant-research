"""Render the frozen fast-risk paths with one date label per calendar year."""
import argparse
import hashlib
import json
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / 'analysis'
STUDY = 'csi1000-fast-risk-portfolios-20261211-v1'
COMPARISON = 'csi1000-fast-risk-comparisons-20261211-v1'
PINS = {
    STUDY: '56bf53419fa0a191b19e21607296e8ff59b7ed1b4a9daa84fdf801c6fad6a98d',
    COMPARISON: 'e7a8e0c0a2673b5637bf42b56e089053f7d5b70967a379942fc40a594251f8fe',
}
OUTPUT = ANALYSIS / 'csi1000-fast-risk-figures-20261211-v2'
IMAGES = ['fast_risk_wealth.png', 'fast_risk_paths.png']


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def render(daily_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    daily = pd.read_csv(daily_path, usecols=['trade_date', 'strategy', 'net_return'])
    wide = daily.pivot(index='trade_date', columns='strategy', values='net_return')
    assert len(wide) == 1212 and (wide.index[0], wide.index[-1]) == ('2020-01-02', '2024-12-31')
    wealth = (1 + wide).cumprod()
    active = wide.subtract(wide.passive_weekly, axis=0)
    dates = pd.to_datetime(wide.index)
    # First exchange session in each year keeps the initial 2020 label inside the original x-limits.
    ticks = dates[~dates.year.duplicated()]
    signals = [('hgb_cardinal', 'Boosting magnitude'), ('hgb_blend_cubic', 'Boosting blend cubic')]
    methods = [('_risk_scaled', '#68717c', 'Slow parent'), ('_fast20', '#146d84', 'Fast half-life 20'),
               ('_fast60', '#a36720', 'Fast half-life 60')]
    for name in IMAGES:
        is_wealth = name == 'fast_risk_wealth.png'
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, constrained_layout=True)
        for ax, (signal, title) in zip(axes, signals):
            for suffix, color, legend in methods:
                account = signal + suffix
                values = (100 * (wealth[account] / wealth.passive_weekly - 1) if is_wealth else
                          100 * active[account].rolling(252).std(ddof=1) * np.sqrt(252))
                ax.plot(dates, values, color=color, lw=1.3, label=legend)
            if not is_wealth:
                ax.axhline(.8, color='#b23b3b', ls='--', lw=1, label='0.8% reference')
            ax.set_xticks(ticks, ticks.strftime('%Y'), fontsize=9)
            ax.set(title=title, xlim=(dates[0], dates[-1]), ylabel='Net wealth relative to passive (%)'
                   if is_wealth else 'Trailing 252-session net active TE (%)')
            ax.grid(axis='y', alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle('Fixed alpha / fast risk feedback / 2020-2024 development / CNY 1bn')
        fig.savefig(OUTPUT / name, dpi=160)
        plt.close(fig)


def run(check):
    for package, pin in PINS.items():
        assert digest(ANALYSIS / package / 'manifest.json') == pin
    daily = ANALYSIS / STUDY / 'daily.csv'
    daily_hash = digest(daily)
    assert daily_hash == json.loads((daily.parent / 'manifest.json').read_text())['files_sha256']['daily.csv']
    if not check:
        OUTPUT.mkdir(exist_ok=False)
        render(daily)
    evidence = dict(source_manifests_sha256=PINS, renderer_sha256=digest(Path(__file__)), daily_sha256=daily_hash,
                    files_sha256={name: digest(OUTPUT / name) for name in IMAGES},
                    period=['2020-01-02', '2024-12-31'], ticks='first exchange session per calendar year')
    manifest = OUTPUT / 'manifest.json'
    if check:
        assert json.loads(manifest.read_text()) == evidence
    else:
        manifest.write_text(json.dumps(evidence, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify source and figure hashes without rendering')
    run(parser.parse_args().check)
