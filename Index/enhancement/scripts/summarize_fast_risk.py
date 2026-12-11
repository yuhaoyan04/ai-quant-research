"""Prespecified fast-risk contrasts, with both windows in each multiplicity family."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.retrospective import paired_metrics
from index_build.sources import digest
from index_paths import ENHANCEMENT
from summarize_shape_risk import inputs as previous_inputs, SOURCE_NAMES as PRIOR_SOURCES
from summarize_oldsignal_refinement import holm, WINDOWS

STUDY = 'csi1000-fast-risk-portfolios-20261211-v1'
NAME = 'csi1000-fast-risk-comparisons-20261211-v1'
CONTROL = 'raw_old_guarded'
PARENTS = dict(hgb_cardinal_fast20='hgb_cardinal_risk_scaled',
               hgb_cardinal_fast60='hgb_cardinal_risk_scaled',
               hgb_blend_cubic_fast20='hgb_blend_cubic_risk_scaled',
               hgb_blend_cubic_fast60='hgb_blend_cubic_risk_scaled')
SOURCE_NAMES = [STUDY, *PRIOR_SOURCES]


def inputs(analysis):
    previous, family = previous_inputs(analysis)
    study = pd.read_csv(analysis / STUDY / 'daily.csv')
    controls = {CONTROL, 'passive_weekly', *PARENTS.values()}
    assert set(study.strategy) == controls | set(PARENTS)
    for name in controls:
        a = study.loc[study.strategy.eq(name)].sort_values('trade_date').reset_index(drop=True)
        b = previous.loc[previous.strategy.eq(name)].sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    all_rows = pd.concat([family, study.loc[study.strategy.isin(PARENTS)]], ignore_index=True)
    assert all_rows.strategy.nunique() == 32
    assert not all_rows.duplicated(['trade_date', 'strategy']).any()
    assert study.trade_date.max() <= '2024-12-31'
    return study, all_rows


def generate(analysis):
    study, all_rows = inputs(analysis)
    contrasts, families = [], []
    for window, start, end in WINDOWS:
        g = study.loc[study.trade_date.between(start, end)]
        wide = g.pivot(index='trade_date', columns='strategy', values='net_return')
        fees = g.pivot(index='trade_date', columns='strategy', values='cost_fraction')
        n = len(wide)
        starts = np.random.default_rng(852).integers(n, size=(2000, (n + 19) // 20))
        draw = (starts[:, :, None] + np.arange(20)).reshape(2000, -1)[:, :n] % n
        active = wide.subtract(wide.passive_weekly, axis=0)
        observed_ir = np.sqrt(252) * active.mean() / active.std(ddof=1)
        bootstrap = {}
        for name in set(PARENTS) | set(PARENTS.values()) | {CONTROL}:
            e = active[name].to_numpy()[draw]
            bootstrap[name] = np.sqrt(252) * e.mean(axis=1) / e.std(axis=1, ddof=1)
        # Four parent effects plus four additional old-baseline contrasts.
        for candidate, parent in PARENTS.items():
            for reference in dict.fromkeys([parent, CONTROL]):
                row = paired_metrics(study.loc[study.strategy.isin([candidate, reference])],
                                     reference, start=start, end=end, label=window)
                row = row.loc[row.strategy.eq(candidate)].drop(columns='holm_p_within_this_experiment').copy()
                difference = observed_ir[candidate] - observed_ir[reference]
                boot = bootstrap[candidate] - bootstrap[reference]
                lo, hi = np.quantile(boot, [.025, .975])
                row['is_parent_contrast'] = reference == parent
                row['is_old_baseline_contrast'] = reference == CONTROL
                row['active_ir_difference'] = difference
                row['active_ir_difference_ci_low'] = lo
                row['active_ir_difference_ci_high'] = hi
                row['ir_difference_centered_bootstrap_p'] = (1 + (np.abs(boot - difference) >= abs(difference)).sum()) / 2001
                fee = 252 * (fees[candidate] - fees[reference]).mean()
                net = 252 * (wide[candidate] - wide[reference]).mean()
                row['annual_arithmetic_net_increment'] = net
                row['annual_fee_increment'] = fee
                row['annual_observed_gross_increment'] = net + fee
                contrasts.append(row)
        family = paired_metrics(all_rows, 'passive_weekly', start=start, end=end, label=window)
        families.append(family.rename(columns={'holm_p_within_this_experiment': 'holm_p_31_within_window'}))
    contrasts = pd.concat(contrasts, ignore_index=True)
    assert len(contrasts) == 16 and not contrasts.duplicated(['window', 'strategy', 'reference']).any()
    contrasts['holm_p_16_ir_contrasts'] = holm(contrasts.ir_difference_centered_bootstrap_p)
    contrasts['holm_p_16_net_contrasts'] = holm(contrasts.p_two_sided)
    family = pd.concat(families, ignore_index=True)
    active = family.strategy.ne('passive_weekly')
    assert active.sum() == 62
    family['holm_p_62_active_windows'] = np.nan
    family.loc[active, 'holm_p_62_active_windows'] = holm(family.loc[active, 'p_two_sided'])
    return contrasts, family


def source_pins(analysis):
    return {name: digest(analysis / name / 'manifest.json') for name in SOURCE_NAMES}


def render(analysis, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    daily, _ = inputs(analysis)
    wide = daily.pivot(index='trade_date', columns='strategy', values='net_return')
    wealth = (1 + wide).cumprod()
    active = wide.subtract(wide.passive_weekly, axis=0)
    dates = pd.to_datetime(wealth.index)
    sources = [('hgb_cardinal', 'Boosting magnitude'), ('hgb_blend_cubic', 'Boosting blend cubic')]
    choices = [('_risk_scaled', '#68717c', 'Slow parent'), ('_fast20', '#146d84', 'Fast half-life 20'), ('_fast60', '#a36720', 'Fast half-life 60')]
    for kind in ['wealth', 'risk']:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, constrained_layout=True)
        for ax, (source, label) in zip(axes, sources):
            for suffix, color, legend in choices:
                name = source + suffix
                values = 100*(wealth[name]/wealth.passive_weekly-1) if kind == 'wealth' else 100*active[name].rolling(252).std(ddof=1)*np.sqrt(252)
                ax.plot(dates, values, color=color, lw=1.3, label=legend)
            if kind == 'risk':ax.axhline(.8, color='#b23b3b', ls='--', lw=1, label='0.8% reference')
            ax.set(title=label, xlim=(dates[0], dates[-1]), ylabel='Net wealth relative to passive (%)' if kind == 'wealth' else 'Trailing 252-session net active TE (%)')
            ax.grid(axis='y', alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle('Fixed alpha / fast risk feedback / 2020-2024 development / CNY 1bn')
        fig.savefig(output / ('fast_risk_wealth.png' if kind == 'wealth' else 'fast_risk_paths.png'), dpi=160)
        plt.close(fig)


def run(output, check=False):
    analysis = output.parent
    sources = {name: digest(Path(__file__).with_name(name)) for name in
               ['summarize_fast_risk.py', 'summarize_shape_risk.py', 'summarize_alpha_shapes.py', 'summarize_supervised_enhancement.py', 'summarize_oldsignal_refinement.py']}
    if check:
        m = json.loads((output / 'manifest.json').read_text())
        assert m['source_pins'] == source_pins(analysis) and m['source_code_sha256'] == sources
        for n, h in m['files_sha256'].items():
            assert digest(output / n) == h, n
    elif output.exists():
        raise FileExistsError('Use a fresh immutable destination')
    contrasts, family = generate(analysis)
    for n, f in [('paired_contrasts.csv', contrasts), ('combined_holm31_metrics.csv', family)]:
        if check:
            pd.testing.assert_frame_equal(pd.read_csv(output / n), f, check_dtype=False, atol=1e-12, rtol=1e-10)
        else:
            output.mkdir(parents=True, exist_ok=True)
            f.to_csv(output / n, index=False)
    if not check:
        render(analysis, output)
        (output / 'manifest.json').write_text(json.dumps(dict(
            scope='Prespecified fast risk-envelope comparisons; conditional development only',
            candidates=list(PARENTS), parents=PARENTS, holdout_accessed=False, strategy_promoted=False,
            source_pins=source_pins(analysis), source_code_sha256=sources,
            bootstrap=dict(block_sessions=20, draws=2000, seed=852,
                           inference='Paired circular-block percentile intervals and centered bootstrap diagnostic p; not exact finite-sample inference'),
            multiplicity='Four parent effects + four old-baseline effects: eight comparisons times two windows, Holm16 for IR and separate Holm16 for net. Cumulative 31 active times two windows Holm62, plus within-window Holm31 for comparison. Earlier research selection is not erased.',
            gross_attribution='Observed-path arithmetic net P&L plus fees, not a frictionless counterfactual',
            files_sha256={p.name: digest(p) for p in output.iterdir() if p.is_file()}), indent=2) + '\n')
    print('Four fast-risk effects, eight contrasts across two windows, and 31 active candidates verified')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ENHANCEMENT / 'analysis' / NAME)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    run(args.output, args.check)
