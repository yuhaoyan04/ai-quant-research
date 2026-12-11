"""Prespecified common-risk attribution and whole-head coherent uncertainty ablation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.retrospective import paired_metrics
from index_build.sources import digest
from index_paths import ENHANCEMENT
from summarize_consensus import inputs as previous_inputs, SOURCE_NAMES as PRIOR_SOURCES
from summarize_oldsignal_refinement import holm, WINDOWS

STUDY = 'csi1000-coherent-portfolios-20261211-v1'
NAME = 'csi1000-coherent-comparisons-20261211-v1'
NEW = ('hgb_cardinal_common20', 'hgb_cardinal_common60', 'hgb_blend_common20', 'hgb_blend_common60', 'hgb_coherent_fast20', 'hgb_coherent_fast60')
SOURCE_NAMES = [STUDY, *PRIOR_SOURCES]
PLAN = ENHANCEMENT / 'config/coherent-statistics-20261211-v1.json'


def effects():
    pairs = []
    for hl in ['20', '60']:
        cardinal = 'hgb_cardinal_common' + hl
        blend = 'hgb_blend_common' + hl
        mean, box, coherent = ('hgb_' + kind + '_fast' + hl for kind in ['mean', 'box', 'coherent'])
        pairs += [(cardinal, 'hgb_cardinal_fast' + hl, 'risk_only'),
                  (blend, 'hgb_blend_cubic_fast' + hl, 'risk_only'),
                  (mean, cardinal, 'mean_alpha'), (mean, blend, 'mean_alpha'),
                  (coherent, mean, 'coherent_penalty'), (coherent, box, 'uncertainty_set'),
                  (coherent, cardinal, 'coherent_source'), (coherent, blend, 'coherent_source'),
                  (coherent, 'raw_old_guarded', 'old_baseline')]
    assert len(pairs) == len(set(pairs)) == 18
    return pairs


def inputs(analysis):
    previous, family = previous_inputs(analysis)
    study = pd.read_csv(analysis / STUDY / 'daily.csv')
    controls = {'hgb_mean_fast20', 'hgb_mean_fast60', 'hgb_box_fast20', 'hgb_box_fast60', 'raw_old_guarded', 'passive_weekly'}
    assert set(study.strategy) == controls | set(NEW)
    for name in controls:
        a = study.loc[study.strategy.eq(name)].sort_values('trade_date').reset_index(drop=True)
        b = previous.loc[previous.strategy.eq(name)].sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(a[b.columns], b, check_exact=True)
    all_rows = pd.concat([family, study.loc[study.strategy.isin(NEW)]], ignore_index=True)
    assert all_rows.strategy.nunique() == 42
    assert not all_rows.duplicated(['trade_date', 'strategy']).any()
    original_sources = previous.loc[~previous.strategy.isin(controls)]
    assert set(original_sources.strategy) == {'hgb_cardinal_fast20', 'hgb_cardinal_fast60', 'hgb_blend_cubic_fast20', 'hgb_blend_cubic_fast60'}
    evaluation = pd.concat([study, original_sources], ignore_index=True)
    assert evaluation.strategy.nunique() == 16 and not evaluation.duplicated(['trade_date', 'strategy']).any()
    assert evaluation.trade_date.max() <= '2024-12-31'
    return evaluation, all_rows


def generate(analysis):
    study, family = inputs(analysis)
    rows, families = [], []
    for window, start, end in WINDOWS:
        part = study.loc[study.trade_date.between(start, end)]
        wide = part.pivot(index='trade_date', columns='strategy', values='net_return')
        fees = part.pivot(index='trade_date', columns='strategy', values='cost_fraction')
        active = wide.subtract(wide.passive_weekly, axis=0)
        ir = np.sqrt(252) * active.mean() / active.std(ddof=1)
        n = len(wide)
        for block in [20, 60]:
            starts = np.random.default_rng(852).integers(n, size=(2000, (n + block - 1) // block))
            draw = (starts[:, :, None] + np.arange(block)).reshape(2000, -1)[:, :n] % n
            boot_ir = {}
            for arm in set(x for a, b, _ in effects() for x in [a, b]):
                samples = active[arm].to_numpy()[draw]
                boot_ir[arm] = np.sqrt(252) * samples.mean(axis=1) / samples.std(axis=1, ddof=1)
            for arm, reference, kind in effects():
                delta = ir[arm] - ir[reference]
                boot_delta = boot_ir[arm] - boot_ir[reference]
                lo, hi = np.quantile(boot_delta, [.025, .975])
                logs = np.log1p(wide[arm].to_numpy()) - np.log1p(wide[reference].to_numpy())
                mean = logs.mean()
                boot_mean = logs[draw].mean(axis=1)
                netlo, nethi = np.expm1(252 * np.quantile(boot_mean, [.025, .975]))
                net = 252 * (wide[arm] - wide[reference]).mean()
                fee = 252 * (fees[arm] - fees[reference]).mean()
                rows.append(dict(window=window, block_sessions=block, strategy=arm, reference=reference, effect=kind,
                    days=n, active_ir_difference=delta, active_ir_difference_ci_low=lo, active_ir_difference_ci_high=hi,
                    ir_difference_centered_bootstrap_p=(1 + (np.abs(boot_delta-delta) >= abs(delta)).sum()) / 2001,
                    geometric_net_increment=np.expm1(252 * mean), net_ci_low=netlo, net_ci_high=nethi,
                    net_centered_bootstrap_p=(1 + (np.abs(boot_mean-mean) >= abs(mean)).sum()) / 2001,
                    annual_arithmetic_net_increment=net, annual_fee_increment=fee,
                    annual_observed_gross_increment=net+fee))
        f = paired_metrics(family, 'passive_weekly', start=start, end=end, label=window)
        families.append(f.rename(columns={'holm_p_within_this_experiment': 'holm_p_41_within_window'}))
    paired = pd.DataFrame(rows)
    assert len(paired) == 72 and not paired.duplicated(['window', 'block_sessions', 'strategy', 'reference']).any()
    for block in [20, 60]:
        mask = paired.block_sessions.eq(block)
        assert mask.sum() == 36
        paired.loc[mask, 'holm36_ir'] = holm(paired.loc[mask, 'ir_difference_centered_bootstrap_p'])
        paired.loc[mask, 'holm36_net'] = holm(paired.loc[mask, 'net_centered_bootstrap_p'])
    cumulative = pd.concat(families, ignore_index=True)
    active_mask = cumulative.strategy.ne('passive_weekly')
    assert active_mask.sum() == 82
    cumulative['holm_p_82_active_windows'] = np.nan
    cumulative.loc[active_mask, 'holm_p_82_active_windows'] = holm(cumulative.loc[active_mask, 'p_two_sided'])
    return paired, cumulative


def render(study, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    wide = study.pivot(index='trade_date', columns='strategy', values='net_return')
    wealth = (1 + wide).cumprod()
    active = wide.subtract(wide.passive_weekly, axis=0)
    dates = pd.to_datetime(wide.index)
    ticks = dates[~dates.year.duplicated()]
    lanes = [('hgb_mean_fast', '#146d84', 'Fixed alpha mean'),
             ('hgb_box_fast', '#a36720', 'Coordinate box'),
             ('hgb_coherent_fast', '#5d4080', 'Whole-head coherent')]
    for kind in ['wealth', 'risk']:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        for ax, hl in zip(axes, [20, 60]):
            for prefix, color, legend in lanes:
                name = prefix + str(hl)
                values = (100*(wealth[name]/wealth.passive_weekly-1) if kind == 'wealth' else
                          100*active[name].rolling(252).std(ddof=1)*np.sqrt(252))
                ax.plot(dates, values, color=color, lw=1.25, label=legend)
            if kind == 'risk':ax.axhline(.8, color='#b23b3b', ls='--', lw=1, label='0.8% reference')
            ax.set_xticks(ticks, ticks.strftime('%Y'), fontsize=9)
            ax.set(title=f'Common risk half-life {hl}', xlim=(dates[0], dates[-1]),
                   ylabel='Net wealth relative to passive (%)' if kind == 'wealth' else 'Trailing 252-session net active TE (%)')
            ax.grid(axis='y', alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle('Same mean and covariance / uncertainty-set ablation / 2020-2024 / CNY 1bn')
        fig.savefig(output / f'coherent_{kind}.png', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, (source, shared, label), hl in [(axes[i, j], spec, half)
            for i, spec in enumerate([('hgb_cardinal_fast', 'hgb_cardinal_common', 'Magnitude'),
                                      ('hgb_blend_cubic_fast', 'hgb_blend_common', 'Cubic')])
            for j, half in enumerate([20, 60])]:
        for prefix, color, legend in [(source, '#68717c', 'Source alpha / own risk'),
                                      (shared, '#a36720', 'Source alpha / common risk'),
                                      ('hgb_mean_fast', '#146d84', 'Mean alpha / common risk')]:
            ax.plot(dates, 100*(wealth[prefix+str(hl)]/wealth.passive_weekly-1), color=color, lw=1.15, label=legend)
        ax.set_xticks(ticks, ticks.strftime('%Y'), fontsize=9)
        ax.set(title=f'{label} / half-life {hl}', xlim=(dates[0], dates[-1]), ylabel='Net wealth relative to passive (%)')
        ax.grid(axis='y', alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle('Risk-only and alpha-change controls / 2020-2024 development / CNY 1bn')
    fig.savefig(output / 'coherent_attribution.png', dpi=160)
    plt.close(fig)


def run(output, check=False):
    plan = json.loads(PLAN.read_text())
    assert plan['source_code_sha256'] == digest(Path(__file__))
    assert plan['financial_plan_sha256'] == digest(ENHANCEMENT / 'config/coherent-evaluation-20261211-v1.json')
    assert plan['ir_family_per_block'] == plan['net_family_per_block'] == 36 and plan['cumulative_candidate_windows'] == 82
    assert plan['effects'] == [dict(strategy=a, reference=b, effect=k) for a, b, k in effects()]
    pins = {name: digest(output.parent / name / 'manifest.json') for name in SOURCE_NAMES}
    code = {name: digest(Path(__file__).with_name(name)) for name in
            ['summarize_coherent.py', 'summarize_consensus.py', 'summarize_fast_risk.py', 'summarize_shape_risk.py',
             'summarize_alpha_shapes.py', 'summarize_supervised_enhancement.py', 'summarize_oldsignal_refinement.py']}
    if check:
        manifest = json.loads((output / 'manifest.json').read_text())
        assert manifest['source_pins'] == pins and manifest['source_code_sha256'] == code
        assert manifest['statistical_plan_sha256'] == digest(PLAN)
        for name, sha in manifest['files_sha256'].items():assert digest(output / name) == sha, name
    elif output.exists():
        raise FileExistsError('Use a fresh immutable output')
    paired, cumulative = generate(output.parent)
    for name, frame in [('paired_contrasts.csv', paired), ('combined_holm41_metrics.csv', cumulative)]:
        if check:pd.testing.assert_frame_equal(pd.read_csv(output / name), frame, check_dtype=False, atol=1e-12, rtol=1e-10)
        else:
            output.mkdir(parents=True, exist_ok=True)
            frame.to_csv(output / name, index=False)
    if not check:
        render(inputs(output.parent)[0], output)
        (output / 'manifest.json').write_text(json.dumps(dict(
            scope='Prespecified fixed-alpha risk attribution and coherent uncertainty, conditional development only', holdout_accessed=False,
            strategy_promoted=False, source_pins=pins, source_code_sha256=code, statistical_plan_sha256=digest(PLAN),
            primary_block_sessions=20, sensitivity_block_sessions=60, draws=2000, seed=852,
            multiplicity='Each block:18 effects times2 windows Holm36 IR and separately Holm36 net. Cumulative41active times2windows Holm82. Both blocks always reported; no favorable block/window substitution.',
            limitations='Bootstrap p values are diagnostics, not exact finite-sample inference. Prior development selection is not erased. Whole-head convex-hull uncertainty is not a confidence interval. Gross attribution is observed net plus fees, not frictionless replay.',
            files_sha256={p.name: digest(p) for p in output.iterdir() if p.is_file()}), indent=2) + '\n')
    print('Coherent/risk-attribution paired36 per block and cumulative82 diagnostics verified; final test remains sealed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ENHANCEMENT / 'analysis' / NAME)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    run(args.output, args.check)
