"""Prespecified longer-block dependence sensitivity; never selects a strategy."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from summarize_fast_risk import inputs, PARENTS, STUDY
from summarize_oldsignal_refinement import WINDOWS, holm

NAME = 'csi1000-fast-risk-block60-20261211-v1'
PLAN = 'be4bb8f90b321f52b719bdab6483deaf7439b63a137b6f16a8351c28ec9857a5'


def generate(analysis):
    study, _ = inputs(analysis)
    rows = []
    for window, start, end in WINDOWS:
        part = study.loc[study.trade_date.between(start, end)]
        wide = part.pivot(index='trade_date', columns='strategy', values='net_return')
        n = len(wide)
        starts = np.random.default_rng(852).integers(n, size=(2000, (n + 59) // 60))
        draw = (starts[:, :, None] + np.arange(60)).reshape(2000, -1)[:, :n] % n
        active = wide.subtract(wide.passive_weekly, axis=0)
        ir = np.sqrt(252) * active.mean() / active.std(ddof=1)
        boot_ir = {}
        for name in set(PARENTS) | set(PARENTS.values()) | {'raw_old_guarded'}:
            e = active[name].to_numpy()[draw]
            boot_ir[name] = np.sqrt(252) * e.mean(axis=1) / e.std(axis=1, ddof=1)
        for name, parent in PARENTS.items():
            for reference in [parent, 'raw_old_guarded']:
                observed = ir[name] - ir[reference]
                b = boot_ir[name] - boot_ir[reference]
                lo, hi = np.quantile(b, [.025, .975])
                logs = np.log1p(wide[name].to_numpy()) - np.log1p(wide[reference].to_numpy())
                mean = logs.mean()
                boot = logs[draw].mean(axis=1)
                netlo, nethi = np.expm1(252 * np.quantile(boot, [.025, .975]))
                rows.append(dict(window=window, strategy=name, reference=reference,
                    is_parent_contrast=reference == parent, active_ir_difference=observed,
                    active_ir_difference_ci_low=lo, active_ir_difference_ci_high=hi,
                    ir_difference_centered_bootstrap_p=(1 + (np.abs(b-observed) >= abs(observed)).sum()) / 2001,
                    geometric_net_increment=np.expm1(252 * mean), net_ci_low=netlo, net_ci_high=nethi,
                    net_centered_bootstrap_p=(1 + (np.abs(boot-mean) >= abs(mean)).sum()) / 2001))
    result = pd.DataFrame(rows)
    assert len(result) == 16 and not result.duplicated(['window', 'strategy', 'reference']).any()
    result['holm16_ir'] = holm(result.ir_difference_centered_bootstrap_p)
    result['holm16_net'] = holm(result.net_centered_bootstrap_p)
    return result


def run(output, check=False):
    analysis = output.parent
    plan = ENHANCEMENT / 'config/fast-risk-block60-sensitivity-20261211-v1.json'
    assert digest(plan) == PLAN
    p = json.loads(plan.read_text())
    assert p['block_sessions'] == 60 and p['draws'] == 2000 and p['seed'] == 852
    pins = dict(study_manifest_sha256=digest(analysis / STUDY / 'manifest.json'),
                primary_manifest_sha256=digest(analysis / 'csi1000-fast-risk-comparisons-20261211-v1/manifest.json'),
                protocol_sha256=PLAN, source_code_sha256=digest(Path(__file__)),
                primary_source_sha256=digest(Path(__file__).with_name('summarize_fast_risk.py')))
    if check:
        m = json.loads((output / 'manifest.json').read_text())
        assert m['pins'] == pins
        for n, h in m['files_sha256'].items():
            assert digest(output / n) == h, n
    elif output.exists():
        raise FileExistsError('Use a fresh immutable destination')
    frame = generate(analysis)
    if check:
        pd.testing.assert_frame_equal(frame, pd.read_csv(output / 'paired_block60.csv'), check_dtype=False, atol=1e-12, rtol=1e-10)
    else:
        output.mkdir(parents=True)
        frame.to_csv(output / 'paired_block60.csv', index=False)
        (output / 'manifest.json').write_text(json.dumps(dict(
            scope='Predeclared60-session block sensitivity, conditional development only',
            holdout_accessed=False, strategy_promoted=False, block_length_selected_from_results=False,
            inference='Centered circular-block bootstrap diagnostic, not exact finite-sample inference; no promotion from a favorable sensitivity alone',
            pins=pins, files_sha256={'paired_block60.csv': digest(output / 'paired_block60.csv')}), indent=2) + '\n')
    print('Prespecified60-session sensitivity verified; no strategy selected or final test accessed')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ENHANCEMENT / 'analysis' / NAME)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    run(args.output, args.check)
