"""Two predeclared OOF calibration controls; no extra model fits or profit search.

N7 adds the zero-alpha vertex to the N6 two-forecast simplex. N8 calibrates only
the rich HGB head. Coefficients are fitted on strictly mature forward forecasts,
not in-sample predictions, and estimate the transformed return target only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import research_v2_signals as signals
from index_paths import ENHANCEMENT as ROOT

NAME = 'csi1000-research-v2-calibration-20261211-v1'
PUB, DATA = ROOT/'analysis'/NAME, ROOT/'data'/NAME
PARENT = 'csi1000-research-v2-signals-20261211-v1'
PARENT_PUB, PARENT_DATA = ROOT/'analysis'/PARENT, ROOT/'data'/PARENT
FEATURE = ROOT/'data/csi1000-research-v2-features-20261211-v1'
REGISTRY = ROOT/'analysis/csi1000-research-v2-protocol-20261211-v1/registry.json'
REGISTRY_PIN = 'aa4ace494a868844e66aeec23c29b3ccf1ae18174446c1fe433ec769a1e3b1d0'
ADDENDUM = REGISTRY.with_name('calibration-addendum.json')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def put(p, v):
    with p.open('x') as f: json.dump(v, f, indent=2, allow_nan=False); f.write('\n')


def fit_zero_anchored(h, r, y, weight):
    """Solve the exact 2-D convex triangle by interior and all boundary faces."""
    h, r, y, weight = (np.asarray(x, float) for x in [h, r, y, weight])
    if not (len(h) and h.shape == r.shape == y.shape == weight.shape and
            all(np.isfinite(x).all() for x in [h, r, y, weight]) and (weight > 0).all()):
        raise ValueError('Finite common OOF observations and positive date weights required')
    w = weight/weight.sum(); x = np.c_[h, r]
    gram = x.T@(w[:, None]*x); cross = x.T@(w*y)
    choices = [np.array([0., 0.]), np.array([1., 0.]), np.array([0., 1.])]
    for j in [0, 1]:
        b = np.zeros(2); b[j] = np.clip(cross[j]/gram[j, j], 0., 1.) if gram[j, j] > 0 else 0.
        choices.append(b)
    v = h-r; denom = float(w@(v*v))
    t = float(np.clip(w@(v*(y-r))/denom, 0., 1.)) if denom > 0 else .5
    choices.append(np.array([t, 1-t]))
    interior = np.linalg.lstsq(gram, cross, rcond=None)[0]
    if (interior >= 0).all() and interior.sum() <= 1:
        choices.append(interior)
    losses = [float(w@np.square(x@b-y)) for b in choices]
    best = choices[int(np.argmin(losses))]
    single = float(np.clip(cross[0]/gram[0, 0], 0., 1.)) if gram[0, 0] > 0 else 0.
    return dict(hgb_weight=float(best[0]), ridge_weight=float(best[1]), zero_weight=float(1-best.sum()),
                mse=float(min(losses)), hgb_only_weight=single,
                hgb_only_mse=float(w@np.square(single*h-y)))


def mature_oof(oof, frame, fit_date):
    signals.development_only(frame)
    q = frame.loc[signals.training_mask(frame, fit_date)].copy()
    q['calibration_target'] = signals.target_values(q, 'price_residual')
    first = max(2018, int(fit_date[:4])-4)
    p = oof.loc[oof.trade_date.ge(f'{first}-01-01') & oof.trade_date.lt(fit_date)].copy()
    if not (p.model_fit_date.eq(p.trade_date.str[:4]+'-01-01').all()
            and p.training_label_known_max.lt(p.model_fit_date).all()):
        raise ValueError('Only genuinely forward annual forecasts may calibrate alpha')
    keys = ['trade_date', 'security_id']
    p = p.merge(q[keys+['calibration_target', 'label_known']], on=keys, validate='one_to_one')
    p = p.loc[np.isfinite(p[['p_hgb', 'p_ridge', 'calibration_target']]).all(axis=1)]
    assert p.label_known.lt(fit_date).all() and not p.empty
    return p


def prepare():
    assert sha(REGISTRY) == REGISTRY_PIN
    add = json.loads(ADDENDUM.read_text())
    assert add['before_new_candidate_economic_outcomes'] and add['extra_signals'] == ['N7', 'N8']
    if PUB.exists() or DATA.exists(): raise FileExistsError('Fresh calibration directory required')
    PUB.mkdir(parents=True); DATA.mkdir(parents=True)
    put(PUB/'protocol.json', dict(registry_sha256=REGISTRY_PIN, addendum_sha256=sha(ADDENDUM),
        source_sha256=sha(Path(__file__)), target='Same price-style residual of clipped/date-centered open5d',
        n7='min MSE(a*H+b*R-e),a>=0,b>=0,a+b<=1; fixed zero-alpha vertex',
        n8='H-only least-squares slope clipped[0,1]; same mature OOF and target',
        clock='Prior4years of genuinely forward annual OOF, label_known<Jan1, same eligible price contexts; no current-year outcomes',
        refits=0, forecast_profit_search=False, post2024_access=False))


def build():
    proto = json.loads((PUB/'protocol.json').read_text())
    assert sha(REGISTRY) == proto['registry_sha256'] == REGISTRY_PIN
    assert sha(ADDENDUM) == proto['addendum_sha256'] and sha(Path(__file__)) == proto['source_sha256']
    if (PUB/'attempt.json').exists(): raise FileExistsError('Do not overwrite calibration attempt')
    parent = json.loads((PARENT_PUB/'manifest.json').read_text())
    assert parent['passed'] and parent['registry_sha256'] == REGISTRY_PIN
    def load(name, columns=None):
        p = PARENT_DATA/name; assert sha(p) == parent['private_files_sha256'][name]
        return pd.read_parquet(p, columns=columns)
    oof = load('rich_forward_oof.parquet')
    original = load('scores.parquet')
    fm_path = ROOT/'analysis/csi1000-research-v2-features-20261211-v1/manifest.json'
    fm = json.loads(fm_path.read_text())
    registry = json.loads(REGISTRY.read_text()); assert sha(fm_path) == registry['feature_manifest_sha256']
    frames = []
    columns = ['trade_date', 'feature_date', 'security_id', 'is_train_anchor', 'x_eligible',
               'target', 'label_known', 'x07', 'x14']
    for year in range(2016, 2025):
        name = f'year={year}/part.parquet'; assert sha(FEATURE/name) == fm['private_files_sha256'][name]
        f = pd.read_parquet(FEATURE/name, columns=columns)
        c = load(f'contexts/{year}.parquet', columns=['trade_date','security_id','price_context_date','price_context_eligible','beta_rank','lag_volatility_60d'])
        frames.append(f.merge(c, on=['trade_date','security_id'], validate='one_to_one'))
    frame = pd.concat(frames, ignore_index=True)
    put(PUB/'attempt.json', dict(parent_manifest_sha256=sha(PARENT_PUB/'manifest.json'), economic_runs=0))
    rows, coefficients = [], []
    for year in range(2020, 2025):
        fit_date = f'{year}-01-01'; q = mature_oof(oof, frame, fit_date)
        weights = fit_zero_anchored(q.p_hgb, q.p_ridge, q.calibration_target, signals.date_weights(q.trade_date))
        coefficients.append(dict(fit_date=fit_date, rows=len(q), dates=q.trade_date.nunique(),
            first=q.trade_date.min(), last=q.trade_date.max(), label_known_max=q.label_known.max(), **weights))
        p = original.loc[original.trade_date.str.startswith(str(year))].copy()
        h, r = p.p_N4.to_numpy(float), p.p_N5.to_numpy(float)
        good = np.isfinite(h) & np.isfinite(r)
        out = p[['trade_date','feature_date','security_id']].copy()
        out['alpha_N7'] = np.where(good, weights['hgb_weight']*h+weights['ridge_weight']*r, 0.)
        out['alpha_N8'] = np.where(np.isfinite(h), weights['hgb_only_weight']*h, 0.)
        out['fallback_N7'], out['fallback_N8'] = ~good, ~np.isfinite(h)
        out['model_fit_date'] = fit_date; rows.append(out)
    scores = pd.concat(rows, ignore_index=True)
    assert len(scores) == 257000 and np.isfinite(scores[['alpha_N7','alpha_N8']]).all(axis=None)
    path = DATA/'scores.parquet'; scores.to_parquet(path, index=False, compression='zstd')
    pd.DataFrame(coefficients).to_csv(PUB/'coefficients.csv', index=False, mode='x')
    put(PUB/'manifest.json', dict(passed=True, source_sha256=sha(Path(__file__)), registry_sha256=REGISTRY_PIN,
        parent_manifest_sha256=sha(PARENT_PUB/'manifest.json'), addendum_sha256=sha(ADDENDUM),
        private_files_sha256={'scores.parquet':sha(path)}, models_refitted=0, post2024_access=False,
        files_sha256={p.name:sha(p) for p in PUB.iterdir() if p.is_file()}))
    print('Completed fixed zero-anchored OOF calibration, no economic outcomes evaluated')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare', action='store_true'); g.add_argument('--build', action='store_true')
    a = p.parse_args(); (prepare if a.prepare else build)()
