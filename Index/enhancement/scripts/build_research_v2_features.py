"""Append a fixed, causal OHLC/amount feature family to the immutable 18-X release.

Research v2 is a new development study. It never modifies or reruns the consumed
v1 evaluation and never reads post-2024 prices. Formula families are inspired by
public price/volume research, not a claim of an exact Alpha158 implementation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from index_paths import ENHANCEMENT as ROOT

NAME = 'csi1000-research-v2-features-20261211-v1'
PUBLIC, PRIVATE = ROOT/'analysis'/NAME, ROOT/'data'/NAME
OLD = ROOT/'data/final-quote-supervised-features-20261210-v1'
OLD_PUB = ROOT/'analysis/final-quote-supervised-features-20261210-v1'
PANEL = ROOT/'data/causal-adjusted-quotes-20261210-v1'
OLD_PIN = 'f64bc92b77cc84ed68283850e4523be0fb86cbede4857aeadbba3ca34816ced1'
PANEL_PIN = '23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
WINDOWS = (5, 20, 60)
DAILY = ['body', 'range', 'body_range', 'upper_shadow', 'lower_shadow', 'close_location', 'overnight_gap']
ROLLING = ['close_ma_deviation', 'standardized_log_slope', 'log_price_r2', 'channel_position',
           'close_drawdown', 'amount_cv', 'corr_logprice_logamount', 'corr_return_amount_change',
           'amount_weighted_return', 'signed_amount_share', 'signed_illiquidity', 'positive_fraction',
           'return_skew', 'gap_intraday_corr', 'return_lag_corr', 'amount_relative_mean']
FEATURE_NAMES = DAILY+[f'{name}_{n}' for n in WINDOWS for name in ROLLING]
NEW_COLS = [f'z{i:02d}' for i in range(1, len(FEATURE_NAMES)+1)]
BASE_COLS = [f'x{i:02d}' for i in range(1, 19)]
FIELDS = ['security_id', 'trade_date', 'available_date', 'adjusted_mark_close', 'adjusted_open',
          'adjusted_high', 'adjusted_low', 'adjusted_close', 'amount', 'reference_proxy_return',
          'adjustment_segment', 'adjustment_linked', 'observed_trade', 'execution_eligible', 'price_treatment']


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def put(p, x):
    with p.open('x') as f:
        json.dump(x, f, indent=2, ensure_ascii=False, allow_nan=False); f.write('\n')


def divide(a, b):
    return a/b.where(b.abs() > 1e-12)


def raw_features(mark, o, h, l, c, amount, ret):
    """All operators look backward; input index is the exchange calendar."""
    spread = h-l
    gap = np.log(o/mark.shift(1))
    intra = np.log(c/o)
    la = np.log(amount.where(amount > 0))
    lm = np.log(mark.where(mark > 0))
    out = dict(body=divide(c-o, o), range=divide(spread, o), body_range=divide(c-o, spread),
        upper_shadow=divide(h-np.maximum(o, c), o), lower_shadow=divide(np.minimum(o, c)-l, o),
        close_location=divide(2*c-h-l, spread), overnight_gap=gap)
    for n in WINDOWS:
        # OLS slope and R^2 of log price against [0,...,n-1], valid full windows only.
        x = np.arange(n, dtype=float); x -= x.mean(); sx = float(x@x)
        time = np.arange(len(lm), dtype=float)
        centered_time = pd.Series(time-(n-1)/2, index=lm.index)
        slope = ((lm.mul(time, axis=0).rolling(n).sum()
                  -lm.rolling(n).sum().mul(centered_time, axis=0))/sx)
        var = lm.rolling(n).var(ddof=1)
        values = dict(close_ma_deviation=divide(mark, mark.rolling(n).mean())-1,
            standardized_log_slope=divide(slope, np.sqrt(var)),
            log_price_r2=divide(slope.pow(2)*sx, (n-1)*var).clip(0, 1),
            channel_position=divide(mark-l.rolling(n).min(), h.rolling(n).max()-l.rolling(n).min()),
            close_drawdown=divide(mark, mark.rolling(n).max())-1,
            amount_cv=divide(amount.rolling(n).std(ddof=1), amount.rolling(n).mean()),
            corr_logprice_logamount=lm.rolling(n).corr(la),
            corr_return_amount_change=ret.rolling(n).corr(la.diff()),
            amount_weighted_return=divide((ret*amount).rolling(n).sum(), amount.rolling(n).sum()),
            signed_amount_share=divide((np.sign(ret)*amount).rolling(n).sum(), amount.rolling(n).sum()),
            signed_illiquidity=(ret/amount.where(amount > 0)*1e8).rolling(n).mean(),
            positive_fraction=ret.gt(0).astype(float).where(ret.notna()).rolling(n).mean(),
            return_skew=ret.rolling(n).skew(), gap_intraday_corr=gap.rolling(n).corr(intra),
            return_lag_corr=ret.rolling(n).corr(ret.shift(1)),
            amount_relative_mean=divide(amount, amount.rolling(n).mean())-1)
        out.update({f'{key}_{n}': values[key] for key in ROLLING})
    assert list(out) == FEATURE_NAMES
    return out


def sample_batch(table, index, ids, decision, feature_dates, next_dates):
    d = index.get_indexer(pd.DatetimeIndex(table['trade_date'].to_numpy()))
    s = ids.get_indexer(table['security_id'].to_pylist())
    assert min(d) >= 0 and min(s) >= 0
    def grid(key):
        z = np.full((len(index), len(ids)), np.nan)
        z[d, s] = table[key].to_numpy(zero_copy_only=False)
        return pd.DataFrame(z)
    available = pd.DatetimeIndex(table['available_date'].to_numpy())
    ready = np.zeros((len(index), len(ids)), bool)
    ready[d, s] = available <= next_dates[d]
    disputed = np.zeros_like(ready)
    disputed[d, s] = pc.starts_with(table['price_treatment'], 'disputed').to_numpy(zero_copy_only=False)
    good = ready & ~disputed
    mark = grid('adjusted_mark_close').where(good)
    mark = mark.where(mark > 0)
    observed = grid('observed_trade').eq(1) & grid('execution_eligible').eq(1) & good
    series = [grid(f'adjusted_{k}').where(observed) for k in ['open', 'high', 'low', 'close']]
    series = [v.where(v > 0) for v in series]
    segment = grid('adjustment_segment')
    ret = grid('reference_proxy_return').where(good & grid('adjustment_linked').eq(1) & segment.eq(segment.shift(1)))
    ret = ret.where(np.isfinite(ret) & ret.gt(-1))
    amount = grid('amount').where(good); amount = amount.where(amount.ge(0))
    raw = raw_features(mark, *series, amount, ret)
    pos = index.get_indexer(feature_dates)
    assert min(pos) >= 0
    result = pd.DataFrame(dict(trade_date=np.repeat(decision.strftime('%Y-%m-%d'), len(ids)),
                               security_id=np.tile(ids, len(decision))))
    for col, key in zip(NEW_COLS, FEATURE_NAMES): result[col] = raw[key].to_numpy()[pos].ravel()
    return result


def rank_append(base, raw):
    keys = ['trade_date', 'security_id']
    assert not raw.duplicated(keys).any()
    out = base.merge(raw, on=keys, how='left', validate='one_to_one', sort=False)
    good = out.x_eligible
    x = out.loc[good, NEW_COLS].replace([np.inf, -np.inf], np.nan)
    groups = x.groupby(out.loc[good, 'trade_date'])
    ranks = 2*(groups.rank(method='average')-1)/(groups.transform('count')-1)-1
    # A cross-section with only tied values has zero centered rank. Unknown X
    # becomes neutral zero only after eligibility; Y never enters this procedure.
    out[NEW_COLS] = np.nan
    out.loc[good, NEW_COLS] = ranks.fillna(0)
    out['additional_features_finite'] = x.notna().sum(axis=1).reindex(out.index).astype('Int64')
    pd.testing.assert_frame_equal(out[base.columns], base, check_exact=True)
    quality = {key: dict(finite=int(x[col].notna().sum()), missing=int(x[col].isna().sum()))
               for col, key in zip(NEW_COLS, FEATURE_NAMES)}
    return out, quality


def prepare():
    if PUBLIC.exists() or PRIVATE.exists(): raise FileExistsError('New immutable feature destination required')
    assert sha(OLD_PUB/'manifest.json') == OLD_PIN and sha(PANEL/'manifest.json') == PANEL_PIN
    PUBLIC.mkdir(parents=True); PRIVATE.mkdir(parents=True)
    put(PUBLIC/'protocol.json', dict(study='Research v2 fixed55 additional features; no post-2024 access',
        features=dict(zip(NEW_COLS, FEATURE_NAMES)), old_columns=BASE_COLS, windows=list(WINDOWS),
        source_sha256=sha(Path(__file__)), source_manifest_sha256=OLD_PIN, source_quotes_manifest_sha256=PANEL_PIN,
        years=list(range(2016, 2025)), forward_labels_used_to_screen_features=False,
        transform='Same-date all-market eligible average-tie rank[-1,1]; constant/singleton/missing neutral0; ineligible null',
        eligibility='Use exact archived x_eligible and original253 comparable mark/link gates; no futureY filtering. New OHLC rolling features require fully observed windows.',
        new_labels=False, old_X_Y_metadata_unchanged=True, financial_backtests=0,
        source_reference='https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py',
        reference_scope='Independent formulas for selected OHLC/amount families; not exact Alpha158, no VWAP or split-unadjusted share-volume rolling features',
        pristine_independent_sample_claim=False))


def build():
    protocol = json.loads((PUBLIC/'protocol.json').read_text())
    assert protocol['source_sha256'] == sha(Path(__file__))
    assert not (PUBLIC/'attempt.json').exists()
    put(PUBLIC/'attempt.json', dict(source_sha256=sha(Path(__file__)), financial_backtests=0))
    qm = json.loads((PANEL/'manifest.json').read_text())
    ym = {r['year']: r['sha256'] for r in qm['years'] if 2015 <= r['year'] <= 2024}
    old = json.loads((OLD_PUB/'manifest.json').read_text())
    dates = []
    for year in ym:
        p = PANEL/f'year={year}/data.parquet'; assert sha(p) == ym[year]
        dates.extend(pc.unique(pq.ParquetFile(p).read(columns=['trade_date'])['trade_date']).to_pylist())
    calendar = pd.DatetimeIndex(sorted(set(dates))); assert calendar.max().year == 2024
    coverage, private_pins = [], {}
    for year in range(2016, 2025):
        bp = OLD/f'year={year}/part.parquet'
        assert sha(bp) == old['private_files_sha256'][str(bp.relative_to(OLD))]
        base = pd.read_parquet(bp)
        decision = pd.DatetimeIndex(sorted(base.trade_date.unique()))
        feature_dates = pd.DatetimeIndex(base.groupby('trade_date').feature_date.first().reindex(decision.strftime('%Y-%m-%d')))
        assert (feature_dates < decision).all()
        lo = max(0, calendar.get_loc(feature_dates[0])-61)
        hi = calendar.get_loc(feature_dates[-1])+1
        index = calendar[lo:hi]
        # Receipt comparison uses the actual next exchange session even at the window boundary.
        following = calendar[calendar.get_indexer(index)+1]
        tab = pa.concat_tables([pq.ParquetFile(PANEL/f'year={int(y)}/data.parquet').read(columns=FIELDS) for y in index.year.unique()])
        tab = tab.filter(pc.and_(pc.greater_equal(tab['trade_date'], index[0].to_pydatetime()),
                                pc.less_equal(tab['trade_date'], index[-1].to_pydatetime())))
        ids = pd.Index(sorted(pc.unique(tab['security_id']).to_pylist()))
        tab = tab.sort_by([('security_id', 'ascending')]); counts = pc.value_counts(tab['security_id'])
        count = dict(zip(counts.field('values').to_pylist(), counts.field('counts').to_pylist()))
        bounds = np.r_[0, np.cumsum([count[k] for k in ids])]; batches = []
        for start in range(0, len(ids), 128):
            stop = min(start+128, len(ids))
            part = tab.slice(int(bounds[start]), int(bounds[stop]-bounds[start]))
            batches.append(sample_batch(part, index, ids[start:stop], decision, feature_dates, following))
        extra = pd.concat(batches, ignore_index=True)
        result, qa = rank_append(base, extra)
        assert result.trade_date.str.startswith(str(year)).all()
        dest = PRIVATE/f'year={year}/part.parquet'; dest.parent.mkdir()
        result.to_parquet(dest, index=False, compression='zstd')
        private_pins[str(dest.relative_to(PRIVATE))] = sha(dest)
        for name, q in qa.items(): coverage.append(dict(year=year, feature=name, rows=len(result), eligible=int(result.x_eligible.sum()), **q))
        print('FEATURES', year, len(result), flush=True)
    pd.DataFrame(coverage).to_csv(PUBLIC/'coverage.csv', index=False, mode='x')
    put(PUBLIC/'manifest.json', dict(passed=True, source_sha256=sha(Path(__file__)), columns=BASE_COLS+NEW_COLS,
        source_manifest_sha256=OLD_PIN, source_quotes_manifest_sha256=PANEL_PIN,
        private_files_sha256=private_pins, old_X_Y_metadata_unchanged=True, reserved_partitions_opened=0,
        strategy_outcomes_computed=False, files_sha256={p.name:sha(p) for p in PUBLIC.iterdir() if p.is_file()}))


def check():
    m = json.loads((PUBLIC/'manifest.json').read_text()); assert m['passed']
    assert sha(Path(__file__)) == m['source_sha256']
    for p, h in m['files_sha256'].items(): assert sha(PUBLIC/p) == h
    assert m['reserved_partitions_opened'] == 0 and m['old_X_Y_metadata_unchanged']
    print('PASS fixed55 added OHLC/amount features;18original X and labels unchanged')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); g = p.add_mutually_exclusive_group(required=True)
    for name in ['prepare', 'build', 'check']: g.add_argument('--'+name, action='store_true')
    a = p.parse_args(); (prepare if a.prepare else build if a.build else check)()
