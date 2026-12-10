"""Audit frozen alpha amplitudes/orderings without fitting or replaying a strategy.

--check opens published decision summaries only. It cannot reproduce raw stock ranks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE='csi1000-causal-alpha-20261210-v1'
OUTPUT=ROOT/'analysis/csi1000-alpha-input-changes-20261210-v1'
BASE=['rank_momentum','rank_reversal','rank_lowvol']
LEGS=['residual_reversal','risk_adjusted_momentum','rank_lowvol']
SIGNALS=list(dict.fromkeys(['legacy_blend','equal_new_blend','causal_blend','expected_alpha',*BASE,*LEGS]))
WINDOWS={'nonwarm':dict(min_training_weeks=13,start='2020-01-01',end='2024-12-31'),
         '2021_2024':dict(min_training_weeks=13,start='2021-01-01',end='2024-12-31')}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def describe(x):
    return dict(mean=float(x.mean()),median=float(x.median()),minimum=float(x.min()),maximum=float(x.max()))


def summarize(stats,ic):
    result={}
    columns=[c for c in stats.select_dtypes(include='number') if c not in ['training_weeks','stocks']]
    for name,rules in WINDOWS.items():
        selected=stats.loc[stats.training_weeks.ge(rules['min_training_weeks'])&stats.trade_date.between(rules['start'],rules['end'])]
        q=ic.loc[ic.entry_date.isin(selected.trade_date)]
        leg={}
        for key in LEGS:
            leg[key]=dict(weight=describe(selected['weight_'+key]),slope=describe(selected['slope_'+key]),
                positive_slope_decisions=int(selected['slope_'+key].gt(0).sum()),
                mean_calibrated_coefficient=float(selected['calibrated_coefficient_'+key].mean()),
                mean_fixed_rank_coefficient=float(selected['fixed_rank_coefficient_'+key].mean()))
        labels={}
        for key,g in q.groupby('signal'):
            valid=g.rank_ic.dropna()
            labels[key]=dict(rows=len(g),informative_weeks=len(valid),mean_rank_ic=float(valid.mean()),mean_quintile_spread=float(g.q5_minus_q1.mean()))
        result[name]=dict(decisions=len(selected),first_decision=selected.trade_date.min(),last_decision=selected.trade_date.max(),
            statistics={c:describe(selected[c]) for c in columns},components=leg,existing_open5d_diagnostics=labels)
    return result


def equivalent(expected,actual,path='summary'):
    if isinstance(expected,dict):
        if set(expected)!=set(actual):raise AssertionError(path+' keys')
        for key in expected:equivalent(expected[key],actual[key],path+'/'+key)
    elif isinstance(expected,float):
        if not np.isclose(expected,actual,rtol=1e-10,atol=1e-12):raise AssertionError(path)
    elif expected!=actual:raise AssertionError(path)


def check(public):
    manifest=json.loads((public/'manifest.json').read_text())
    for name,sha in manifest['public_files_sha256'].items():
        assert digest(public/name)==sha,f'Published artifact changed: {name}'
    stats=pd.read_csv(public/'decision_stats.csv');ic=pd.read_csv(public/'ic_decision_stats.csv')
    assert not stats.trade_date.duplicated().any() and stats.training_weeks.ge(13).all()
    assert stats.trade_date.between('2020-01-01','2024-12-31').all()
    assert stats.last_label_available_date.le(stats.signal_date).all() and stats.signal_date.lt(stats.trade_date).all()
    np.testing.assert_allclose(stats.std_expected_alpha/stats.std_fixed_causal_alpha,stats.std_ratio_expected_to_fixed_causal,atol=1e-12)
    for leg in LEGS:
        np.testing.assert_allclose(stats['weight_'+leg]*stats['slope_'+leg],stats['calibrated_coefficient_'+leg],atol=1e-14)
        np.testing.assert_allclose(.0025*stats['weight_'+leg],stats['fixed_rank_coefficient_'+leg],atol=1e-14)
    np.testing.assert_allclose(stats[['weight_'+k for k in LEGS]].sum(axis=1),1.,atol=1e-12)
    expected=summarize(stats,ic);actual=json.loads((public/'summary.json').read_text())['periods'];equivalent(expected,actual)
    print(json.dumps(dict(passed=True,mode='public aggregate recomputation',private_inputs_opened=0,
        raw_stock_ranks_recomputed=False,decision_summaries=len(stats),periods=list(expected),holdout_accessed=False),indent=2))


def build(public):
    if public.exists():raise FileExistsError('Choose a fresh immutable audit directory')
    public.mkdir(parents=True)
    source=ROOT/'analysis'/SOURCE;private=ROOT/'data'/SOURCE/'scores.parquet'
    manifest=json.loads((source/'manifest.json').read_text())
    paths=[source/'manifest.json',source/'causal_weights.csv',source/'weekly_diagnostics.csv',private]
    pins={str(p):digest(p) for p in paths}
    assert pins[str(private)]==manifest['scores_sha256']
    for name in ['causal_weights.csv','weekly_diagnostics.csv']:
        assert pins[str(source/name)]==manifest['files'][name]
    protocol=dict(scope='Read-only frozen alpha-input attribution audit, not a new strategy',windows=WINDOWS,fixed_rank_scale=.0025,
        formula=dict(causal_rank='X @ u',calibrated_return='X @ (u * component_slope)',fixed_rank_return='.0025 * (X @ u)',
                     legacy_return='.0025 * mean(legacy component ranks)'),
        key_distinction='Component-specific slopes change relative coefficients and stock ordering as well as amplitude; this is not a uniform scalar-only ablation.',
        std='Cross-sectional sample std with ddof=1, within each 1000-stock decision; ratios averaged equally over decisions, not ratio of pooled std averages.',
        correlation='Spearman computed on original unscaled composite vectors using average ties; means/medians are equally weighted decision summaries.',
        slope_units='Decimal open-to-open five-session relative return per unit component score; no annualization.',
        component_definition_difference='Legacy uses global reversal/raw skipped-month momentum/lowvol; new uses within-industry reversal/risk-adjusted skipped-month momentum/same lowvol.',
        ic='Read existing public open5d weekly rank-IC/quintile diagnostics, restrict to the same selected decision windows, no new outcome construction.',
        public_check_scope='--check recomputes summary from public decision statistics and existing per-week IC records only; cannot reproduce private raw ranks or stock-vector correlations.',
        private_stock_scores_published=False,models_trained=0,strategies_replayed=0,holdout_accessed=False,
        input_sha256=pins,source_sha256=digest(Path(__file__)))
    write(public/'protocol.json',protocol)
    w=pd.read_csv(source/'causal_weights.csv').set_index('trade_date',verify_integrity=True)
    assert w.training_weeks.lt(13).sum()==15
    columns=['trade_date','signal_date',*BASE,*LEGS[:2],'legacy_blend','causal_blend','expected_alpha']
    raw=pd.read_parquet(private,columns=columns)
    assert raw.trade_date.between('2020-01-01','2024-12-31').all()
    assert raw.groupby('trade_date').size().eq(1000).all()
    rows=[];max_error=0.
    for day,g in raw.groupby('trade_date',sort=True):
        weight=w.loc[day]
        if weight.training_weeks<13:continue
        assert g.signal_date.eq(weight.signal_date).all()
        u=weight[['weight_'+k for k in LEGS]].to_numpy(float);slope=weight[['slope_'+k for k in LEGS]].to_numpy(float)
        x=g[LEGS].fillna(0).to_numpy(float)
        error=max(float(np.max(np.abs(x@u-g.causal_blend))),float(np.max(np.abs(x@(u*slope)-g.expected_alpha))))
        max_error=max(max_error,error);assert error<1e-14
        assert np.allclose(g[BASE].fillna(0).mean(axis=1),g.legacy_blend,atol=1e-14,rtol=0)
        expected=g.expected_alpha;causal=.0025*g.causal_blend;legacy=.0025*g.legacy_blend
        record=dict(trade_date=day,signal_date=weight.signal_date,training_weeks=int(weight.training_weeks),last_label_available_date=weight.last_label_available_date,stocks=len(g),
            mean_expected_alpha=float(expected.mean()),mean_fixed_causal_alpha=float(causal.mean()),mean_fixed_legacy_alpha=float(legacy.mean()),
            std_expected_alpha=float(expected.std(ddof=1)),std_fixed_causal_alpha=float(causal.std(ddof=1)),std_fixed_legacy_alpha=float(legacy.std(ddof=1)),
            std_ratio_expected_to_fixed_causal=float(expected.std(ddof=1)/causal.std(ddof=1)),
            spearman_legacy_causal=float(g.legacy_blend.rank().corr(g.causal_blend.rank())),
            spearman_expected_causal=float(expected.rank().corr(g.causal_blend.rank())),
            spearman_legacy_expected=float(g.legacy_blend.rank().corr(expected.rank())))
        for key in LEGS:
            record.update({'weight_'+key:float(weight['weight_'+key]),'slope_'+key:float(weight['slope_'+key]),
                'calibrated_coefficient_'+key:float(weight['weight_'+key]*weight['slope_'+key]),
                'fixed_rank_coefficient_'+key:float(.0025*weight['weight_'+key])})
        rows.append(record)
    stats=pd.DataFrame(rows)
    q=pd.read_csv(source/'weekly_diagnostics.csv')
    q=q.loc[q.horizon.eq('open5d')&q.entry_date.isin(stats.trade_date)&q.signal.isin(SIGNALS),
        ['entry_date','exit_date','known_date','signal','rank_ic','q5_minus_q1','pairs']]
    assert q.exit_date.le('2024-12-31').all()
    stats.to_csv(public/'decision_stats.csv',index=False);q.to_csv(public/'ic_decision_stats.csv',index=False)
    summary=dict(scope=protocol['scope'],holdout_accessed=False,models_trained=0,strategies_replayed=0,
        max_private_vector_formula_error=max_error,excluded_warmup_decisions=15,periods=summarize(stats,q),
        conclusion='Frozen rank and calibrated-return inputs differ in within-date stock ordering and in time-varying amplitude. Portfolio performance changes cannot be attributed exclusively to one uniform return scale; this audit does not estimate a causal Sharpe contribution.')
    write(public/'summary.json',summary)
    write(public/'manifest.json',dict(protocol='frozen_alpha_input_changes_v1',holdout_accessed=False,
        private_scores_sha256=pins[str(private)],causal_manifest_sha256=pins[str(source/'manifest.json')],source_sha256=digest(Path(__file__)),
        public_files_sha256={p.name:digest(p) for p in public.iterdir() if p.is_file()}))
    check(public)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUTPUT);p.add_argument('--check',action='store_true');a=p.parse_args()
    check(a.output) if a.check else build(a.output)
