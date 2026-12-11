"""Versioned audit clock repair; preserves the initial audit and its failure.

Annual Jan1 fit may follow the prior-session feature_date (e.g. Jan2 decision).
The fit must precede the decision; training-label availability must precede fit.
All financial arithmetic, tolerances and inputs remain the frozen initial audit.
"""
import argparse
import traceback
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits
import audit_research_v2_portfolios as base

INITIAL = base.OUT
OUT = base.ROOT/'analysis/csi1000-research-v2-portfolios-audit-20261211-v2'
INITIAL_SOURCE_PIN = '7d83ffded71f86e2cfd23c65e939d993c5893a661e9f5a4c480c28295873c0e8'
STUDY_PIN = 'aaf3c2a5520a61b1c56087720008c7b60608aa55e1a4b662acce76c819797a0a'
BASE_PATHS = base.source_paths()


def validate_score_clock(scores, training_known=None):
    assert scores.model_fit_date.eq(scores.trade_date.str[:4]+'-01-01').all()
    assert scores.model_fit_date.lt(scores.trade_date).all()
    assert scores.feature_date.lt(scores.trade_date).all()
    if training_known is not None:
        assert training_known.notna().all() and training_known.lt(scores.model_fit_date).all()


def load_scores():
    tables=[]
    for suffix, arms in [('signals',list(range(7))),('calibration',[7,8])]:
        name=f'csi1000-research-v2-{suffix}-20261211-v1'
        mf=base.read(base.ROOT/'analysis'/name/'manifest.json');assert mf['passed']
        path=base.ROOT/'data'/name/'scores.parquet'
        assert base.digest(path)==mf['private_files_sha256']['scores.parquet']
        cols=['trade_date','security_id','feature_date','model_fit_date']
        cols += [prefix+f'N{i}' for i in arms for prefix in ['alpha_','fallback_']]
        if suffix=='signals':cols+=['training_label_known_max']
        scores=pd.read_parquet(path,columns=cols)
        assert len(scores)==257000 and not scores.duplicated(['trade_date','security_id']).any()
        assert scores.trade_date.between('2020-01-02','2024-12-31').all()
        validate_score_clock(scores,scores.training_label_known_max if suffix=='signals' else None)
        tables.append(scores)
    combined=tables[0].merge(tables[1],on=['trade_date','security_id','feature_date','model_fit_date'],validate='one_to_one')
    path=base.ROOT/'data/csi1000-alpha-shapes-20261211-v1/scores.parquet'
    shape=pd.read_parquet(path,columns=['trade_date','security_id','signal_date','alpha_hgb_cardinal','alpha_hgb_blend_cubic'])
    shape[base.HORIZON]=(shape.alpha_hgb_cardinal+shape.alpha_hgb_blend_cubic)*.5
    combined=combined.merge(shape[['trade_date','security_id','signal_date',base.HORIZON]],on=['trade_date','security_id'],validate='one_to_one')
    return {day:g.set_index('security_id',verify_integrity=True) for day,g in combined.groupby('trade_date')}


def paths():
    return BASE_PATHS+[Path(__file__),base.ROOT/'tests/test_audit_research_v2_portfolios_v2.py']


def install():
    assert base.digest(Path(base.__file__))==INITIAL_SOURCE_PIN
    base.OUT=OUT
    base.source_paths=paths
    base.load_scores=load_scores


def prepare():
    assert base.digest(Path(base.__file__))==INITIAL_SOURCE_PIN
    original=base.read(INITIAL/'protocol.json')
    assert (INITIAL/'failure.log').exists() and (INITIAL/'attempt.json').exists()
    assert base.digest(base.CONFIG/'registry.json')==base.REG_PIN
    assert base.digest(base.CONFIG/'calibration-addendum.json')==base.ADD_PIN
    assert base.digest(base.PUB/'manifest.json')==STUDY_PIN
    boundaries=[]
    for suffix in ['signals','calibration']:
        name=f'csi1000-research-v2-{suffix}-20261211-v1'
        path=base.ROOT/'data'/name/'scores.parquet'
        mf=base.read(base.ROOT/'analysis'/name/'manifest.json')
        assert base.digest(path)==mf['private_files_sha256']['scores.parquet']
        clocks=pd.read_parquet(path,columns=['trade_date','feature_date','model_fit_date'])
        validate_score_clock(clocks)
        affected=clocks.loc[clocks.model_fit_date.gt(clocks.feature_date)]
        for stamps,g in affected.groupby(['trade_date','feature_date','model_fit_date']):
            boundaries.append(dict(source=suffix,trade_date=stamps[0],feature_date=stamps[1],model_fit_date=stamps[2],rows=len(g)))
    OUT.mkdir(parents=True,exist_ok=False)
    spec=dict(original)
    spec.update(outcome_access_before_prepare=True,technical_repair_only=True,financial_rules_changed=False,
        numeric_tolerances_changed=False,original_audit_failed=True,
        study_manifest_sha256=STUDY_PIN,legal_fit_after_feature_boundaries=boundaries,
        correction='AnnualJan1 model_fit_date<trade_date; feature_date<trade_date independently. No requirement model_fit_date<=feature_date. Strict training_label_known<fit retained.',
        original_failure_sha256={name:base.digest(INITIAL/name) for name in ['protocol.json','attempt.json','failure.log']},
        source_pins={str(p.relative_to(base.INDEX)):base.digest(p) for p in paths()})
    base.put(OUT/'protocol.json',spec)
    print('PREPARED versioned clock-only repair; original failed audit untouched')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','run','check']:g.add_argument('--'+name,action='store_true')
    args=p.parse_args()
    install()
    if args.prepare:prepare()
    elif args.check:
        base.check()
        spec=base.read(OUT/'protocol.json')
        for name,pin in spec['original_failure_sha256'].items():assert base.digest(INITIAL/name)==pin
        assert base.digest(base.PUB/'manifest.json')==STUDY_PIN
    else:
        try:
            with threadpool_limits(limits=1):base.run()
        except BaseException:
            if OUT.exists() and not (OUT/'failure.log').exists():
                with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
