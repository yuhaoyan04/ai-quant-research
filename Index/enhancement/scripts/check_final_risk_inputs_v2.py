"""Read-only public input-package checks; optional local private prefix verification."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from index_paths import ENHANCEMENT as ROOT
from build_final_quote_supervised_features import digest


def locate(recorded):
    """Resolve source files strictly inside this checkout, never an old absolute tree."""
    s=str(recorded)
    token='/Index/enhancement/'
    if token in s:s=s.split(token,1)[1]
    elif s.startswith('Index/enhancement/'):s=s[len('Index/enhancement/'):]
    elif s.startswith('enhancement/'):s=s[len('enhancement/'):]
    result=(ROOT/s).resolve()
    if not result.is_relative_to(ROOT.resolve()):raise ValueError('Source outside checkout')
    return result


def check(kind,private=False):
    name='csi1000-final-'+kind+'-inputs-20261211-'+('v2' if kind=='risk' else 'v1');pub=ROOT/'analysis'/name;data=ROOT/'data'/name
    m=json.loads((pub/'manifest.json').read_text());assert m['passed'] and m['final_protocol_sha256']=='a7f3dcec4849a8726a3d332f1e900437687cfa8655722a330205926af27871ed'
    for rel,h in m['files_sha256'].items():assert digest(pub/rel)==h,rel
    proto=json.loads((pub/'protocol.json').read_text())
    for p,h in proto['source_pins'].items():assert digest(locate(p))==h,p
    inputs=json.loads((pub/'inputs.json').read_text())
    for p,h in inputs['source_pins'].items():
        assert len(h)==64 and all(c in '0123456789abcdef' for c in h)
        local=locate(p)
        if '/analysis/' in str(local):assert digest(local)==h,p
    if kind=='model':
        assert m['old_models_refitted']==0 and m['new_hgb_fits']==2 and m['new_prediction_rows']==98000
        assert m['old_scores_exact_rows']==257000 and m['old_feature_parts_byte_exact']==9
        assert m['no_strategy_returns_computed'] and m['no_IC_computed']
        f=pd.read_csv(pub/'fit_clock.csv',dtype={'fit_date':str,'label_known_max':str})
        assert f.fit_date.tolist()==['2025-01-01','2026-01-01'] and f.label_known_max.lt(f.fit_date).all()
        w=pd.read_csv(pub/'training_weights.csv');totals=w.groupby('fit_date').weight_sum
        for _,g in w.groupby('fit_date'):assert np.allclose(g.weight_sum,g.weight_sum.iloc[0],rtol=1e-12,atol=1e-8)
        c=pd.read_csv(pub/'coverage.csv');assert len(c)==98 and c.rows.eq(1000).all()
        assert c.signal_date.lt(c.trade_date).all() and c.model_fit_date.lt(c.trade_date).all()
    else:
        assert m['old_contexts_exact']==257 and m['new_contexts']==98 and m['contexts']==355
        assert m['value_PB_read'] is False and m['legacy_beta_retained']
        assert m['financial_value_exposure_excluded'] and 'value' not in m['factor_names']
        c=pd.read_csv(pub/'coverage.csv');assert len(c)==355 and int(c.prefix_exact.sum())==257
        assert c.signal_date.lt(c.risk_date).all() and c.risk_date.lt(c.trade_date).all()
        s=pd.read_csv(pub/'source_clock.csv');assert s.exposure_source_date_max.lt(s.trade_date).all()
    if private:
        for rel,h in m['private_files_sha256'].items():assert digest(data/rel)==h,rel
        if kind=='model':
            original=ROOT/'data/final-quote-supervised-features-20261210-v1'
            for year in range(2016,2025):assert digest(data/f'features/year={year}/part.parquet')==digest(original/f'year={year}/part.parquet')
            models=ROOT/'data/csi1000-final-quote-models-20261210-v1/models'
            for p in models.glob('*.joblib'):assert digest(data/'models'/p.name)==digest(p)
            p=pd.read_parquet(data/'scores.parquet');old=pd.read_parquet(ROOT/'data/csi1000-alpha-shapes-20261211-v1/scores.parquet')
            pd.testing.assert_frame_equal(p.loc[p.trade_date.lt('2025-01-01'),old.columns].reset_index(drop=True),old,check_exact=True,check_dtype=False)
            np.testing.assert_array_equal(p.alpha_mean,.5*(p.alpha_hgb_cardinal+p.alpha_hgb_blend_cubic))
            assert len(p)==355000 and not p.duplicated(['trade_date','security_id']).any()
        else:
            from build_final_risk_inputs_v2 import assert_exact
            with (data/'risk_contexts.pkl').open('rb') as f:ctx=pickle.load(f)
            with (ROOT/'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl').open('rb') as f:old=pickle.load(f)
            for day,value in old.items():assert_exact(value,ctx[day],day)
            assert len(ctx)==355
            for day,value in ctx.items():
                assert value['risk_date']<day and value['signal_date']<value['risk_date']
                assert np.isfinite(value['root']).all() and np.isfinite(value['d']).all() and (value['d']>0).all()
                np.testing.assert_array_equal(value['beta_style'],value['beta_style_legacy'])
    return dict(passed=True,kind=kind,private_checked=private,manifest_sha256=digest(pub/'manifest.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['model','risk'],required=True);p.add_argument('--private',action='store_true');a=p.parse_args();print(json.dumps(check(a.kind,a.private)))
