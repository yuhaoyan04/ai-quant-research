"""Read-only independent arithmetic/clock/forward-diagnostic checker for shape risk scales.

Public mode never opens private books, quotes or risk arrays. It recomputes scales
and diagnostic summaries from frozen public reference-window aggregates.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PUB=ROOT/'analysis/csi1000-shape-risk-scales-20261211-v1'
ARMS=['ridge_cardinal','hgb_cardinal','old_cubic','hgb_blend_cubic']
SOURCE_PIN='444b7e0abc411b93eb596b20eee35a7cab4abad015a92fce4aec29074cbb2f77'
RISK_PIN='78a509419820f9e782db76b5749ae2b88d42012cd9b38f8e0ff96303aae4779f'
VALID_PIN='687e1493eec497520a1a158c18e3f6fe09598366a458eab3172fc21fedc535bb'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def csv(path):return pd.read_csv(path,keep_default_na=False,float_precision='round_trip')


def arithmetic(windows,day,risk_date,arm,strict=False):
    cutoff=str((pd.Timestamp(day)-pd.Timedelta(days=364)).date());eligible=[]
    # Deliberately independent scalar-row loop, no producer functions imported.
    for r in windows.itertuples(index=False):
        if r.source_arm!=arm or not cutoff<=r.source_decision_date<day:continue
        if not (r.strict_available if strict else r.proxy_available):continue
        if not r.label_available_date or not r.label_available_date<day or not r.label_end<risk_date:continue
        eligible.append(r)
    n=len(eligible);vf=math.fsum(r.forecast_variance for r in eligible);vr=math.fsum(r.realized_variance_proxy for r in eligible);ratio=vr/vf if n else 1.
    return dict(n=n,k=(26+n*ratio)/(26+n) if n>=13 else 1.,sumVf=vf,sumVr=vr,pooled_variance_ratio=ratio,last_label_end=max((r.label_end for r in eligible),default=''),last_available_date=max((r.label_available_date for r in eligible),default=''),last_source_decision_date=max((r.source_decision_date for r in eligible),default=''),training_windows_with_unknown_legs=sum(r.unknown_leg_days>0 for r in eligible),training_unknown_abs_weight_day_sum=math.fsum(r.unknown_abs_weight_day_sum for r in eligible))


def verify_data(public):
    p=json.loads((public/'protocol.json').read_text());fp=json.loads((public/'forward_diagnostic_protocol.json').read_text());pins=json.loads((public/'input_pins.json').read_text())
    assert p['prior_windows']==26 and p['minimum_mature_windows']==13 and p['lookback_calendar_days']==364 and p['horizon_sessions']==20
    assert p['source_manifest_sha256']==pins['source_manifest_sha256']==SOURCE_PIN
    assert p['risk_manifest_sha256']==pins['risk_manifest_sha256']==RISK_PIN and p['shape_validation_manifest_sha256']==pins['shape_validation_manifest_sha256']==VALID_PIN
    assert not p['holdout_accessed'] and not p['clipping'] and not p['parameter_search'] and p['strategies_replayed']==0
    assert fp['models']==['raw','scaled'] and fp['labels_used_to_update_k_before_maturity']==False
    for key,pin in [('source_portfolios',SOURCE_PIN),('risk',RISK_PIN),('shape_validation',VALID_PIN),('gap_inventory',pins['gap_inventory_manifest_sha256'])]:assert digest(public/(key+'_manifest.json'))==pin
    cal=csv(public/'calendar_2019_2024.csv').trade_date.tolist();assert len(cal)==len(set(cal)) and cal==sorted(cal) and cal[0]>='2019-01-01' and cal[-1]<='2024-12-31'
    positions={d:i for i,d in enumerate(cal)}
    w=csv(public/'reference_windows.csv');w['realized_variance_proxy']=pd.to_numeric(w.realized_variance_proxy,errors='coerce')
    scales=csv(public/'risk_scale.csv');strict=csv(public/'strict_maturity_diagnostic.csv')
    assert len(w)==len(scales)==len(strict)==1028 and set(w.source_arm)==set(ARMS)
    assert not w.duplicated(['source_decision_date','source_arm']).any() and not scales.duplicated(['trade_date','source_arm']).any()
    assert w.groupby('source_arm').source_decision_date.nunique().eq(257).all() and scales.groupby('source_arm').trade_date.nunique().eq(257).all()
    assert np.isfinite(w.forecast_variance).all() and w.forecast_variance.gt(0).all()
    for r in w.itertuples(index=False):
        pos=positions[r.source_decision_date];future=cal[pos+1:pos+21];full=len(future)==20 and pos+21<len(cal)
        end=future[-1] if future else '';next_known=cal[pos+21] if full else ''
        assert r.source_risk_date==cal[pos-1] and r.label_start==(future[0] if future else '') and r.label_end==end and r.calendar_next_known==next_known and r.available_sessions==len(future)
        assert r.label_available_date==(max(next_known,r.maximum_adopted_quote_available_date) if next_known else '')
        should=(full and r.label_available_date<='2024-12-31' and not r.invalid_existing_row_leg_days and not r.missing_availability_leg_days and np.isfinite(r.realized_variance_proxy) and r.realized_variance_proxy>0)
        assert r.proxy_available==should and r.strict_available==(should and r.unknown_leg_days==0)
        assert 0<=r.observed_abs_exposure_coverage<=1+1e-12 and r.unknown_leg_days+r.finite_reference_leg_days+r.invalid_existing_row_leg_days==r.available_sessions*r.nonzero_legs
        assert abs(r.unknown_signed_weight_day_sum)<=r.unknown_abs_weight_day_sum+1e-12 and r.maximum_abs_unknown_signed_weight<=r.maximum_unknown_abs_weight+1e-12
    for r in scales.itertuples(index=False):
        assert r.risk_date==cal[positions[r.trade_date]-1]
        expected=arithmetic(w,r.trade_date,r.risk_date,r.source_arm)
        assert r.n==r.train_n==expected['n'] and r.warmup==(r.n<13)
        for key in ['k','sumVf','sumVr','pooled_variance_ratio','training_unknown_abs_weight_day_sum']:np.testing.assert_allclose(getattr(r,key),expected[key],rtol=1e-12,atol=1e-18)
        for key in ['last_label_end','last_available_date','last_source_decision_date','training_windows_with_unknown_legs']:assert getattr(r,key)==expected[key]
        if r.n:assert r.last_available_date<r.trade_date and r.last_label_end<r.risk_date
    for r in strict.itertuples(index=False):
        e=arithmetic(w,r.trade_date,r.risk_date,r.source_arm,strict=True)
        assert r.strict_mature_n==e['n'] and r.strict_below_minimum==(e['n']<13)
    annual=csv(public/'strict_annual_diagnostic.csv')
    for r in annual.itertuples(index=False):
        q=w.loc[w.source_arm.eq(r.source_arm)&w.source_decision_date.str.startswith(str(r.year))];d=strict.loc[strict.source_arm.eq(r.source_arm)&strict.trade_date.str.startswith(str(r.year))]
        assert r.reference_windows==len(q) and r.proxy_available_windows==q.proxy_available.sum() and r.strict_available_windows==q.strict_available.sum()
        assert r.strict_below_minimum_decisions==d.strict_below_minimum.sum() and r.decisions==len(d)
    summary=csv(public/'scale_summary.csv')
    for r in summary.itertuples(index=False):
        g=scales.loc[scales.source_arm.eq(r.source_arm)];q=w.loc[w.source_arm.eq(r.source_arm)];d=strict.loc[strict.source_arm.eq(r.source_arm)]
        assert r.decisions==len(g) and r.warmup_decisions==g.warmup.sum() and r.maximum_n==g.n.max()
        assert r.first_scaled_decision==g.loc[~g.warmup,'trade_date'].min()
        np.testing.assert_allclose([r.minimum_k,r.maximum_k,r.mean_k],[g.k.min(),g.k.max(),g.k.mean()],rtol=1e-12)
        assert r.proxy_available_windows==q.proxy_available.sum() and r.strict_available_windows==q.strict_available.sum() and r.strict_below_minimum_decisions==d.strict_below_minimum.sum()
        assert r.windows_with_absent_legs==q.unknown_leg_days.gt(0).sum() and r.maximum_unknown_abs_weight==q.maximum_unknown_abs_weight.max()
    f=csv(public/'forward_forecasts.csv')
    for col in ['realized_variance_proxy','qlike_raw','qlike_scaled']:f[col]=pd.to_numeric(f[col],errors='coerce')
    assert len(f)==1028 and not f.duplicated(['source_decision_date','source_arm']).any()
    lookup=scales.set_index(['trade_date','source_arm']);wl=w.set_index(['source_decision_date','source_arm'])
    for r in f.itertuples(index=False):
        s=lookup.loc[(r.source_decision_date,r.source_arm)];ref=wl.loc[(r.source_decision_date,r.source_arm)]
        assert r.k_at_source_decision==s.k and r.train_n_at_source_decision==s.n and r.warmup_at_source_decision==s.warmup and r.scale_risk_date==s.risk_date
        assert r.forecast_variance==ref.forecast_variance and (r.realized_variance_proxy==ref.realized_variance_proxy or np.isnan(r.realized_variance_proxy) and np.isnan(ref.realized_variance_proxy))
        np.testing.assert_allclose(r.scaled_forecast_variance,s.k*r.forecast_variance,rtol=1e-14)
        if ref.proxy_available:
            for col,pred in [('qlike_raw',r.forecast_variance),('qlike_scaled',r.scaled_forecast_variance)]:
                z=r.realized_variance_proxy/pred;np.testing.assert_allclose(getattr(r,col),z-math.log(z)-1,rtol=1e-12,atol=1e-14)
        else:assert np.isnan(r.qlike_raw) and np.isnan(r.qlike_scaled)
    fs=csv(public/'forward_summary.csv');assert len(fs)==56
    for r in fs.itertuples(index=False):
        g=f.loc[f.source_arm.eq(r.source_arm)]
        if r.period=='2021-2024':g=g.loc[g.source_decision_date.ge('2021-01-01')]
        elif r.period!='2020-2024':g=g.loc[g.source_decision_date.str.startswith(r.period)]
        q=g.loc[g.proxy_available&q_positive(g.realized_variance_proxy)]
        col='forecast_variance' if r.model=='raw' else 'scaled_forecast_variance';vf=math.fsum(q[col]);vr=math.fsum(q.realized_variance_proxy);mean=math.fsum(q['qlike_'+r.model])/len(q)
        assert r.reference_windows==len(g) and r.paired_available_windows==len(q) and r.excluded_windows==len(g)-len(q)
        np.testing.assert_allclose([r.forecast_sum,r.realized_sum,r.sumratio,r.mean_normalized_qlike],[vf,vr,vf/vr,mean],rtol=1e-12,atol=1e-14)
    return dict(passed=True,holdout_accessed=False,source_shape_portfolio_manifest_sha256=SOURCE_PIN,source_shape_validation_manifest_sha256=VALID_PIN,base_risk_payload_sha256=pins['risk_payload_sha256'],risk_scale_sha256=digest(public/'risk_scale.csv'),reference_windows_sha256=digest(public/'reference_windows.csv'),checker_sha256=digest(Path(__file__)),decisions=1028,reference_windows=1028,proxy_available_windows=int(w.proxy_available.sum()),strict_available_windows=int(w.strict_available.sum()),public_arithmetic_from_window_aggregates=True,stock_level_forecasts_recomputed=False,private_inputs_opened=0,original_shape_independent_validation_passed=True,calibration_scope='explicit absent-row valuation-carry proxy only; no economic-risk guarantee')


def q_positive(x):return np.isfinite(x)&(x>0)


def issue_receipt(public):
    receipt=verify_data(public)
    with (public/'receipt.json').open('x') as f:json.dump(receipt,f,indent=2,allow_nan=False);f.write('\n')
    return receipt


def check(public):
    m=json.loads((public/'manifest.json').read_text());assert m['passed'] and not m['holdout_accessed']
    for n,h in m['files_sha256'].items():assert digest(public/n)==h,n
    assert m['code_sha256']==digest(Path(__file__).with_name('build_shape_risk_scales.py')) and m['checker_sha256']==digest(Path(__file__))
    assert m['risk_scale_sha256']==digest(public/'risk_scale.csv') and m['source_shape_validation_passed']
    assert verify_data(public)==json.loads((public/'receipt.json').read_text())
    assert m['private_files_sha256']['reference_books.parquet']==m['private_interfaces']['reference_books']['sha256']
    print(json.dumps(dict(passed=True,mode='public independent scale/clock/paired-forward arithmetic',private_inputs_opened=0,stock_level_forecasts_recomputed=False,holdout_accessed=False),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=PUB);a=p.parse_args();check(a.output)
