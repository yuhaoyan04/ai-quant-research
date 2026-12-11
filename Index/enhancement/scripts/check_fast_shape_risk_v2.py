"""Independent public arithmetic checker v2: exact numeric repr parsing; frozen payload unchanged."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PUB=ROOT/'analysis/csi1000-fast-shape-risk-scales-20261211-v1'
ARMS=['hgb_cardinal','hgb_blend_cubic']
SLOW_PIN='a4d0ad2d8f1613988b73229d3780392d8b6d5de4c19d4180e9ea58c68fa26efd'
SOURCE_PIN='444b7e0abc411b93eb596b20eee35a7cab4abad015a92fce4aec29074cbb2f77'
PARENT_PIN='439485e777543e0520b11dad708ff1b56c333b6b74b27fe6b54a2d9d0eb21264'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def csv(p):return pd.read_csv(p,keep_default_na=False,float_precision='round_trip')

def parse_numeric(series):
    # Empty fields force object strings. pd.to_numeric would reparse with its
    # default fast parser and discard the requested CSV round-trip precision.
    return pd.Series([np.nan if x=='' else float(x) for x in series],index=series.index,dtype=float)


def independent_fast(rows,calendar,day,risk_date,arm,half_life,slow_k):
    positions={d:i for i,d in enumerate(calendar)};rp=positions[risk_date];left=max(0,rp-252);chosen=[]
    for row in rows:
        if row.source_arm!=arm or not row.proxy_available:continue
        if not left<=positions[row.label_day]<rp or not row.label_known_date or not row.label_known_date<day:continue
        chosen.append(row)
    n=len(chosen);square=0.;neff=0.;mean=real=pred=rho=np.nan;available=False
    if n:
        unnormalized=[2.**(-(rp-1-positions[r.label_day])/half_life) for r in chosen];denom=math.fsum(unnormalized);weights=[w/denom for w in unnormalized]
        square=math.fsum(w*w for w in weights);neff=1/square;mean=math.fsum(w*r.z_proxy for w,r in zip(weights,chosen));pred=math.fsum(w*r.raw_forecast_variance for w,r in zip(weights,chosen))
        if 1-square>0:real=math.fsum(w*(r.z_proxy-mean)**2 for w,r in zip(weights,chosen))/(1-square)
        if n>=60 and math.isfinite(real) and real>0 and math.isfinite(pred) and pred>0:
            rho=real/pred;available=math.isfinite(rho) and rho>0
    return dict(n=n,n_eff=neff,sum_w_squared=square,weighted_mean_z=mean,v_real=real,v_pred=pred,fast_ratio=rho,fast_available=available,effective_k=max(slow_k,rho) if available else slow_k,floor_active=not available or rho<=slow_k,candidate_label_start=calendar[left] if rp>left else '',candidate_label_end=calendar[rp-1] if rp>left else '',first_used_label_day=min((r.label_day for r in chosen),default=''),last_label_day=max((r.label_day for r in chosen),default=''),last_known_date=max((r.label_known_date for r in chosen),default=''),used_labels_with_unknown_legs=sum(r.unknown_legs>0 for r in chosen))


def verify_data(public):
    protocol=json.loads((public/'protocol.json').read_text());pins=json.loads((public/'input_pins.json').read_text());slowmanifest=json.loads((public/'slow_manifest.json').read_text())
    assert protocol['unscaled_source_manifest_sha256']==pins['unscaled_source_manifest_sha256']==SOURCE_PIN
    assert protocol['slow_calibration_manifest_sha256']==pins['slow_manifest_sha256']==SLOW_PIN
    assert protocol['parent_scaled_strategy_manifest_sha256']==pins['parent_strategy_manifest_sha256']==PARENT_PIN
    assert protocol['half_lives']==[20,60] and protocol['lookback_exchange_label_days']==252 and protocol['minimum_available_labels']==60 and not protocol['holdout_accessed']
    assert digest(public/'slow_manifest.json')==SLOW_PIN and digest(public/'parent_strategy_manifest.json')==PARENT_PIN and digest(public/'unscaled_source_manifest.json')==SOURCE_PIN
    for src,name in [('risk_scale.csv','slow_scales.csv'),('reference_windows.csv','slow_reference_windows.csv'),('calendar_2019_2024.csv','calendar_2019_2024.csv')]:assert digest(public/name)==slowmanifest['files_sha256'][src]
    assert digest(public/'shape_validation_manifest.json')==pins['source_shape_validation_manifest_sha256']
    cal=csv(public/'calendar_2019_2024.csv').trade_date.tolist();positions={d:i for i,d in enumerate(cal)};assert cal==sorted(set(cal)) and cal[0]>='2019-01-01' and cal[-1]<='2024-12-31'
    # Parent slow numbers deliberately use its original default parser.
    slow=pd.read_csv(public/'slow_scales.csv');reference=pd.read_csv(public/'slow_reference_windows.csv');reference=reference.loc[reference.source_arm.isin(ARMS)]
    labels=csv(public/'source_daily_proxy.csv');scales=csv(public/'scales.csv')
    for col in ['z_proxy','raw_forecast_variance']:labels[col]=parse_numeric(labels[col])
    for col in ['fast_ratio','weighted_mean_z','v_real','v_pred']:scales[col]=parse_numeric(scales[col])
    days=[d for d in cal if d>='2020-01-01'];assert len(labels)==2*len(days) and not labels.duplicated(['label_day','source_arm']).any() and set(labels.source_arm)==set(ARMS)
    anchors=sorted(slow.trade_date.unique());rlookup=reference.set_index(['source_decision_date','source_arm'])
    for r in labels.itertuples(index=False):
        i=positions[r.label_day];next_day=cal[i+1] if i+1<len(cal) else '';tau=max((d for d in anchors if d<r.label_day),default='')
        assert r.source_decision_date==tau and r.calendar_next_known==next_day
        if not tau:
            assert not r.proxy_available and not r.strict_available and np.isnan(r.z_proxy) and np.isnan(r.raw_forecast_variance)
        else:
            source=rlookup.loc[(tau,r.source_arm)];assert r.source_risk_date==source.source_risk_date
            np.testing.assert_allclose(r.raw_forecast_variance,source.forecast_variance,rtol=1e-12,atol=1e-20)
            assert r.source_decision_date<r.label_day and r.raw_forecast_variance>0
            assert r.label_known_date==(max(next_day,r.maximum_adopted_quote_available_date) if next_day else '')
            usable=bool(next_day and r.label_known_date<='2024-12-31' and not r.invalid_existing_row_legs and not r.missing_availability_legs and np.isfinite(r.z_proxy))
            assert r.proxy_available==usable and r.strict_available==(usable and r.unknown_legs==0)
            assert r.unknown_legs+r.invalid_existing_row_legs+r.finite_reference_legs==r.nonzero_legs
            assert abs(r.unknown_signed_weight)<=r.unknown_abs_weight+1e-12 and 0<=r.observed_abs_exposure_coverage<=1+1e-12
    assert len(scales)==1028 and not scales.duplicated(['trade_date','source_arm','half_life']).any() and set(scales.half_life)=={20,60}
    sl=slow.set_index(['trade_date','source_arm']);rows=list(labels.itertuples(index=False))
    for r in scales.itertuples(index=False):
        assert r.risk_date==cal[positions[r.trade_date]-1] and r.variant==r.source_arm+'_fast'+str(r.half_life)
        assert r.slow_k==float(sl.loc[(r.trade_date,r.source_arm),'k'])
        e=independent_fast(rows,cal,r.trade_date,r.risk_date,r.source_arm,r.half_life,r.slow_k)
        assert r.n==e['n'] and r.warmup==(r.n<60) and r.fast_available==e['fast_available'] and r.floor_active==e['floor_active']
        for col in ['n_eff','sum_w_squared','weighted_mean_z','v_real','v_pred','fast_ratio','effective_k']:np.testing.assert_allclose(getattr(r,col),e[col],rtol=1e-12,atol=1e-18,equal_nan=True)
        for col in ['candidate_label_start','candidate_label_end','first_used_label_day','last_label_day','last_known_date','used_labels_with_unknown_legs']:assert getattr(r,col)==e[col]
        assert r.effective_k>=r.slow_k and np.isfinite(r.effective_k) and r.effective_k>0
        if not r.fast_available:assert r.effective_k==r.slow_k
        if r.n:assert r.last_label_day<r.risk_date and r.last_known_date<r.trade_date
    summary=csv(public/'scale_summary.csv')
    for r in summary.itertuples(index=False):
        q=scales.loc[scales.variant.eq(r.variant)];assert r.decisions==len(q)==257 and r.fast_available_decisions==q.fast_available.sum() and r.fallback_decisions==(~q.fast_available).sum() and r.floor_active_decisions==q.floor_active.sum()
        assert r.first_fast_available==q.loc[q.fast_available,'trade_date'].min()
        np.testing.assert_allclose([r.minimum_effective_k,r.maximum_effective_k,r.mean_effective_k,r.maximum_fast_ratio,r.maximum_n,r.maximum_n_eff],[q.effective_k.min(),q.effective_k.max(),q.effective_k.mean(),q.fast_ratio.max(),q.n.max(),q.n_eff.max()],rtol=1e-12)
    forward=csv(public/'forward_forecasts.csv');forward['realized_variance_proxy']=parse_numeric(forward.realized_variance_proxy);assert len(forward)==514
    fl=scales.set_index(['trade_date','source_arm','half_life'])
    for r in forward.itertuples(index=False):
        ref=rlookup.loc[(r.source_decision_date,r.source_arm)];assert r.forecast_variance==ref.forecast_variance and r.proxy_available==ref.proxy_available
        assert r.realized_variance_proxy==ref.realized_variance_proxy or np.isnan(r.realized_variance_proxy) and np.isnan(ref.realized_variance_proxy)
        ks={'raw':1.,'slow':float(sl.loc[(r.source_decision_date,r.source_arm),'k']),'fast20':float(fl.loc[(r.source_decision_date,r.source_arm,20),'effective_k']),'fast60':float(fl.loc[(r.source_decision_date,r.source_arm,60),'effective_k'])}
        for model,k in ks.items():
            assert getattr(r,'k_'+model)==k;np.testing.assert_allclose(getattr(r,'forecast_'+model),r.forecast_variance*k,rtol=1e-14)
            qlike=getattr(r,'qlike_'+model)
            if r.proxy_available:
                z=r.realized_variance_proxy/getattr(r,'forecast_'+model);np.testing.assert_allclose(float(qlike),z-math.log(z)-1,rtol=1e-12,atol=1e-14)
            else:assert qlike==''
    fs=csv(public/'forward_summary.csv');assert len(fs)==56
    for r in fs.itertuples(index=False):
        g=forward.loc[forward.source_arm.eq(r.source_arm)]
        if r.period=='2021-2024':g=g.loc[g.source_decision_date.ge('2021-01-01')]
        elif r.period!='2020-2024':g=g.loc[g.source_decision_date.str.startswith(r.period)]
        q=g.loc[g.proxy_available];vf=math.fsum(q['forecast_'+r.model]);vr=math.fsum(q.realized_variance_proxy);ql=math.fsum(float(x) for x in q['qlike_'+r.model])/len(q)
        assert r.reference_windows==len(g) and r.paired_available_windows==len(q) and r.right_censored_or_unavailable==len(g)-len(q)
        np.testing.assert_allclose([r.forecast_sum,r.realized_sum,r.sumratio,r.mean_normalized_qlike],[vf,vr,vf/vr,ql],rtol=1e-12,atol=1e-14)
    return dict(passed=True,holdout_accessed=False,unscaled_source_manifest_sha256=SOURCE_PIN,slow_calibration_manifest_sha256=SLOW_PIN,parent_scaled_strategy_manifest_sha256=PARENT_PIN,base_risk_payload_sha256=pins['base_risk_payload_sha256'],source_shape_validation_manifest_sha256=pins['source_shape_validation_manifest_sha256'],scales_sha256=digest(public/'scales.csv'),source_daily_proxy_sha256=digest(public/'source_daily_proxy.csv'),checker_sha256=digest(Path(__file__)),decisions=1028,daily_labels=len(labels),public_arithmetic_recomputed=True,stock_level_proxy_recomputed=False,private_inputs_opened=0,all_effective_k_at_least_parent_slow=True,original_builtin_check_failed=True,numerical_payload_accepted_by_independent_check=True,original_checker_sha256=digest(Path(__file__).with_name('check_fast_shape_risk.py')),original_failure_log_sha256=digest(public/'original_builtin_check_failure.log'))


def issue_receipt(public):
    receipt=verify_data(public)
    with (public/'receipt.json').open('x') as f:json.dump(receipt,f,indent=2,allow_nan=False);f.write('\n')


def check(public):
    m=json.loads((public/'manifest.json').read_text());assert m['passed'] and not m['holdout_accessed']
    for n,h in m['files_sha256'].items():assert digest(public/n)==h,n
    assert m['code_sha256']==digest(Path(__file__).with_name('build_fast_shape_risk.py')) and m['checker_sha256']==digest(Path(__file__))
    assert m['original_builtin_check_failed'] and m['numerical_payload_accepted_by_independent_check']
    assert m['original_checker_sha256']==digest(Path(__file__).with_name('check_fast_shape_risk.py'))
    assert m['scales_sha256']==digest(public/'scales.csv') and verify_data(public)==json.loads((public/'receipt.json').read_text())
    print(json.dumps(dict(passed=True,private_inputs_opened=0,public_arithmetic_recomputed=True,stock_level_proxy_recomputed=False,holdout_accessed=False),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=PUB);a=p.parse_args();check(a.output)
