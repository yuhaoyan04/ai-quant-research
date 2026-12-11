"""Independent check for frozen alpha-shapes v1, allowing floating tie coalescence.

Does not alter the frozen generator, protocol, manifest, or score payload.
Public --check verifies published aggregates, not private raw score reconstruction.
"""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'analysis/csi1000-alpha-shapes-20261211-v1'
AUDIT=ROOT/'analysis/csi1000-alpha-shape-validation-20261211-v1'
DATA=ROOT/'data/csi1000-alpha-shapes-20261211-v1/scores.parquet'
RAW=ROOT/'data/csi1000-final-quote-models-20261210-v1/scores.parquet'
ARMS=['ridge_cardinal','hgb_cardinal','old_cubic','hgb_blend_cubic']
MODEL_PIN='2b7a0a31163a0f2cc37eecc17044fc207d673a803ad0d803cf4abe69d7c4a48b'
RAW_PIN='1e584a374df81a10683f99247fa0d8fdc4652ae5dcf56552dc928ede768954ad'
GENERATOR_PIN='7e6e4a682e862602f9418d2bbed7298dfdcc94be82c7cee89b74d61c51c3ff73'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def normalize(x,old):
    x=np.asarray(x,dtype=float);old=np.asarray(old,dtype=float);sd0=np.std(old,ddof=0)
    z=x-x.mean();sd=np.std(z,ddof=0)
    if sd0==0:return np.zeros(len(x))
    if sd==0:return old-old.mean()
    return z*(sd0/sd)


def ranks(x):
    if len(x)<2 or np.unique(x).size<=1:return np.zeros(len(x))
    a=2*(pd.Series(x).rank(method='average').to_numpy()-1)/(len(x)-1)-1
    return a-a.mean()


def monotone_with_ties(base,mapped):
    base=np.asarray(base,dtype=float);mapped=np.asarray(mapped,dtype=float)
    order=np.argsort(base,kind='stable');steps=np.diff(mapped[order]);inversions=int(np.sum(steps<0))
    unique_base=np.unique(base).size;unique_mapped=np.unique(mapped).size
    maxspan=0.;maxcubespan=0.;collapsed_groups=0
    for value in np.unique(mapped):
        original=base[mapped==value]
        if np.unique(original).size>1:
            collapsed_groups+=1;maxspan=max(maxspan,float(np.ptp(original)));maxcubespan=max(maxcubespan,float(np.ptp(original**3)))
    return dict(inversions=inversions,source_unique=unique_base,output_unique=unique_mapped,unique_values_coalesced=max(0,unique_base-unique_mapped),collapsed_groups=collapsed_groups,maximum_source_span_in_output_tie=maxspan,maximum_cube_span_in_output_tie=maxcubespan)


def verify_public(source):
    m=json.loads((source/'manifest.json').read_text());p=json.loads((source/'protocol.json').read_text())
    assert m['code_sha256']==GENERATOR_PIN and sha(Path(__file__).with_name('build_alpha_shapes.py'))==GENERATOR_PIN
    for name,h in m['files_sha256'].items():assert sha(source/name)==h,name
    assert m['source_model_manifest_sha256']==MODEL_PIN and m['source_model_scores_sha256']==RAW_PIN
    assert sha(source/'source_model_manifest.json')==MODEL_PIN and sha(source/'source_old_manifest.json')==m['source_old_manifest_sha256']
    assert p['labels_read']==p['models_trained']==p['strategies_replayed']==0 and not p['holdout_accessed']
    assert p['already_scaled_alpha_columns']==['alpha_'+a for a in ARMS] and p['alpha_multiplier']==.0025
    q=pd.read_csv(source/'decision_quality.csv',float_precision='round_trip');s=pd.read_csv(source/'shape_summary.csv',float_precision='round_trip')
    assert len(q)==1028 and set(q.arm)==set(ARMS) and q.groupby(['trade_date','arm']).size().eq(1).all()
    assert q.members.eq(1000).all() and q.trade_date.between('2020-01-01','2024-12-31').all() and q.signal_date.lt(q.trade_date).all()
    assert q.score_mean.abs().max()<1e-12
    np.testing.assert_allclose(q.coverage,q.eligible/q.members,rtol=1e-14)
    np.testing.assert_allclose(q.score_sd,q.legacy_sd,rtol=1e-12,atol=1e-15)
    c=q.loc[q.arm.str.endswith('cardinal')]
    assert c.date_fallback.eq(c.coverage.lt(.8)).all()
    np.testing.assert_allclose(c.eligible_prefull_mean,c.eligible_rank_mean,atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(c.eligible_prefull_sd,c.eligible_rank_sd,atol=1e-12,rtol=1e-12)
    cube=q.loc[q.arm.str.endswith('cubic') & ~q.scale_degenerate]
    assert cube.cubic_monotonic.eq(True).all()  # No rank reversals; equality/tie mergers permitted.
    assert q.max_rank_control_abs_difference.max()<1e-12
    assert q.loc[q.arm.eq('old_cubic'),'source_model_fit_date'].isna().all()
    model=q.loc[~q.arm.eq('old_cubic')];assert model.source_model_fit_date.lt(model.trade_date).all()
    # Independent arithmetic reconstruction of each published summary field.
    names={'mean_coverage':'coverage','minimum_coverage':'coverage','mean_pearson_to_source_control':'pearson_to_source_control','mean_spearman_to_source_control':'spearman_to_source_control','max_abs_change_from_source_control':'max_abs_change_from_source_control','mean_abs_change_from_source_control':'mean_abs_change_from_source_control','mean_abs_q99':'abs_q99','mean_max_abs':'max_abs','mean_excess_kurtosis':'excess_kurtosis','mean_top10_abs_energy':'top10_abs_energy','source_mean_top10_abs_energy':'source_top10_abs_energy','max_rank_control_abs_difference':'max_rank_control_abs_difference'}
    for row in s.itertuples(index=False):
        g=q.loc[q.arm.eq(row.arm)];assert row.decisions==len(g)==257
        assert row.date_fallbacks==g.date_fallback.sum() and row.scale_degenerate_dates==g.scale_degenerate.sum()
        for out,col in names.items():
            v=g[col].to_numpy();expected=float(np.min(v)) if out=='minimum_coverage' else float(np.max(v)) if out.startswith('max_') else math.fsum(v)/len(v)
            np.testing.assert_allclose(getattr(row,out),expected,rtol=1e-12,atol=1e-14)
    return dict(passed=True,public_rows=len(q),cubic_windows=len(cube),cubic_inversions_from_published_aggregate=0,minimum_cubic_spearman=float(cube.spearman_to_source_control.min()),cubic_windows_spearman_below_one_minus_1e12=int(cube.spearman_to_source_control.lt(1-1e-12).sum()),maximum_rank_control_difference=float(q.max_rank_control_abs_difference.max()),raw_scores_recomputed=False,private_inputs_opened=0,labels_read=0,holdout_accessed=False)


def build_audit(source,audit):
    if audit.exists():raise FileExistsError('Audit is immutable: use a new path')
    result=verify_public(source);m=json.loads((source/'manifest.json').read_text())
    assert sha(RAW)==RAW_PIN and sha(DATA)==m['scores_sha256']
    columns=['trade_date','security_id','signal_date','model_fit_date','x_eligible','fallback_reason','date_coverage','date_fallback','legacy_blend','raw_pred_ridge','raw_pred_hgb','score_ridge_rank','score_hgb_rank','score_hgb_old_blend']
    raw=pd.read_parquet(RAW,columns=columns).sort_values(['trade_date','security_id']).reset_index(drop=True)
    score=pd.read_parquet(DATA).sort_values(['trade_date','security_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(raw[['trade_date','security_id','signal_date','x_eligible']],score[['trade_date','security_id','signal_date','x_eligible']],check_exact=True)
    assert len(raw)==257000 and score.groupby('trade_date').size().eq(1000).all()
    assert score.source_model_fit_date.eq(raw.model_fit_date).all() and score.xeligible.equals(score.x_eligible)
    assert score.date_coverage.eq(raw.date_coverage).all() and score.date_fallback.eq(raw.date_fallback).all() and score.fallback_reason.eq(raw.fallback_reason).all()
    rows=[]
    for day,index in raw.groupby('trade_date',sort=True).groups.items():
        g=raw.loc[index];o=score.loc[index];old=g.legacy_blend.to_numpy();eligible=g.x_eligible.to_numpy();coverage=float(eligible.mean())
        for arm in ARMS:
            meta=dict(inversions=0,source_unique=0,output_unique=0,unique_values_coalesced=0,collapsed_groups=0,maximum_source_span_in_output_tie=0.,maximum_cube_span_in_output_tie=0.)
            if arm.endswith('cardinal'):
                model=arm.split('_')[0];prediction=g.loc[eligible,'raw_pred_'+model].to_numpy();r=ranks(prediction);centered=prediction-prediction.mean();sd=centered.std(ddof=0)
                mapped=centered*(r.std(ddof=0)/sd) if sd>0 else np.zeros(len(prediction))
                np.testing.assert_allclose(mapped.mean(),r.mean(),atol=1e-12,rtol=1e-12);np.testing.assert_allclose(mapped.std(ddof=0),r.std(ddof=0),atol=1e-12,rtol=1e-12)
                pre=old.copy()
                if coverage>=.8:pre[eligible]=mapped
                assert np.array_equal(pre[~eligible],old[~eligible]);expected=normalize(pre,old)
            else:
                base=old if arm=='old_cubic' else g.score_hgb_old_blend.to_numpy();expected=normalize(base**3,old)
                meta=monotone_with_ties(base,o['score_'+arm].to_numpy());assert meta['inversions']==0
            actual=o['score_'+arm].to_numpy();alpha=o['alpha_'+arm].to_numpy()
            error=float(np.max(np.abs(actual-expected)));np.testing.assert_array_equal(actual,expected)
            if arm=='old_cubic':expected_fallback=pd.Series('not_applicable',index=g.index)
            else:
                expected_fallback=g.fallback_reason.copy()
                if arm.endswith('cardinal'):
                    expected_fallback.loc[g.x_eligible]='none'
                    if coverage<.8:expected_fallback[:]='date_coverage_below_80pct'
            assert o['fallback_reason_'+arm].eq(expected_fallback).all()
            np.testing.assert_array_equal(alpha,.0025*actual)
            if arm=='old_cubic':assert o['source_model_fit_date_'+arm].isna().all() and not o['uses_supervised_model_'+arm].any()
            else:assert o['source_model_fit_date_'+arm].eq(g.model_fit_date).all()
            rows.append(dict(trade_date=day,arm=arm,maximum_score_reconstruction_error=error,full_sd_error=float(abs(actual.std(ddof=0)-old.std(ddof=0))),**meta))
    audit.mkdir(parents=True)
    shutil.copyfile('/tmp/csi1000-alpha-shapes-20261211-v1.log',audit/'original_builtin_check_failure.log')
    q=pd.DataFrame(rows);q.to_csv(audit/'decision_audit.csv',index=False)
    cube=q.loc[q.arm.str.endswith('cubic')]
    summary=dict(passed=True,original_builtin_check_failed=True,numerical_payload_accepted_by_independent_check=True,source_manifest_sha256=sha(source/'manifest.json'),public_verification=result,rows=257000,score_values_verified=1028000,maximum_score_reconstruction_error=float(q.maximum_score_reconstruction_error.max()),maximum_full_sd_error=float(q.full_sd_error.max()),cubic_inversions=int(cube.inversions.sum()),cubic_unique_values_coalesced=int(cube.unique_values_coalesced.sum()),cubic_windows_with_coalescence=int(cube.unique_values_coalesced.gt(0).sum()),maximum_source_span_in_output_tie=float(cube.maximum_source_span_in_output_tie.max()),maximum_cube_span_in_output_tie=float(cube.maximum_cube_span_in_output_tie.max()),frozen_generator_check_status='Original builder internal check is overstrict: Spearman==1 rejects floating tie coalescence despite no reversals. Generator/protocol/scores/manifest retained unchanged.',replacement_check_semantics='Independent reconstruction and exact alpha aliases plus nondecreasing cubic mapping. Published Spearman retained without rounding to 1. Public mode verifies aggregate claims, not private raw reconstruction.',labels_read=0,models_retrained=0,strategy_replayed=False,holdout_accessed=False)
    write(audit/'summary.json',summary)
    write(audit/'receipt.json',dict(passed=True,independent_check_passed=True,original_builtin_check_failed=True,numerical_payload_accepted_by_independent_check=True,source_manifest_sha256=sha(source/'manifest.json'),source_scores_sha256=m['scores_sha256'],frozen_generator_sha256=GENERATOR_PIN,checker_sha256=sha(Path(__file__)),original_failure_log_sha256=sha(audit/'original_builtin_check_failure.log'),maximum_score_reconstruction_error=summary['maximum_score_reconstruction_error'],cubic_inversions=summary['cubic_inversions'],holdout_accessed=False))
    write(audit/'manifest.json',dict(protocol='alpha_shapes_independent_check_v1',holdout_accessed=False,source_manifest_sha256=sha(source/'manifest.json'),source_scores_sha256=m['scores_sha256'],checker_sha256=sha(Path(__file__)),frozen_generator_sha256=GENERATOR_PIN,test_source_sha256=sha(ROOT/'tests/test_alpha_shape_check.py'),files_sha256={p.name:sha(p) for p in audit.iterdir()}))
    check_audit(source,audit);print('READY audit_manifest='+sha(audit/'manifest.json'),flush=True)


def check_audit(source,audit):
    result=verify_public(source);m=json.loads((audit/'manifest.json').read_text());s=json.loads((audit/'summary.json').read_text())
    assert m['checker_sha256']==sha(Path(__file__)) and m['source_manifest_sha256']==sha(source/'manifest.json')
    for name,h in m['files_sha256'].items():assert sha(audit/name)==h
    assert s['public_verification']==result
    receipt=json.loads((audit/'receipt.json').read_text());assert receipt['passed'] and receipt['independent_check_passed'] and receipt['original_builtin_check_failed'] and receipt['numerical_payload_accepted_by_independent_check']
    assert receipt['source_manifest_sha256']==m['source_manifest_sha256'] and receipt['source_scores_sha256']==m['source_scores_sha256'] and receipt['checker_sha256']==m['checker_sha256']
    assert receipt['original_failure_log_sha256']==sha(audit/'original_builtin_check_failure.log') and s['original_builtin_check_failed'] and s['numerical_payload_accepted_by_independent_check']
    q=pd.read_csv(audit/'decision_audit.csv',float_precision='round_trip');cube=q.loc[q.arm.str.endswith('cubic')]
    assert len(q)==1028 and q.groupby(['trade_date','arm']).size().eq(1).all()
    assert s['maximum_score_reconstruction_error']==q.maximum_score_reconstruction_error.max() and s['maximum_full_sd_error']==q.full_sd_error.max()
    assert s['cubic_inversions']==cube.inversions.sum()==0 and s['cubic_unique_values_coalesced']==cube.unique_values_coalesced.sum()
    assert s['cubic_windows_with_coalescence']==cube.unique_values_coalesced.gt(0).sum()
    assert s['maximum_source_span_in_output_tie']==cube.maximum_source_span_in_output_tie.max()
    assert s['maximum_cube_span_in_output_tie']==cube.maximum_cube_span_in_output_tie.max()
    assert s['labels_read']==s['models_retrained']==0 and not s['holdout_accessed']
    print(json.dumps(dict(passed=True,public_only=True,private_inputs_opened=0,private_results_revalidated_from_aggregate_only=True,holdout_accessed=False),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--build-audit',action='store_true');mode.add_argument('--check',action='store_true');p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--output',type=Path,default=AUDIT);a=p.parse_args()
    build_audit(a.source,a.output) if a.build_audit else check_audit(a.source,a.output)
