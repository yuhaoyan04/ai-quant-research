"""Frozen label-free alpha-shape transforms of December 10 scores.

--prepare freezes the protocol before generation; --check is public-only.
--check-private additionally verifies all score transformations from frozen source scores.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
NAME='csi1000-alpha-shapes-20261211-v1'
PUB=ROOT/'analysis'/NAME
OUT=ROOT/'data'/NAME
MODEL_PUB=ROOT/'analysis/csi1000-final-quote-models-20261210-v1'
SOURCE=ROOT/'data/csi1000-final-quote-models-20261210-v1/scores.parquet'
OLD_PUB=ROOT/'analysis/csi1000-causal-alpha-20261210-v1'
OLD=ROOT/'data/csi1000-causal-alpha-20261210-v1/scores.parquet'
MODEL_PIN='2b7a0a31163a0f2cc37eecc17044fc207d673a803ad0d803cf4abe69d7c4a48b'
SOURCE_PIN='1e584a374df81a10683f99247fa0d8fdc4652ae5dcf56552dc928ede768954ad'
ARMS=['ridge_cardinal','hgb_cardinal','old_cubic','hgb_blend_cubic']
ALPHAS=['alpha_'+a for a in ARMS]
SOURCE_COLUMNS=['trade_date','security_id','signal_date','model_fit_date','x_eligible','fallback_reason','date_coverage','date_fallback','legacy_blend','raw_pred_ridge','raw_pred_hgb','score_ridge_rank','score_hgb_rank','score_hgb_old_blend']
PROTOCOL=dict(protocol='csi1000_alpha_shapes_v1',scope='Prespecified label-free score shape ablations; retrospective conditional CSI1000 research, 2020–2024 only',
    source_model_manifest_sha256=MODEL_PIN,source_model_scores_sha256=SOURCE_PIN,
    source_read_columns=SOURCE_COLUMNS,source_old_read_columns=['trade_date','security_id','legacy_blend'],
    arms=ARMS,eligibility='Retain frozen current 1000 benchmark members and original x_eligible without changing sample membership. No future target or trading outcome screens X.',
    eligible_rank='Among finite eligible predictions, average-tie centered rank 2*(rank-1)/(n-1)-1, then subtract its mean. Singleton/constant rank is 0.',
    cardinal='Within eligible members center raw_pred and scale to population SD of the same-date eligible centered rank. This matches eligible rank mean 0 and variance before fallback/full-book scaling. Constant or singleton predictions map to neutral 0.',
    fallback='If eligible coverage < .80 use legacy_blend for the entire date; otherwise replace eligible members only with cardinal values and retain exact original legacy_blend for each ineligible member before full-book centering/scaling.',
    full_book_scale='Subtract full-1000 mean and scale to original legacy_blend population SD (ddof=0). A constant candidate with positive legacy SD uses centered legacy and records degeneracy; zero legacy SD gives all zeros.',
    cubic='Use fixed f(s)=s**3, then full-book centering/scaling. old_cubic starts from legacy_blend; hgb_blend_cubic starts from unscaled score_hgb_old_blend, never the .0025 alpha.',
    cubic_interpretation='Odd cubic preserves source ordering and sign before the final centering; final centering can move the zero crossing. It emphasizes relative tails at fixed overall population SD. No exponent search.',
    reference_controls=['score_ridge_rank','score_hgb_rank','score_hgb_old_blend'],
    controls='Reconstruct all three frozen controls from source raw predictions/eligibility/legacy as an input audit only. No control is refit or changed.',
    already_scaled_alpha_columns=ALPHAS,unscaled_score_columns=['score_'+a for a in ARMS],alpha_multiplier=.0025,
    per_arm_model_clock='source_model_fit_date_{arm}; old_cubic is null and uses_supervised_model_old_cubic=False; other arms retain original model_fit_date. Common source_model_fit_date is source-table provenance, not a claim that old_cubic uses a model.',
    fallback_columns='Common fallback_reason is preserved source eligibility metadata. Per-arm fallback_reason_{arm} applies to that transform; old_cubic is not_applicable.',
    diagnostics='Per date/arm report eligible pre-fallback mean/SD, full-book mean/SD, Pearson and Spearman against frozen rank/source controls, tail quantiles/skew/kurtosis and fixed top-10-percent absolute-score energy. These describe hypotheses; no returns/labels/IC are read.',
    signal_warmup_decisions=0,models_trained=0,labels_read=0,strategies_replayed=0,parameter_search=False,holdout_accessed=False,reserved_partitions_opened=0,
    availability_limitation='Source prior-close quote availability is bounded by next session without 09:15 proof; later disclosed baskets and reconstructed proxy prices retain conditional retrospective status.')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')


def centered_rank(x):
    x=np.asarray(x,dtype=float)
    if not np.isfinite(x).all():raise ValueError('Eligible prediction is nonfinite')
    if len(x)<2 or np.unique(x).size<=1:return np.zeros(len(x))
    z=(2*(pd.Series(x).rank(method='average').to_numpy()-1)/(len(x)-1)-1)
    return z-z.mean()


def full_scale(x,old):
    x=np.asarray(x,dtype=float);old=np.asarray(old,dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(old).all():raise ValueError('Nonfinite full-book score')
    oldsd=old.std(ddof=0);z=x-x.mean();sd=z.std(ddof=0)
    if oldsd==0:return np.zeros(len(x)),False
    if sd==0:return old-old.mean(),True
    return z*(oldsd/sd),False


def cardinal_map(prediction):
    prediction=np.asarray(prediction,dtype=float);rank=centered_rank(prediction)
    if len(prediction)==0:return prediction.copy(),rank
    z=prediction-prediction.mean();sd=z.std(ddof=0)
    if sd==0 or np.unique(prediction).size<=1:return np.zeros(len(z)),rank
    return z*(rank.std(ddof=0)/sd),rank


def cardinal_book(prediction,eligible,old):
    prediction=np.asarray(prediction,dtype=float);eligible=np.asarray(eligible,dtype=bool);old=np.asarray(old,dtype=float)
    mapped,rank=cardinal_map(prediction[eligible]);pre=old.copy();coverage=float(eligible.mean())
    if coverage>=.8:pre[eligible]=mapped
    result,degenerate=full_scale(pre,old)
    return result,dict(eligible_mapped=mapped,eligible_rank=rank,pre_full_book=pre,date_fallback=coverage<.8,degenerate=degenerate)


def rank_book(prediction,eligible,old):
    eligible=np.asarray(eligible,dtype=bool);pre=np.asarray(old,dtype=float).copy()
    if eligible.mean()>=.8:pre[eligible]=centered_rank(np.asarray(prediction)[eligible])
    return full_scale(pre,old)[0]


def cubic_book(source,old):
    return full_scale(np.asarray(source,dtype=float)**3,old)


def correlation(x,y,rank=False):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if len(x)<2:return np.nan
    if rank:x=pd.Series(x).rank().to_numpy();y=pd.Series(y).rank().to_numpy()
    if x.std()==0 or y.std()==0:return np.nan
    return float(np.corrcoef(x,y)[0,1])


def tail_stats(x):
    x=np.asarray(x,dtype=float);sd=x.std(ddof=0);z=(x-x.mean())/sd if sd>0 else np.zeros(len(x));absolute=np.abs(x);top=np.sort(absolute)[-max(1,int(np.ceil(.1*len(x)))):]
    return dict(q01=float(np.quantile(x,.01)),q05=float(np.quantile(x,.05)),q50=float(np.quantile(x,.5)),q95=float(np.quantile(x,.95)),q99=float(np.quantile(x,.99)),abs_q99=float(np.quantile(absolute,.99)),max_abs=float(absolute.max()),skew=float(np.mean(z**3)),excess_kurtosis=float(np.mean(z**4)-3) if sd>0 else 0.,top10_abs_energy=float(np.square(top).sum()/np.square(x).sum()) if np.square(x).sum()>0 else 0.)


def prepare():
    if PUB.exists() or OUT.exists():raise FileExistsError('No overwrite: choose a fresh package')
    PUB.mkdir(parents=True);OUT.mkdir(parents=True);write(PUB/'protocol.json',PROTOCOL)
    print('Protocol frozen '+digest(PUB/'protocol.json'),flush=True)


def load_source():
    assert digest(MODEL_PUB/'manifest.json')==MODEL_PIN and digest(SOURCE)==SOURCE_PIN
    model=json.loads((MODEL_PUB/'manifest.json').read_text());oldmanifest=json.loads((OLD_PUB/'manifest.json').read_text())
    assert not model['holdout_accessed'] and model['source_pins']['old_manifest']==digest(OLD_PUB/'manifest.json')
    assert digest(OLD)==oldmanifest['scores_sha256']==model['source_pins']['old_scores']
    source=pd.read_parquet(SOURCE,columns=SOURCE_COLUMNS).sort_values(['trade_date','security_id']).reset_index(drop=True)
    legacy=pd.read_parquet(OLD,columns=['trade_date','security_id','legacy_blend']).sort_values(['trade_date','security_id']).reset_index(drop=True)
    pd.testing.assert_frame_equal(source[['trade_date','security_id','legacy_blend']],legacy,check_exact=True)
    assert len(source)==257000 and source.groupby('trade_date').size().eq(1000).all() and not source.duplicated(['trade_date','security_id']).any()
    assert source.trade_date.between('2020-01-01','2024-12-31').all() and source.signal_date.lt(source.trade_date).all() and source.model_fit_date.lt(source.trade_date).all()
    assert source.date_coverage.eq(source.groupby('trade_date').x_eligible.transform('mean')).all()
    assert source.date_fallback.eq(source.date_coverage.lt(.8)).all()
    return source,model


def transform(source):
    frames=[];quality=[]
    for day,g in source.groupby('trade_date',sort=True):
        g=g.reset_index(drop=True);old=g.legacy_blend.to_numpy();eligible=g.x_eligible.to_numpy();coverage=float(eligible.mean());n=int(eligible.sum())
        p=g[['trade_date','security_id','signal_date','x_eligible','fallback_reason']].copy()
        p['xeligible']=p.x_eligible;p['source_model_fit_date']=g.model_fit_date;p['date_coverage']=coverage;p['date_fallback']=coverage<.8
        p['legacy_blend']=old;p['source_score_ridge_rank']=g.score_ridge_rank;p['source_score_hgb_rank']=g.score_hgb_rank;p['source_score_hgb_old_blend']=g.score_hgb_old_blend
        controls={name:rank_book(g['raw_pred_'+name],eligible,old) for name in ['ridge','hgb']}
        controls['hgb_old_blend']=full_scale(.5*controls['hgb']+.5*old,old)[0]
        control_errors={name:float(np.max(np.abs(controls[name]-g['score_'+name+( '_rank' if name in ['ridge','hgb'] else '')].to_numpy()))) for name in controls}
        assert max(control_errors.values())<1e-12
        for arm in ARMS:
            if arm.endswith('cardinal'):
                model=arm.split('_')[0];values,meta=cardinal_book(g['raw_pred_'+model],eligible,old)
                base=g['score_'+model+'_rank'].to_numpy();pre=meta['pre_full_book'];mapped=meta['eligible_mapped'];rank=meta['eligible_rank'];degenerate=meta['degenerate']
                before_mean=float(mapped.mean()) if n else 0.;before_sd=float(mapped.std(ddof=0)) if n else 0.;rank_mean=float(rank.mean()) if n else 0.;rank_sd=float(rank.std(ddof=0)) if n else 0.
                assert abs(before_mean-rank_mean)<1e-12 and np.isclose(before_sd,rank_sd,atol=1e-12,rtol=1e-12)
                assert np.array_equal(pre[~eligible],old[~eligible])
                if coverage<.8:assert np.array_equal(pre,old)
                fallback=g.fallback_reason.copy();fallback.loc[eligible]='none'
                if coverage<.8:fallback[:]='date_coverage_below_80pct'
                eligible_order=correlation(mapped,g.loc[eligible,'raw_pred_'+model],rank=True)
                monotonic=np.nan
            else:
                base=old if arm=='old_cubic' else g.score_hgb_old_blend.to_numpy();values,degenerate=cubic_book(base,old)
                before_mean=before_sd=rank_mean=rank_sd=np.nan;eligible_order=np.nan
                order=np.argsort(base,kind='stable');monotonic=bool(np.all(np.diff(values[order])>=0))
                if not degenerate:assert monotonic
                fallback=pd.Series('not_applicable',index=g.index) if arm=='old_cubic' else g.fallback_reason
            uses_model=arm!='old_cubic';p['uses_supervised_model_'+arm]=uses_model
            p['source_model_fit_date_'+arm]=g.model_fit_date if uses_model else None
            p['fallback_reason_'+arm]=fallback;p['score_'+arm]=values;p['alpha_'+arm]=.0025*values
            quality.append(dict(trade_date=day,signal_date=g.signal_date.iat[0],arm=arm,source_model_fit_date=g.model_fit_date.iat[0] if uses_model else '',members=len(g),eligible=n,coverage=coverage,date_fallback=coverage<.8 if arm.endswith('cardinal') else bool(g.date_fallback.iat[0]) if uses_model else False,scale_degenerate=degenerate,legacy_sd=float(old.std(ddof=0)),score_mean=float(values.mean()),score_sd=float(values.std(ddof=0)),eligible_prefull_mean=before_mean,eligible_prefull_sd=before_sd,eligible_rank_mean=rank_mean,eligible_rank_sd=rank_sd,max_abs_change_from_source_control=float(np.max(np.abs(values-base))),mean_abs_change_from_source_control=float(np.mean(np.abs(values-base))),pearson_to_source_control=correlation(values,base),spearman_to_source_control=correlation(values,base,rank=True),eligible_spearman_to_raw=eligible_order,cubic_monotonic=monotonic,max_rank_control_abs_difference=max(control_errors.values()),**tail_stats(values),**{'source_'+k:v for k,v in tail_stats(base).items()}))
        frames.append(p)
    return pd.concat(frames,ignore_index=True),pd.DataFrame(quality)


def summarize(quality):
    output=[]
    for arm,g in quality.groupby('arm',sort=True):
        output.append(dict(arm=arm,decisions=len(g),mean_coverage=float(g.coverage.mean()),minimum_coverage=float(g.coverage.min()),date_fallbacks=int(g.date_fallback.sum()),scale_degenerate_dates=int(g.scale_degenerate.sum()),mean_pearson_to_source_control=float(g.pearson_to_source_control.mean()),mean_spearman_to_source_control=float(g.spearman_to_source_control.mean()),max_abs_change_from_source_control=float(g.max_abs_change_from_source_control.max()),mean_abs_change_from_source_control=float(g.mean_abs_change_from_source_control.mean()),mean_abs_q99=float(g.abs_q99.mean()),mean_max_abs=float(g.max_abs.mean()),mean_excess_kurtosis=float(g.excess_kurtosis.mean()),mean_top10_abs_energy=float(g.top10_abs_energy.mean()),source_mean_top10_abs_energy=float(g.source_top10_abs_energy.mean()),max_rank_control_abs_difference=float(g.max_rank_control_abs_difference.max())))
    return pd.DataFrame(output)


def build():
    assert json.loads((PUB/'protocol.json').read_text())==PROTOCOL
    assert not list(OUT.iterdir()) and sorted(p.name for p in PUB.iterdir())==['protocol.json']
    source,model=load_source();scores,quality=transform(source)
    assert len(scores)==257000 and np.isfinite(scores[ALPHAS]).all(axis=None)
    path=OUT/'scores.parquet';scores.to_parquet(path,index=False,compression='zstd')
    quality.to_csv(PUB/'decision_quality.csv',index=False);summarize(quality).to_csv(PUB/'shape_summary.csv',index=False)
    shutil.copyfile(MODEL_PUB/'manifest.json',PUB/'source_model_manifest.json');shutil.copyfile(OLD_PUB/'manifest.json',PUB/'source_old_manifest.json')
    write(PUB/'summary.json',dict(holdout_accessed=False,rows=len(scores),decisions=257,arms=ARMS,minimum_coverage=float(quality.coverage.min()),mean_coverage=float(quality.coverage.mean()),date_fallbacks=int(quality.loc[quality.date_fallback,'trade_date'].nunique()),maximum_rank_control_difference=float(quality.max_rank_control_abs_difference.max()),models_trained=0,labels_read=0,strategies_replayed=0,alpha_multiplier=.0025,already_scaled_alpha_columns=ALPHAS))
    write(PUB/'manifest.json',dict(protocol=PROTOCOL['protocol'],holdout_accessed=False,formal_trading_admission=False,source_model_manifest_sha256=MODEL_PIN,source_model_scores_sha256=SOURCE_PIN,source_old_manifest_sha256=digest(OLD_PUB/'manifest.json'),source_old_scores_sha256=digest(OLD),basket_source_sha256=model['basket_source_sha256'],scores_sha256=digest(path),already_scaled_alpha_columns=ALPHAS,alpha_multiplier=.0025,code_sha256=digest(Path(__file__)),test_source_sha256=digest(ROOT/'tests/test_alpha_shapes.py'),private_files_sha256={'scores.parquet':digest(path)},files_sha256={p.name:digest(p) for p in sorted(PUB.iterdir()) if p.is_file()}))
    check(PUB);print('READY manifest='+digest(PUB/'manifest.json')+' scores='+digest(path),flush=True)


def check(public):
    m=json.loads((public/'manifest.json').read_text());p=json.loads((public/'protocol.json').read_text())
    assert p==PROTOCOL and m['code_sha256']==digest(Path(__file__))
    for n,h in m['files_sha256'].items():assert digest(public/n)==h,n
    assert m['source_model_manifest_sha256']==MODEL_PIN and m['source_model_scores_sha256']==SOURCE_PIN
    assert digest(public/'source_model_manifest.json')==MODEL_PIN and digest(public/'source_old_manifest.json')==m['source_old_manifest_sha256']
    q=pd.read_csv(public/'decision_quality.csv',keep_default_na=False,na_values=[''],float_precision='round_trip');a=pd.read_csv(public/'shape_summary.csv',float_precision='round_trip')
    assert len(q)==1028 and set(q.arm)==set(ARMS) and q.groupby(['trade_date','arm']).size().eq(1).all()
    assert q.trade_date.between('2020-01-01','2024-12-31').all() and q.signal_date.lt(q.trade_date).all() and q.members.eq(1000).all()
    np.testing.assert_allclose(q.coverage,q.eligible/q.members,rtol=1e-14)
    np.testing.assert_allclose(q.score_sd,q.legacy_sd,rtol=1e-12,atol=1e-15);assert q.score_mean.abs().max()<1e-12
    c=q.loc[q.arm.str.endswith('cardinal')];assert c.date_fallback.eq(c.coverage.lt(.8)).all()
    np.testing.assert_allclose(c.eligible_prefull_mean,c.eligible_rank_mean,rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(c.eligible_prefull_sd,c.eligible_rank_sd,rtol=1e-12,atol=1e-12)
    cube=q.loc[q.arm.str.endswith('cubic') & ~q.scale_degenerate];assert cube.cubic_monotonic.eq(True).all()
    assert cube.spearman_to_source_control.ge(1-1e-12).all()
    assert q.max_rank_control_abs_difference.max()<1e-12
    assert q.loc[q.arm.eq('old_cubic'),'source_model_fit_date'].isna().all()
    assert q.loc[~q.arm.eq('old_cubic'),'source_model_fit_date'].lt(q.loc[~q.arm.eq('old_cubic'),'trade_date']).all()
    pd.testing.assert_frame_equal(a,summarize(q),check_exact=False,rtol=1e-12,atol=1e-14)
    s=json.loads((public/'summary.json').read_text());assert s['rows']==257000 and s['decisions']==257 and s['labels_read']==s['models_trained']==s['strategies_replayed']==0
    assert s['minimum_coverage']==q.coverage.min() and np.isclose(s['mean_coverage'],q.coverage.mean())
    assert m['already_scaled_alpha_columns']==ALPHAS and m['scores_sha256']==m['private_files_sha256']['scores.parquet']
    print(json.dumps(dict(passed=True,mode='public quality/scale/moment/monotonicity aggregate check',private_inputs_opened=0,raw_scores_recomputed=False,labels_read=0,holdout_accessed=False),indent=2),flush=True)


def check_private():
    m=json.loads((PUB/'manifest.json').read_text());assert digest(OUT/'scores.parquet')==m['scores_sha256']
    source,_=load_source();expected,_=transform(source);actual=pd.read_parquet(OUT/'scores.parquet')
    pd.testing.assert_frame_equal(actual,expected,check_exact=True)
    print('PASS private exact score reconstruction; no features/models/labels loaded',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--check',action='store_true');mode.add_argument('--check-private',action='store_true');p.add_argument('--output',type=Path,default=PUB);a=p.parse_args()
    if a.prepare:prepare()
    elif a.run:build()
    elif a.check_private:check_private()
    else:check(a.output)
