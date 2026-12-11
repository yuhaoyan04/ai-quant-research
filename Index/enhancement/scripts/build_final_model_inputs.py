"""Append the two precommitted annual HGB fits; never evaluate strategy outcomes."""
import argparse
import gc
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from index_paths import ENHANCEMENT as ROOT
import build_final_quote_supervised_features as ft
import build_final_quote_models as md
import build_alpha_shapes as shape
from study_adjusted_weekly import features
from study_causal_alpha import rank

NAME='csi1000-final-model-inputs-20261211-v1'
PUBLIC=ROOT/'analysis'/NAME
PRIVATE=ROOT/'data'/NAME
FREEZE=ROOT/'analysis/csi1000-final-freeze-20261211-v1/protocol.json'
FREEZE_PIN='a7f3dcec4849a8726a3d332f1e900437687cfa8655722a330205926af27871ed'
CALENDAR_ADDENDUM=FREEZE.parent/'calendar-addendum.json'
CALENDAR_PIN='fbc11930250a3e809ffca5548e19bda97c9f33df18f1038d683da63900fbb537'
PANEL=ROOT/'data/csi1000-final-quote-inputs-20261211-v1'
BASKET=ROOT/'data/csi1000-final-baseline-inputs-20261211-v1/weekly_benchmark.parquet'
OLD_FEATURE=ROOT/'data/final-quote-supervised-features-20261210-v1'
OLD_SHAPES=ROOT/'data/csi1000-alpha-shapes-20261211-v1/scores.parquet'
CUTOFF='2026-11-25'


def prepare():
    if PUBLIC.exists() or PRIVATE.exists():raise FileExistsError('Fresh immutable destinations required')
    assert ft.digest(FREEZE)==FREEZE_PIN
    assert ft.digest(CALENDAR_ADDENDUM)==CALENDAR_PIN
    assert json.loads(FREEZE.read_text())['models']['parameters']==md.HGB
    PUBLIC.mkdir(parents=True);PRIVATE.mkdir(parents=True)
    sources=[Path(__file__),Path(ft.__file__),Path(md.__file__),Path(shape.__file__),
             ROOT/'scripts/study_adjusted_weekly.py',ROOT/'scripts/study_causal_alpha.py',
             ROOT/'tests/test_final_input_continuation.py',ROOT/'scripts/check_final_input_packages.py',FREEZE.parent/'authorization.json',CALENDAR_ADDENDUM]
    ft.write(PUBLIC/'protocol.json',dict(final_protocol_sha256=FREEZE_PIN,calendar_addendum_sha256=CALENDAR_PIN,cutoff=CUTOFF,
      source_pins={str(p):ft.digest(p) for p in sources},hgb_parameters=md.HGB,
      old_feature_parts='Byte copies, unchanged; newly matured late2024 labels in separate overlay',
      fitting='Only HGB2025/2026, preceding four years, strict label_known<Jan1, equal date weights',
      alpha='Original cardinal and HGB rank-blend-cubic, .0025 each; mean=.5*(A+B)',
      outcomes='No strategy replay or IC computation',holdout_authorized=True))


def calendar_and_pins():
    proto=json.loads((PUBLIC/'protocol.json').read_text())
    for p,h in proto['source_pins'].items():assert ft.digest(Path(p))==h
    assert ft.digest(FREEZE)==FREEZE_PIN
    paths={y:PANEL/f'year={y}/data.parquet' for y in range(2023,2027)}
    pm=ROOT/'analysis/csi1000-final-quote-inputs-20261211-v1/manifest.json'
    bm=ROOT/'analysis/csi1000-final-baseline-inputs-20261211-v1/manifest.json'
    assert pm.exists() and bm.exists()
    qm=json.loads(pm.read_text());bmf=json.loads(bm.read_text())
    assert qm['passed'] and bmf['passed']
    assert qm['authorization_protocol_sha256']==bmf['authorization_protocol_sha256']==FREEZE_PIN
    assert ft.digest(PANEL/'manifest.json')==qm['private_panel_manifest_sha256']
    receipts={r['year']:r['sha256'] for r in qm['years']}
    for y,p in paths.items():assert ft.digest(p)==receipts[y]
    assert ft.digest(BASKET)==bmf['private_interfaces']['weekly_benchmark']['sha256']
    # Upstream immutable manifests bind the source files before their first read.
    pins={str(p):ft.digest(p) for p in [pm,bm,BASKET,OLD_SHAPES,*paths.values()]}
    oldfm=json.loads((ft.PUB/'manifest.json').read_text())
    assert ft.digest(ft.PUB/'manifest.json')==md.FEATURE_PIN
    assert ft.digest(md.PUBLIC/'manifest.json')=='2b7a0a31163a0f2cc37eecc17044fc207d673a803ad0d803cf4abe69d7c4a48b'
    assert ft.digest(ROOT/'analysis/csi1000-alpha-shapes-20261211-v1/manifest.json')=='e0dc39277e5d89b0ed1b06ba06b9eded57a1090a04af059e14ddff1b7a662d12'
    assert ft.digest(OLD_SHAPES)=='ee9bfa0d3a62a845e3978e3acaf0b7cd546a48ec75cc167b3d3b30988fb8a0e4'
    for rel,h in oldfm['private_files_sha256'].items():assert ft.digest(OLD_FEATURE/rel)==h
    pins[str(ft.PUB/'manifest.json')]=ft.digest(ft.PUB/'manifest.json')
    pins[str(md.PUBLIC/'manifest.json')]=ft.digest(md.PUBLIC/'manifest.json')
    dates=[]
    for p in paths.values():dates.extend(pc.unique(pq.ParquetFile(p).read(columns=['trade_date'])['trade_date']).to_pylist())
    calendar=pd.DatetimeIndex(sorted(set(dates)))
    assert calendar.max()==pd.Timestamp(CUTOFF)
    basket=pd.read_parquet(BASKET);basket.trade_date=basket.trade_date.astype(str)
    test=basket.loc[basket.trade_date.ge('2025-01-01')]
    assert len(test)==98000 and test.trade_date.nunique()==98
    ft.write(PUBLIC/'inputs.json',dict(final_protocol_sha256=FREEZE_PIN,source_pins=pins,
      upstream_manifests={str(pm):json.loads(pm.read_text()),str(bm):json.loads(bm.read_text())}))
    return paths,calendar,basket,pins


def matured_training_view(frame,overlay):
    """Only explicitly matured labels change; features/eligibility stay frozen."""
    keys=['trade_date','security_id'];qi=frame.set_index(keys).copy();oi=overlay.set_index(keys)
    common=qi.index.intersection(oi.index)
    for col in ['label_known','label_exit','target']:qi.loc[common,col]=oi.loc[common,col]
    return qi.reset_index()


def calculate_window(paths,calendar,entry,anchors,pred):
    index=calendar[max(0,calendar.get_loc(entry[0])-253):calendar.get_loc(entry[-1])+7]
    tab=pa.concat_tables([pq.ParquetFile(paths[int(y)]).read(columns=ft.FIELDS) for y in np.unique(index.year)])
    tab=tab.filter(pc.and_(pc.greater_equal(tab['trade_date'],index[0].to_pydatetime()),
                          pc.less_equal(tab['trade_date'],index[-1].to_pydatetime())))
    ids=pd.Index(sorted(pc.unique(tab['security_id']).to_pylist()));tab=tab.sort_by([('security_id','ascending')])
    counts=pc.value_counts(tab['security_id']);byid=dict(zip(counts.field('values').to_pylist(),counts.field('counts').to_pylist()))
    ends=np.r_[0,np.cumsum([byid[k] for k in ids])];batches=[]
    for start in range(0,len(ids),128):
        stop=min(start+128,len(ids));batches.append(ft.calculate(tab.slice(int(ends[start]),int(ends[stop]-ends[start])),index,ids[start:stop],entry,anchors,pred))
    frame,_=ft.rank_and_label(pd.concat(batches,ignore_index=True))
    return frame.sort_values(['trade_date','security_id'],ignore_index=True)


def legacy_scores(paths,calendar,basket):
    ids=pd.Index(sorted(basket.security_id.unique()));parts=[]
    columns=['trade_date','available_date','security_id','adjustment_segment','adjusted_mark_close','reference_proxy_return']
    for p in paths.values():parts.append(pd.read_parquet(p,columns=columns,filters=[('security_id','in',list(ids))]))
    q=pd.concat(parts,ignore_index=True)
    def grid(k):return q.pivot(index='trade_date',columns='security_id',values=k).reindex(index=calendar,columns=ids)
    following=pd.Series(calendar[1:].append(pd.DatetimeIndex([pd.NaT])),index=calendar)
    gate=grid('available_date').le(following,axis=0)
    raw=features(grid('adjusted_mark_close').where(gate),grid('adjustment_segment').where(gate),grid('reference_proxy_return').where(gate),grid('reference_proxy_return').where(gate))
    frames=[]
    for day,g in basket.groupby('trade_date',sort=True):
        if day<'2025-01-01':continue
        stamp=calendar[calendar.get_loc(day)-1];members=pd.Index(sorted(g.security_id))
        legs=pd.DataFrame({k:rank(raw[s].loc[stamp,members]) for k,s in [('rank_momentum','momentum'),('rank_reversal','reversal'),('rank_lowvol','lowvol')]})
        legs['legacy_blend']=legs.fillna(0).mean(axis=1)
        legs['trade_date']=day;legs['signal_date']=str(stamp.date());legs['security_id']=legs.index
        frames.append(legs.reset_index(drop=True))
    return pd.concat(frames,ignore_index=True)


def build():
    paths,calendar,basket,pins=calendar_and_pins()
    assert not list(PRIVATE.iterdir())
    featdir=PRIVATE/'features';featdir.mkdir()
    # Preserve every original partition and model byte; no legacy-year refitting.
    for year in range(2016,2025):
        dest=featdir/f'year={year}/part.parquet';dest.parent.mkdir();shutil.copyfile(OLD_FEATURE/f'year={year}/part.parquet',dest)
        assert ft.digest(dest)==ft.digest(OLD_FEATURE/f'year={year}/part.parquet')
    (PRIVATE/'models').mkdir()
    for p in (md.PRIVATE/'models').glob('*.joblib'):shutil.copyfile(p,PRIVATE/'models'/p.name)
    anchors=set(calendar[~calendar.to_period('W-SUN').duplicated()]);pred=set(pd.to_datetime(basket.trade_date.unique()))
    old=pd.read_parquet(featdir/'year=2024/part.parquet')
    tail=old.loc[old.label_reason.eq('right_censored')&old.is_train_anchor]
    overlay=calculate_window(paths,calendar,pd.DatetimeIndex(sorted(pd.to_datetime(tail.trade_date.unique()))),anchors,pred)
    keys=['trade_date','security_id'];checkcols=['feature_date','x_eligible','feature_valid_mask',*ft.COLS]
    a=tail.set_index(keys).sort_index();b=overlay.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(a[checkcols],b.reindex(a.index)[checkcols],check_exact=True)
    overlay=overlay.loc[overlay.set_index(keys).index.isin(a.index)].reset_index(drop=True)
    overlay.to_parquet(PRIVATE/'matured_2024_labels.parquet',index=False,compression='zstd')
    quality=[]
    for year in [2025,2026]:
        entry=pd.DatetimeIndex(sorted(t for t in anchors|pred if t.year==year))
        frame=calculate_window(paths,calendar,entry,anchors,pred)
        out=featdir/f'year={year}/part.parquet';out.parent.mkdir();frame.to_parquet(out,index=False,compression='zstd')
        for day,g in frame.groupby('trade_date'):quality.append(dict(trade_date=day,rows=len(g),eligible=int(g.x_eligible.sum()),labels=int(g.open5d.notna().sum()),train_targets=int(g.target.notna().sum())))
        print('FEATURES',year,len(frame),flush=True);del frame;gc.collect()
    pd.DataFrame(quality).to_csv(PUBLIC/'feature_quality.csv',index=False)
    legacy=legacy_scores(paths,calendar,basket);legacy.to_parquet(PRIVATE/'legacy_scores.parquet',index=False)
    fits=[];weights_audit=[];parts=[];coverage=[]
    traincols=['trade_date','feature_date','security_id','is_train_anchor','x_eligible','label_known','label_exit','target',*ft.COLS]
    for year in [2025,2026]:
        cutoff=f'{year}-01-01';q=pd.concat([pd.read_parquet(featdir/f'year={y}/part.parquet',columns=traincols) for y in range(year-4,year)],ignore_index=True)
        # Update training-only tail labels through an explicit separate overlay.
        q=matured_training_view(q,overlay);sample=q.loc[md.training_mask(q,cutoff)].reset_index(drop=True);del q;gc.collect()
        assert sample.label_known.lt(cutoff).all() and np.isfinite(sample[ft.COLS]).all(axis=None)
        weights=md.date_weights(sample.trade_date);model=HistGradientBoostingRegressor(**md.HGB)
        with threadpool_limits(limits=2):model.fit(sample[ft.COLS].to_numpy(float),sample.target.to_numpy(float),sample_weight=weights)
        modelpath=PRIVATE/'models'/f'hgb-{year}.joblib';joblib.dump(model,modelpath,compress=3)
        fits.append(dict(fit_date=cutoff,first_trade=sample.trade_date.min(),last_trade=sample.trade_date.max(),label_known_max=sample.label_known.max(),label_exit_max=sample.label_exit.max(),rows=len(sample),dates=sample.trade_date.nunique(),model_sha256=ft.digest(modelpath)))
        sw=sample[['trade_date']].assign(sample_weight=weights)
        for day,g in sw.groupby('trade_date'):weights_audit.append(dict(fit_date=cutoff,trade_date=day,rows=len(g),weight_sum=float(g.sample_weight.sum())))
        del sample,weights,sw;gc.collect()
        f=pd.read_parquet(featdir/f'year={year}/part.parquet',columns=['trade_date','feature_date','security_id','x_eligible','x_reason',*ft.COLS],filters=[('is_prediction_decision','=',True)])
        f=f.rename(columns={'feature_date':'feature_signal_date'})
        p=legacy.loc[legacy.trade_date.str.startswith(str(year))].merge(f,on=keys,how='left',validate='one_to_one')
        p['x_eligible']=p.x_eligible.fillna(False).astype(bool);p['x_reason']=p.x_reason.fillna('missing_feature_row')
        good=p.x_eligible.to_numpy();p['raw_pred_hgb']=np.nan
        with threadpool_limits(limits=2):p.loc[good,'raw_pred_hgb']=model.predict(p.loc[good,ft.COLS].to_numpy(float))
        p['model_fit_date']=cutoff;p['source_model_fit_date']=cutoff;p['date_coverage']=p.groupby('trade_date').x_eligible.transform('mean')
        p['date_fallback']=p.date_coverage.lt(.8);p['xeligible']=p.x_eligible
        p['fallback_reason']=np.where(p.x_eligible,'none',p.x_reason);p.loc[p.date_coverage.lt(.8),'fallback_reason']='date_coverage_below_80pct'
        for day,index in p.groupby('trade_date').groups.items():
            g=p.loc[index];old=g.legacy_blend.to_numpy();rankscore,blend,_=md.transform_predictions(g.raw_pred_hgb,g.x_eligible,old)
            p.loc[index,'source_score_hgb_rank']=rankscore;p.loc[index,'source_score_hgb_old_blend']=blend
            cardinal,_=shape.cardinal_book(g.raw_pred_hgb,g.x_eligible,old);cubic,_=shape.cubic_book(blend,old)
            for arm,score in [('hgb_cardinal',cardinal),('hgb_blend_cubic',cubic)]:
                p.loc[index,'score_'+arm]=score;p.loc[index,'alpha_'+arm]=.0025*score
                p.loc[index,'source_model_fit_date_'+arm]=cutoff;p.loc[index,'fallback_reason_'+arm]=g.fallback_reason
                p.loc[index,'uses_supervised_model_'+arm]=True
            coverage.append(dict(trade_date=day,signal_date=g.signal_date.iat[0],model_fit_date=cutoff,rows=len(g),eligible=int(g.x_eligible.sum()),coverage=float(g.x_eligible.mean()),date_fallback=bool(g.x_eligible.mean()<.8)))
        p['alpha_mean']=.5*(p.alpha_hgb_cardinal+p.alpha_hgb_blend_cubic)
        p=p.drop(columns=ft.COLS+['feature_signal_date']);p=p.sort_values(keys).reset_index(drop=True)
        p.to_parquet(PRIVATE/f'scores_{year}.parquet',index=False,compression='zstd');parts.append(p)
        print('FIT_AND_SCORES',year,len(p),flush=True)
    previous=pd.read_parquet(OLD_SHAPES);combined=pd.concat([previous,*parts],ignore_index=True).sort_values(keys).reset_index(drop=True)
    combined['alpha_mean']=.5*(combined.alpha_hgb_cardinal+combined.alpha_hgb_blend_cubic)
    pd.testing.assert_frame_equal(combined.loc[combined.trade_date.lt('2025-01-01'),previous.columns].reset_index(drop=True),previous.sort_values(keys).reset_index(drop=True),check_exact=True,check_dtype=False)
    assert len(combined)==355000 and not combined.duplicated(keys).any()
    combined.to_parquet(PRIVATE/'scores.parquet',index=False,compression='zstd')
    pd.DataFrame(fits).to_csv(PUBLIC/'fit_clock.csv',index=False);pd.DataFrame(weights_audit).to_csv(PUBLIC/'training_weights.csv',index=False);pd.DataFrame(coverage).to_csv(PUBLIC/'coverage.csv',index=False)
    receipt=dict(passed=True,old_scores_exact_rows=len(previous),old_feature_parts_byte_exact=9,old_models_refitted=0,new_hgb_fits=2,new_prediction_rows=98000,no_strategy_returns_computed=True,no_IC_computed=True,final_protocol_sha256=FREEZE_PIN)
    ft.write(PUBLIC/'receipt.json',receipt)
    ft.write(PUBLIC/'manifest.json',dict(**receipt,scores_sha256=ft.digest(PRIVATE/'scores.parquet'),basket_source_sha256=ft.digest(BASKET),already_scaled_alpha_columns=['alpha_hgb_cardinal','alpha_hgb_blend_cubic','alpha_mean'],source_pins=pins,private_files_sha256={str(p.relative_to(PRIVATE)):ft.digest(p) for p in sorted(PRIVATE.rglob('*')) if p.is_file()},files_sha256={p.name:ft.digest(p) for p in sorted(PUBLIC.iterdir()) if p.is_file()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    else:build()
