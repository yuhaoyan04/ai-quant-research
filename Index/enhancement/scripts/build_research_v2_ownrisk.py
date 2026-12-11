"""Fixed N1-book causal risk feedback, 2020--2024 only; no new account replay."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT as ROOT
from final_reserved_clock import ReferenceBook, Feedback
from build_fast_shape_risk import estimate_fast
from build_shape_risk_scales import mature_scale

NAME='csi1000-research-v2-ownrisk-20261211-v1'
PUB=ROOT/'analysis'/NAME;DATA=ROOT/'data'/NAME
PARENT=ROOT/'analysis/csi1000-research-v2-portfolios-20261211-v1'
PLANS=ROOT/'data'/PARENT.name
PARENT_PIN='aaf3c2a5520a61b1c56087720008c7b60608aa55e1a4b662acce76c819797a0a'
REG_PIN='aa4ace494a868844e66aeec23c29b3ccf1ae18174446c1fe433ec769a1e3b1d0'
RISK=ROOT/'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
RISK_PIN='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'
PANEL=ROOT/'data/causal-adjusted-quotes-20261210-v1'
PANEL_PIN='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
ARM='N1';VARIANT='N1_ownrisk20'
DAILY_TYPES=dict(source_arm='object',label_day='object',label_known_date='object',proxy_available='bool',
    strict_available='bool',z_proxy='float64',raw_forecast_variance='float64',unknown_legs='int64')
WINDOW_TYPES=dict(source_arm='object',source_decision_date='object',label_end='object',label_available_date='object',
    proxy_available='bool',strict_available='bool',forecast_variance='float64',realized_variance_proxy='float64',
    unknown_leg_days='int64',unknown_abs_weight_day_sum='float64')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def put(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def typed_records(rows,schema):
    """Keep warmup empty inputs typed without changing any existing observation."""
    if not rows:return pd.DataFrame({k:pd.Series(dtype=v) for k,v in schema.items()})
    frame=pd.DataFrame(rows)
    for col,dtype in schema.items():
        if col not in frame:raise ValueError('Missing observation column: '+col)
        frame[col]=frame[col].astype(dtype)
    return frame


def estimate_own(windows,daily,calendar,day,risk_date,common_k):
    if not np.isfinite(common_k) or common_k<=0:raise ValueError('Invalid frozen common k')
    slow=mature_scale(typed_records(windows,WINDOW_TYPES),day,risk_date,ARM)
    fast=estimate_fast(typed_records(daily,DAILY_TYPES),calendar,day,risk_date,ARM,20,slow['k'])
    ratio=float(fast['fast_ratio']) if fast['fast_available'] else 1.
    k=max(float(common_k),float(slow['k']),ratio)
    return dict(trade_date=day,risk_date=risk_date,source_arm=ARM,variant=VARIANT,common_k=float(common_k),
      slow_own=float(slow['k']),fast_own20=ratio,effective_k=k,slow_n=slow['n'],fast_n=fast['n'],fast_n_eff=fast['n_eff'],
      slow_warmup=slow['warmup'],fast_available=fast['fast_available'],slow_sum_vr=slow['sumVr'],slow_sum_vf=slow['sumVf'],
      slow_last_label_end=slow['last_label_end'],slow_last_known=slow['last_available_date'],
      fast_last_label_day=fast['last_label_day'],fast_last_known=fast['last_known_date'],
      fast_candidate_label_start=fast['candidate_label_start'],fast_candidate_label_end=fast['candidate_label_end'],
      fast_v_real=fast['v_real'],fast_v_pred=fast['v_pred'],fast_ratio=fast['fast_ratio'],fast_weighted_mean_z=fast['weighted_mean_z'],
      fast_sum_w_squared=fast['sum_w_squared'],slow_windows_with_unknown_legs=slow['training_windows_with_unknown_legs'],
      slow_unknown_abs_weight_day_sum=slow['training_unknown_abs_weight_day_sum'],
      fast_labels_with_unknown_legs=fast['used_labels_with_unknown_legs'])


def raw_variance(ctx,ids,active):
    positions=pd.Index(ctx['ids']).get_indexer(ids)
    if (positions<0).any():raise ValueError('Uncovered source-book risk support')
    a=np.asarray(active,float)
    value=float(np.square(ctx['root'][:,positions]@a).sum()+ctx['d'][positions]@(a*a))
    if not np.isfinite(value) or value<0:raise ValueError('Invalid raw daily forecast')
    return value


def gate(path,pin):
    if not pin or digest(path)!=pin:raise PermissionError('Exact root risk-addendum SHA required')
    a=read(path)
    expected=dict(registry_sha256=REG_PIN,candidate=VARIANT,source_candidate=ARM,
      source_portfolio_manifest_sha256=PARENT_PIN,risk_package=NAME,post2024_access=False)
    for key,value in expected.items():
        if a.get(key)!=value:raise ValueError('Risk addendum mismatch: '+key)
    return a


def prepare(path,pin):
    a=gate(path,pin)
    if PUB.exists() or DATA.exists():raise FileExistsError('Fresh package required')
    PUB.mkdir(parents=True);DATA.mkdir(parents=True)
    helpers=['build_research_v2_ownrisk.py','final_reserved_clock.py','build_fast_shape_risk.py','build_shape_risk_scales.py']
    sources=[ROOT/'scripts'/p for p in helpers]+[ROOT/'tests/test_research_v2_ownrisk.py',Path(path)]
    put(PUB/'protocol.json',dict(addendum=a,addendum_sha256=pin,source_pins={str(p):digest(p) for p in sources},
      parent_manifest_sha256=PARENT_PIN,raw_risk_payload_sha256=RISK_PIN,quote_manifest_sha256=PANEL_PIN,
      source_book='Fixed first-study N1 planned target minus same prior-close benchmark on full stock support, including outside. Cash has zero covariance.',
      daily_clock='Use latest source decision tau strictly before label day d; known=max(next exchange session, adopted quote availability). Both known<decision and label_day<risk_date. No same-day book or future shadow target.',
      slow='NEXT20 sessions fixed weights, sample daily variance ddof1; trailing364 calendar source-decision days; min13 mature windows; prior26; (26+n*sumVr/sumVf)/(26+n), else1.',
      fast='Last252 exchange label days strictly before risk_date; known<decision; original-day age weights exp2(-age/20), finite-weight variance correction; min60 valid labels; raw forecast weighted mean denominator; unavailable contributes1.',
      scale='effective_k=max(frozen_common_k,slow_own,fast_own20), absolute versus raw v5 covariance, no upper clip; no coefficient multiplication by common or slow.',
      unchanged='Alpha, five-session objective, annual risk budgets, beta/industry, cost, quote impact volatility, execution, liquidity, funding, initial1bn and source targets. No account replay here.',
      unknown='Only an absent quote leg has explicit zero valuation proxy with unknown counts/weights; existing invalid return or missing availability stays unavailable. Right-censored records retained. Not a true return or liquidation repair.',
      forward='After scales serialization/hash lock, fixed source NEXT20 windows diagnose raw/common/ownslow/ownfast/effective forecast variance and QLIKE; no gain or strategy search.',
      quote_return_years=list(range(2020,2025)),calendar_years=list(range(2019,2025)),post2024_access=False,models_fitted=0,economic_replays=0))


def no_book_label(day,next_day):
    return dict(source_arm=ARM,source_decision_date='',source_risk_date='',label_day=day,z_proxy=np.nan,
      raw_forecast_variance=np.nan,label_known_date=next_day,proxy_available=False,strict_available=False,unknown_legs=0,
      unknown_abs_weight=0.,unknown_signed_weight=0.,invalid_existing_row_legs=0,missing_availability_legs=0,
      maximum_adopted_quote_available_date='',missing_reason='no_strictly_earlier_source_book')


def final_windows(all_books,complete):
    lookup={r['source_decision_date']:r for r in complete};rows=[]
    for day,book in sorted(all_books.items()):
        obs=book.observations;n=len(obs)
        r=dict(lookup[day]) if day in lookup else dict(source_arm=ARM,source_decision_date=day,source_risk_date=book.risk_date,
          label_start=obs[0]['label_day'] if n else '',label_end=obs[-1]['label_day'] if n else '',label_available_date='',
          forecast_variance=book.vf,realized_variance_proxy=np.nan,proxy_available=False,strict_available=False,
          unknown_leg_days=sum(o['unknown_legs'] for o in obs),unknown_abs_weight_day_sum=sum(o['unknown_abs_weight'] for o in obs))
        r.update(available_sessions=n,invalid_existing_row_leg_days=sum(o['invalid_existing_row_legs'] for o in obs),
          missing_availability_leg_days=sum(o['missing_availability_legs'] for o in obs),right_censored=n<20)
        rows.append(r)
    return pd.DataFrame(rows)


def forward_summary(windows,scales):
    f=windows.merge(scales[['trade_date','common_k','slow_own','fast_own20','effective_k']],left_on='source_decision_date',right_on='trade_date',validate='one_to_one')
    rows=[]
    for period in ['2020-2024','2021-2024']+[str(y) for y in range(2020,2025)]:
        q=f if period=='2020-2024' else f.loc[f.source_decision_date.ge('2021-01-01')] if period=='2021-2024' else f.loc[f.source_decision_date.str.startswith(period)]
        valid=q.loc[q.proxy_available&q.realized_variance_proxy.gt(0)&q.forecast_variance.gt(0)]
        for model,col in [('raw',None),('common','common_k'),('ownslow','slow_own'),('ownfast20','fast_own20'),('effective','effective_k')]:
            prediction=valid.forecast_variance*(valid[col] if col else 1.)
            vr=float(valid.realized_variance_proxy.sum());vf=float(prediction.sum());ratio=valid.realized_variance_proxy/prediction
            rows.append(dict(period=period,model=model,reference_windows=len(q),paired_available_windows=len(valid),unavailable_windows=len(q)-len(valid),
              forecast_sum=vf,realized_sum=vr,forecast_realized_ratio=vf/vr if vr else np.nan,
              mean_normalized_qlike=float((ratio-np.log(ratio)-1).mean()) if len(valid) else np.nan))
    return f,pd.DataFrame(rows)


def build(path,pin):
    gate(path,pin);protocol=read(PUB/'protocol.json');assert protocol['addendum_sha256']==pin
    for p,h in protocol['source_pins'].items():assert digest(p)==h,p
    if list(DATA.iterdir()):raise FileExistsError('Refuse to overwrite an attempt')
    assert digest(PARENT/'manifest.json')==PARENT_PIN and digest(RISK)==RISK_PIN and digest(PANEL/'manifest.json')==PANEL_PIN
    parent=read(PARENT/'manifest.json');assert parent['passed'] and parent['development_only']
    for f,h in parent['files_sha256'].items():assert digest(PARENT/f)==h,f
    summary=read(PARENT/'summary.json');qm=read(PANEL/'manifest.json')
    inputs={str(PARENT/'manifest.json'):PARENT_PIN,str(RISK):RISK_PIN,str(PANEL/'manifest.json'):PANEL_PIN}
    frames=[]
    for year in range(2020,2025):
        rel=f'plans/{ARM}/{year}/data.parquet';p=PLANS/rel
        assert digest(p)==summary['private_parts_sha256'][rel];inputs[str(p)]=digest(p)
        frames.append(pd.read_parquet(p,columns=['trade_date','security_id','target_weight','benchmark_weight','risk_date']))
    books=pd.concat(frames,ignore_index=True).sort_values(['trade_date','security_id']).reset_index(drop=True)
    assert not books.duplicated(['trade_date','security_id']).any() and books.trade_date.between('2020-01-01','2024-12-31').all()
    books['active_weight']=books.target_weight-books.benchmark_weight
    assert np.isfinite(books[['target_weight','benchmark_weight','active_weight']]).all(axis=None)
    with RISK.open('rb') as f:contexts=pickle.load(f)
    calendar=[];quotes={}
    for year in range(2019,2025):
        p=PANEL/f'year={year}/data.parquet';inputs[str(p)]=digest(p)
        assert inputs[str(p)]==next(v['sha256'] for v in qm['years'] if v['year']==year)
        dates=pd.read_parquet(p,columns=['trade_date']).trade_date.drop_duplicates().sort_values()
        assert dates.dt.year.eq(year).all();calendar.extend(dates.dt.strftime('%Y-%m-%d'))
        if year>=2020:
            ids=list(books.loc[books.active_weight.ne(0),'security_id'].unique())
            q=pd.read_parquet(p,columns=['trade_date','security_id','reference_proxy_return','available_date'],filters=[('security_id','in',ids)])
            q.trade_date=q.trade_date.dt.strftime('%Y-%m-%d');q.available_date=q.available_date.dt.strftime('%Y-%m-%d')
            for day,g in q.groupby('trade_date'):quotes[day]=g.set_index('security_id',verify_integrity=True)
    calendar=pd.Index(calendar);assert calendar.is_unique and calendar.is_monotonic_increasing and calendar[-1]=='2024-12-31'
    decisions=pd.read_csv(PARENT/'decisions.csv',float_precision='round_trip',usecols=['trade_date','strategy','effective_k','risk_date'])
    common=decisions.loc[decisions.strategy.eq(ARM)].set_index('trade_date',verify_integrity=True)
    old=decisions.loc[decisions.strategy.eq('hgb_mean_fast20')].set_index('trade_date',verify_integrity=True)
    assert len(common)==257 and np.array_equal(common.effective_k,old.reindex(common.index).effective_k)
    grouped={day:g for day,g in books.groupby('trade_date')};assert set(common.index)==set(grouped)
    put(PUB/'inputs.json',dict(source_pins=inputs,addendum_sha256=pin,parent_manifest_sha256=PARENT_PIN))
    feedback=Feedback(calendar,[],[],[],str(calendar[-1]));all_books={};rows=[]
    for day in calendar[calendar>='2020-01-01']:
        if day in grouped:
            rd=str(calendar[calendar.get_loc(day)-1]);assert common.loc[day,'risk_date']==rd
            rows.append(estimate_own(feedback.windows,feedback.daily,calendar,day,rd,float(common.loc[day,'effective_k'])))
        if not feedback.latest:
            i=calendar.get_loc(day);feedback.daily.append(no_book_label(day,str(calendar[i+1]) if i+1<len(calendar) else ''))
        feedback.close(day,quotes.get(day,pd.DataFrame(columns=['reference_proxy_return','available_date'])))
        if day in grouped:
            g=grouped[day];g=g.loc[g.active_weight.ne(0)];ctx=contexts[day];rd=str(ctx['risk_date'])[:10]
            assert rd==str(calendar[calendar.get_loc(day)-1]) and grouped[day].risk_date.eq(rd).all()
            vf=raw_variance(ctx,g.security_id,g.active_weight.to_numpy())
            book=ReferenceBook(day,ARM,pd.Index(g.security_id),g.active_weight.to_numpy(),vf,rd)
            all_books[day]=book;feedback.add(book)
    scales=pd.DataFrame(rows);assert len(scales)==257 and scales.trade_date.is_unique
    scales.to_csv(PUB/'scales.csv',index=False,mode='x');locked=digest(PUB/'scales.csv')
    windows=final_windows(all_books,feedback.windows);labels=typed_records(feedback.daily,DAILY_TYPES)
    assert len(windows)==257 and len(labels)==1212
    forecasts,qa=forward_summary(windows,scales);qa.to_csv(PUB/'forward_summary.csv',index=False,mode='x')
    books=books.rename(columns={'trade_date':'source_decision_date','risk_date':'source_risk_date'});books['source_arm']=ARM
    books['raw_forecast_variance']=books.source_decision_date.map({d:b.vf for d,b in all_books.items()})
    for name,frame in [('reference_books',books),('daily_labels',labels),('reference_windows',windows),('forward_forecasts',forecasts)]:
        frame.to_parquet(DATA/(name+'.parquet'),index=False,compression='zstd')
    quality=dict(source_decisions=len(all_books),daily_labels=len(labels),unavailable_daily_labels=int((~labels.proxy_available).sum()),
      daily_labels_with_unknown_legs=int(labels.unknown_legs.gt(0).sum()),unknown_abs_weight_day_sum=float(labels.unknown_abs_weight.sum()),
      invalid_existing_row_leg_days=int(labels.invalid_existing_row_legs.sum()),missing_availability_leg_days=int(labels.missing_availability_legs.sum()),
      reference_windows=len(windows),unavailable_reference_windows=int((~windows.proxy_available).sum()),right_censored_reference_windows=int(windows.right_censored.sum()))
    pd.DataFrame([quality]).to_csv(PUB/'quality.csv',index=False,mode='x');assert digest(PUB/'scales.csv')==locked
    put(PUB/'receipt.json',dict(passed=True,source_sha256=digest(Path(__file__)),parent_manifest_sha256=PARENT_PIN,addendum_sha256=pin,
      scales_sha256=locked,decisions=257,post2024_accessed=False,economic_replays=0,models_fitted=0,
      effect='Only absolute raw-covariance multiplier; source-book risk proxy is not a realized-risk hard guarantee',**quality))
    put(PUB/'manifest.json',dict(passed=True,source_sha256=digest(Path(__file__)),parent_manifest_sha256=PARENT_PIN,addendum_sha256=pin,
      scales_sha256=locked,raw_risk_payload_sha256=RISK_PIN,private_files_sha256={p.name:digest(p) for p in DATA.iterdir()},
      private_interfaces={p.stem:dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in DATA.iterdir()},
      files_sha256={p.name:digest(p) for p in PUB.iterdir() if p.is_file()}))
    print('READY '+digest(PUB/'manifest.json'),flush=True)


def check():
    mf=read(PUB/'manifest.json');assert mf['passed'] and mf['source_sha256']==digest(Path(__file__))
    for f,h in mf['files_sha256'].items():assert digest(PUB/f)==h,f
    q=pd.read_csv(PUB/'scales.csv',float_precision='round_trip',keep_default_na=False)
    assert len(q)==257 and q.trade_date.is_unique and q.trade_date.between('2020-01-01','2024-12-31').all()
    expected=q[['common_k','slow_own','fast_own20']].max(axis=1).to_numpy(float)
    np.testing.assert_array_equal(q.effective_k.to_numpy(float),expected)
    for col,comparison in [('slow_last_known',q.trade_date),('fast_last_known',q.trade_date),('slow_last_label_end',q.risk_date),('fast_last_label_day',q.risk_date)]:
        assert ((q[col]=='')|q[col].lt(comparison)).all(),col
    assert q.loc[q.slow_n.lt(13),'slow_own'].eq(1).all()
    assert q.loc[~q.fast_available,'fast_own20'].eq(1).all()
    print('PASS ownrisk public scalar/clock/hash checks; private labels and forecasts require independent audit')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','build','check']:g.add_argument('--'+mode,action='store_true')
    p.add_argument('--addendum',type=Path);p.add_argument('--addendum-sha256');a=p.parse_args()
    if a.check:check()
    elif a.prepare:prepare(a.addendum,a.addendum_sha256)
    else:
        try:build(a.addendum,a.addendum_sha256)
        except BaseException:
            import traceback
            if PUB.exists():
                with (PUB/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
