"""Independent daily-book feedback and funded-account audit for frozen fast risk scales."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from audit_shape_risk_scaling import calendar_returns,risk_inputs
from audit_oldsignal_refinement import holdings
from audit_supervised_quote_study import ANALYSIS,DATA,decision_market,put,read_json
from audit_weekly_subsets_independent import digest,near

SCALE='csi1000-fast-shape-risk-scales-20261211-v1'
SLOW='csi1000-shape-risk-scales-20261211-v1'
RAW='csi1000-alpha-shape-portfolios-20261211-v1'
PARENT='csi1000-shape-risk-portfolios-20261211-v1'
STUDY='csi1000-fast-risk-portfolios-20261211-v1'
OUT=ANALYSIS/'csi1000-fast-risk-independent-audit-20261211-v1'
ARMS=['hgb_cardinal','hgb_blend_cubic']
NEW={f'{arm}_fast{hl}':(arm,hl) for arm in ARMS for hl in [20,60]}
CTRL=['raw_old_guarded','passive_weekly',*(s+'_risk_scaled' for s in ARMS)]
KEYS=['trade_date','security_id']
RAW_PIN='444b7e0abc411b93eb596b20eee35a7cab4abad015a92fce4aec29074cbb2f77'
SLOW_PIN='a4d0ad2d8f1613988b73229d3780392d8b6d5de4c19d4180e9ea58c68fa26efd'
PARENT_PIN='439485e777543e0520b11dad708ff1b56c333b6b74b27fe6b54a2d9d0eb21264'


def rebuild_labels(reference_path=None):
    assert digest(ANALYSIS/RAW/'manifest.json')==RAW_PIN
    pins=read_json(ANALYSIS/RAW/'summary.json')['private_parts_sha256']
    cal,ret,receipts,traded=calendar_returns()
    risk=risk_inputs();records=[]
    for arm in ARMS:
        books={}
        for year in range(2020,2025):
            file=f'plans/{arm}/{year}/data.parquet';path=DATA/RAW/file
            assert digest(path)==pins[file]
            book=pq.ParquetFile(path).read(columns=KEYS+['target_weight','benchmark_weight']).to_pandas()
            if reference_path is not None:
                copied=pd.read_parquet(reference_path,filters=[('source_arm','=',arm),('source_decision_date','>=',str(year)),('source_decision_date','<',str(year+1))]).rename(columns={'source_decision_date':'trade_date'})
                original=book.sort_values(KEYS).reset_index(drop=True)
                copied=copied.sort_values(KEYS).reset_index(drop=True)
                pd.testing.assert_frame_equal(original,copied[original.columns],check_exact=True)
                assert np.array_equal(copied.active_weight,original.target_weight-original.benchmark_weight)
            for day,g in book.groupby('trade_date'):
                g=g.loc[g.target_weight.ne(g.benchmark_weight)]
                ids=g.security_id
                w=g.target_weight.to_numpy()-g.benchmark_weight.to_numpy()
                rr=risk[day];s=rr['ids'].get_indexer(ids);assert min(s)>=0
                ff=rr['root'][:,s]@w;forecast=ff@ff+(w*w)@rr['d'][s]
                cols=ret.columns.get_indexer(ids);assert min(cols)>=0
                books[pd.Timestamp(day)]=(cols,w,forecast)
        dates=pd.DatetimeIndex(sorted(books));assert len(dates)==257
        for i,dt in enumerate(cal):
            if dt<dates[0]:continue
            j=dates.searchsorted(dt,side='left')-1
            if j<0:continue
            origin=dates[j];assert origin<dt and (j+1==len(dates) or dt<=dates[j+1])
            cols,w,vf=books[origin]
            values=ret.to_numpy()[i,cols];av=receipts.to_numpy()[i,cols]
            absent=np.isnan(av)
            assert not np.any((~absent)&(~np.isfinite(values)|(values<=-1))) and not np.any(av[~absent]<=0)
            z=np.where(absent,0.,values)@w
            known=''
            if i+1<len(cal):
                maxreceipt=np.datetime64('1970-01-01')+np.timedelta64(int(max(av[~absent])),'D')
                known=max(pd.Timestamp(maxreceipt),cal[i+1]).date().isoformat()
            records.append(dict(source_arm=arm,book_date=origin.date().isoformat(),book_risk_date=risk[origin.date().isoformat()]['risk_date'],label_day=dt.date().isoformat(),
                known=known,z=float(z),vf=float(vf),nonzero_legs=len(w),absent_legs=int(absent.sum()),
                unknown_abs=float(np.abs(w[absent]).sum()),unknown_signed=float(w[absent].sum()),gross=float(np.abs(w).sum()),
                observed_trade=int(traded.to_numpy()[i,cols].sum())))
    path=DATA/'causal-adjusted-quotes-20261210-v1/year=2019/data.parquet'
    earlier=pq.ParquetFile(path).read(columns=['trade_date']).to_pandas().trade_date.drop_duplicates()
    full=pd.DatetimeIndex(sorted(set(cal)|set(earlier)))
    return full,pd.DataFrame(records)


def weighted(labels,riskpos,cal_index,hl):
    pos=np.array([cal_index[d] for d in labels.label_day],dtype=int)
    age=riskpos-1-pos
    assert np.all((age>=0)&(age<252))
    weights=2.**(-age/hl);weights/=weights.sum()
    z=labels.z.to_numpy();mean=float(weights@z);squares=float(weights@weights)
    vr=float(weights@(z-mean)**2/(1-squares)) if len(z)>1 else np.nan
    vf=float(weights@labels.vf)
    return dict(mean=mean,ss=squares,n_eff=1/squares,vr=vr,vf=vf,ratio=vr/vf)


def scalar_inputs():
    return pd.read_csv(ANALYSIS/SCALE/'scales.csv',keep_default_na=False,float_precision='round_trip').set_index(['trade_date','source_arm','half_life'],verify_integrity=True)


def verify_scales():
    pub=ANALYSIS/SCALE;manifest=read_json(pub/'manifest.json')
    for name,h in manifest['files_sha256'].items():assert digest(pub/name)==h
    for name,h in manifest['private_files_sha256'].items():assert digest(DATA/SCALE/name)==h
    assert manifest['original_builtin_check_failed'] and manifest['numerical_payload_accepted_by_independent_check']
    checks=[('checker_sha256','check_fast_shape_risk_v2.py'),('original_checker_sha256','check_fast_shape_risk.py'),('sealer_sha256','seal_fast_shape_risk.py')]
    for key,file in checks:assert digest(Path(__file__).with_name(file))==manifest[key]
    assert digest(pub/'scales.csv')==manifest['scales_sha256']
    assert digest(ANALYSIS/SLOW/'manifest.json')==SLOW_PIN
    slow=pd.read_csv(ANALYSIS/SLOW/'risk_scale.csv').set_index(['trade_date','source_arm'],verify_integrity=True)
    windows=pd.read_csv(ANALYSIS/SLOW/'reference_windows.csv').set_index(['source_decision_date','source_arm'],verify_integrity=True)
    cal,source=rebuild_labels(DATA/SCALE/'reference_books.parquet');ordinals={d.date().isoformat():i for i,d in enumerate(cal)}
    original=pd.read_csv(pub/'source_daily_proxy.csv',keep_default_na=False,float_precision='round_trip')
    labels=source.set_index(['source_arm','label_day']).sort_index()
    observed=original.set_index(['source_arm','label_day']).sort_index()
    no_prior=observed.loc[observed.source_decision_date.eq('')]
    assert len(no_prior)==2 and no_prior.missing_reason.eq('no_strictly_earlier_source_book').all() and not no_prior.proxy_available.any()
    observed=observed.loc[observed.source_decision_date.ne('')]
    assert labels.index.equals(observed.index)
    for a,b in [('book_date','source_decision_date'),('book_risk_date','source_risk_date'),('known','label_known_date')]:
        assert np.array_equal(labels[a],observed[b]),b
    errors={}
    for a,b in [('vf','raw_forecast_variance'),('z','z_proxy'),('absent_legs','unknown_legs'),('unknown_abs','unknown_abs_weight'),('unknown_signed','unknown_signed_weight'),('gross','active_abs_weight'),('nonzero_legs','nonzero_legs'),('observed_trade','observed_trade_legs')]:
        diff=(labels[a]-pd.to_numeric(observed[b])).abs();errors[b]=float(diff.max())
        assert diff.max()<1e-13
    near(1-labels.unknown_abs/labels.gross,pd.to_numeric(observed.observed_abs_exposure_coverage),'economic exposure coverage',1e-14)
    assert np.array_equal(labels.known.ne('')&labels.known.le('2024-12-31'),observed.proxy_available)
    assert np.array_equal(observed.proxy_available & labels.absent_legs.eq(0),observed.strict_available)
    scalars=scalar_inputs();assert len(scalars)==1028
    forecast={};max_k=0.;by_arm={}
    for (day,arm,hl),r in scalars.iterrows():
        t=ordinals[r.risk_date];low=cal[max(0,t-252)].date().isoformat()
        own=labels.loc[arm].reset_index()
        eligible=own.loc[own.label_day.ge(low)&own.label_day.lt(r.risk_date)&own.known.ne('')&own.known.lt(day)]
        n=len(eligible);assert n==r.n and 0<=n<=252
        assert (not n and r.last_label_day=='') or eligible.label_day.max()==r.last_label_day
        assert (not n and r.last_known_date=='') or eligible.known.max()==r.last_known_date
        sk=slow.loc[(day,arm),'k'];near(sk,r.slow_k,'slow k')
        k=sk
        assert low==r.candidate_label_start and cal[t-1].date().isoformat()==r.candidate_label_end
        assert r.first_used_label_day==(eligible.label_day.min() if n else '')
        assert int(eligible.absent_legs.gt(0).sum())==r.used_labels_with_unknown_legs
        if n:
            w=weighted(eligible,t,ordinals,hl)
            for a,b in [('n_eff','n_eff'),('vr','v_real'),('vf','v_pred'),('mean','weighted_mean_z'),('ss','sum_w_squared')]:
                if np.isfinite(w[a]):near(w[a],float(r[b]),b,1e-12)
                else:assert r[b]==''
            if n>=60:
                near(w['ratio'],float(r.fast_ratio),'mature ratio',1e-12)
                k=max(sk,w['ratio'])
        if n<60:assert r.fast_ratio==''
        assert r.floor_active==(n<60 or w['ratio']<=sk)
        # Recompute a boundary-case estimate using only source records received strictly before the decision.
        if n>=60 and (day.endswith('-01') or n==60):
            available_prefix=own.loc[own.known.ne('') & own.known.lt(day)].copy()
            past=available_prefix.loc[available_prefix.label_day.between(low,cal[t-1].date().isoformat())]
            near(weighted(past,t,ordinals,hl)['ratio'],w['ratio'],'prefix ratio')

        assert bool(r.fast_available)==(n>=60) and bool(r.warmup)==(n<60)
        assert abs(k-r.effective_k)<1e-10 and k>=sk
        max_k=max(max_k,float(abs(k-r.effective_k)))
        forecast[(day,arm,hl)]=k
    for (arm,hl),g in scalars.reset_index().groupby(['source_arm','half_life']):
        by_arm[f'{arm}_fast{hl}']=dict(decisions=len(g),unavailable=int((~g.fast_available).sum()),
             first_fast_date=g.loc[g.fast_available,'trade_date'].min(),over_slow=int(g.effective_k.gt(g.slow_k).sum()),
             minimum_effective_k=float(g.effective_k.min()),maximum_effective_k=float(g.effective_k.max()))
    forward_audit(pub,windows,slow,forecast)
    put(OUT/'scales.json',dict(passed=True,verified_scalar_rows=len(scalars),daily_proxy_rows=len(labels),by_variant=by_arm,
         no_preceding_source_book_rows=len(no_prior),censored_rows=int(labels.known.eq('').sum()),
         adopted_availability_after_next_session_rows=int((observed.label_known_date>observed.calendar_next_known).sum()),
         eligible_proxy_rows=int(observed.proxy_available.sum()),strict_observed_rows=int(observed.strict_available.sum()),
         daily_absent_row_carry_rows=int(labels.absent_legs.gt(0).sum()),
         maximum_unknown_absolute_active_weight=float(labels.unknown_abs.max()),
         max_daily_errors=errors,max_effective_k_error=max_k,forward_summary_cells=56,source_manifest_sha256=digest(pub/'manifest.json'),
         slow_source_manifest_sha256=SLOW_PIN,unscaled_book_manifest_sha256=RAW_PIN,holdout_accessed=False,
         limitations='Absent source observations carry the valuation proxy; the economic return remains unknown. Overlapping forward and rolling outcomes are dependent.'))


def forward_audit(pub,windows,slow,forecast):
    f=pd.read_csv(pub/'forward_summary.csv',dtype={'period':str}).set_index(['source_arm','period','model'])
    assert len(f)==56
    ff=pd.read_csv(pub/'forward_forecasts.csv').set_index(['source_decision_date','source_arm'])
    assert len(ff)==514
    for arm in ARMS:
        w=windows.xs(arm,level=1).sort_index()
        for model in ['raw','slow','fast20','fast60']:
            scale=1. if model=='raw' else slow.xs(arm,level=1).k.reindex(w.index) if model=='slow' else np.array([forecast[(d,arm,int(model[4:]))] for d in w.index])
            pred=w.forecast_variance*scale;ratio=w.realized_variance_proxy/pred;ql=ratio-1-np.log(ratio)
            fs=ff.xs(arm,level='source_arm').reindex(w.index)
            assert int(w.proxy_available.sum())==253
            near(fs['forecast_'+model],pred,'per-window forecast variance',1e-15)
            assert np.allclose(ql.where(w.proxy_available),fs['qlike_'+model],rtol=1e-10,atol=1e-13,equal_nan=True)
            for period in ['2020-2024','2021-2024']+list(map(str,range(2020,2025))):
                mask=np.ones(len(w),bool) if period=='2020-2024' else (w.index>='2021-01-01') if period=='2021-2024' else w.index.str.startswith(period)
                use=mask&w.proxy_available.to_numpy();r=f.loc[(arm,period,model)]
                assert r.paired_available_windows==use.sum()
                near(pred[use].sum()/w.realized_variance_proxy[use].sum(),r.sumratio,'forward variance ratio',1e-12)
                near(ql[use].mean(),r.mean_normalized_qlike,'forward normalized QLIKE',1e-12)


def exact_ledger(daily):
    parent=pd.read_csv(ANALYSIS/PARENT/'daily.csv')
    assert digest(ANALYSIS/PARENT/'manifest.json')==PARENT_PIN
    assert digest(ANALYSIS/PARENT/'daily.csv')==read_json(ANALYSIS/PARENT/'manifest.json')['files_sha256']['daily.csv']
    assert len(daily)==1212*8 and set(daily.strategy)==set(NEW)|set(CTRL)
    for arm in CTRL:
        a=daily.loc[daily.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        b=parent.loc[parent.strategy.eq(arm)].sort_values('trade_date').reset_index(drop=True)
        assert len(a.columns)==len(b.columns)==20
        pd.testing.assert_frame_equal(a,b,check_exact=True)
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date');prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        near(g.prior_stock_cny+g.prior_cash_cny,prev,'prior NAV',1e-4)
        near(g.post_trade_cash_cny,g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,'funded cash',1e-4)
        near(g.post_trade_stock_cny,g.opening_stock_cny+g.buy_cny-g.sell_cny,'stock ledger',1e-4)
        near(g.nav,g.post_trade_cash_cny+g.close_stock_cny,'closing NAV',1e-4)
        near(g.nav,prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,'net account',1e-4)
    return parent


def accounts():
    pub=ANALYSIS/STUDY;private=DATA/STUDY
    mf=read_json(pub/'manifest.json');report=read_json(pub/'summary.json')
    for name,h in mf['files_sha256'].items():assert digest(pub/name)==h
    day=pd.read_csv(pub/'daily.csv');parent=exact_ledger(day)
    ledger=day.set_index(['trade_date','strategy'],verify_integrity=True)
    dec=pd.read_csv(pub/'decisions.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    scalars=scalar_inputs();risks=risk_inputs();market=decision_market(dec.index.get_level_values(0).unique())
    scorepath=DATA/'csi1000-alpha-shapes-20261211-v1/scores.parquet'
    assert digest(scorepath)=='ee9bfa0d3a62a845e3978e3acaf0b7cd546a48ec75cc167b3d3b30988fb8a0e4'
    ss=pd.read_parquet(scorepath,columns=KEYS+['alpha_'+s for s in ARMS]).set_index(KEYS,verify_integrity=True)
    sig={s:ss[['alpha_'+s]].rename(columns={'alpha_'+s:'alpha_old'}) for s in ARMS}
    pp=read_json(ANALYSIS/PARENT/'summary.json')['private_parts_sha256']
    cols=KEYS+['benchmark_weight','current_weight','target_weight','postfill_weight','benchmark_open_weight','current_open_weight',
        'buy_cny','sell_cny','prior_nav_cny','postfill_nav_cny','prior_cash_cny','postfill_cash_cny','overnight_factor',
        'prior_adv_cny','prior_volatility','planned_cash','postfill_cash_weight','outside','locked','risk_stale']
    statuses=[];crows={s:0 for s in CTRL};warm={};retained=[]
    for arm,(src,hl) in NEW.items():
        s=scalars.xs((src,hl),level=('source_arm','half_life')).sort_index()
        stop=s.loc[s.fast_available].index[0]
        days=s.loc[s.index<stop].index
        assert (~s.loc[days,'fast_available']).all()
        x=day.loc[day.strategy.eq(arm)&day.trade_date.lt(stop)].drop(columns='strategy').reset_index(drop=True)
        y=parent.loc[parent.strategy.eq(src+'_risk_scaled')&parent.trade_date.lt(stop)].drop(columns='strategy').reset_index(drop=True)
        pd.testing.assert_frame_equal(x,y,check_exact=True)
        warm[arm]=dict(first_available=stop,prior_decisions=len(days),prior_days=len(x),exact_stock_rows=0)
    for file,h in report['private_parts_sha256'].items():
        path=private/file;assert digest(path)==h
        arm=path.parent.parent.name;year=int(path.parent.name)
        f=pq.ParquetFile(path).read().to_pandas()
        assert f.strategy.eq(arm).all() and f.trade_date.str.startswith(str(year)).all()
        refarm=arm if arm in CTRL else NEW[arm][0]+'_risk_scaled'
        reffile=f'plans/{refarm}/{year}/data.parquet'
        ref=DATA/PARENT/reffile;assert digest(ref)==pp[reffile]
        if arm in CTRL or int(warm[arm]['first_available'][:4])>=year:
            mask=np.ones(len(f),bool) if arm in CTRL else f.trade_date.lt(warm[arm]['first_available'])
            comp=cols if arm in CTRL else cols+['expected_alpha']
            left=f.loc[mask,comp].sort_values(KEYS).reset_index(drop=True)
            right=pq.ParquetFile(ref).read(columns=comp).to_pandas()
            if arm not in CTRL:right=right.loc[right.trade_date.lt(warm[arm]['first_available'])]
            right=right.sort_values(KEYS).reset_index(drop=True)
            pd.testing.assert_frame_equal(left,right,check_exact=True)
            if arm in CTRL:
                crows[arm]+=len(f)
                assert f.execution_mode.eq('archived_target_replay').all() and f.expected_alpha.eq(0).all()
                continue
            warm[arm]['exact_stock_rows']+=len(left)
        src,hl=NEW[arm]
        for dt,g in f.groupby('trade_date'):
            r=dec.loc[(dt,arm)];acct=ledger.loc[(dt,arm)];cal=scalars.loc[(dt,src,hl)]
            k=cal.effective_k;sk=cal.slow_k
            assert g.execution_mode.eq('optimized').all()
            near(g.risk_multiplier,k,'actual used scale');near(r.risk_multiplier,k,'decision used scale')
            assert g.half_life.eq(hl).all() and r.half_life==hl and g.source_arm.eq(src).all()
            assert g.scale_n.eq(cal.n).all() and r.scale_n==cal.n
            near(g.n_eff,cal.n_eff,'effective historical sample size');near(r.n_eff,cal.n_eff,'reported effective sample size')
            for kname in ['last_label_day','last_known_date']:
                assert g[kname].fillna('').eq(cal[kname]).all() and (r[kname] if pd.notna(r[kname]) else '')==cal[kname]
            if cal.fast_available:near(g.fast_ratio,float(cal.fast_ratio),'private fast ratio')
            else:assert g.fast_ratio.isna().all()
            near(g.effective_k,k,'private direct variance multiplier');near(r.effective_k,k,'public direct variance multiplier')
            near(g.slow_k,sk,'parent slow scale');near(r.slow_k,sk,'decision slow scale')
            assert g.base_risk_payload_sha256.eq('70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc').all()
            fit=dt[:4]+'-01-01'
            assert g.model_fit_date.eq(fit).all() and g.source_model_fit_date.eq(fit).all() and fit<dt
            assert g.signal_date.eq(r.signal_date).all() and g.risk_date.eq(cal.risk_date).all()
            fr=risks[dt];loc=fr['ids'].get_indexer(g.security_id);assert (loc>=0).all()
            R=fr['root'][:,loc];D=fr['d'][loc]
            a=(g.target_weight-g.benchmark_weight).to_numpy();post=(g.postfill_weight-g.benchmark_open_weight).to_numpy()
            for tilt,stage in [(a,'planned'),(post,'postfill')]:
                for mu,suffix in [(1.,'base_forecast_te'),(sk,'slow_forecast_te'),(k,'forecast_te_used')]:
                    v=np.sqrt(252*(np.square((R*np.sqrt(mu))@tilt).sum()+(D*mu)@(tilt*tilt)))
                    key=stage+'_'+suffix
                    near(g[key],v,key,1e-11);near(r[key],v,key,1e-11)
            qt=market[dt].reindex(g.security_id)
            near(g.overnight_factor,qt.over.fillna(1),'raw price-factor verification',1e-14)
            for side in ['buy','sell']:
                cap=np.where(qt[side].astype('boolean').fillna(False),qt.cap.fillna(0),0)
                assert np.all(g[side+'_cny'].to_numpy()<=cap+1e-6)
            near(g.postfill_nav_cny,acct.post_trade_stock_cny+acct.post_trade_cash_cny,'postfill NAV',1e-4)
            near(g.prior_cash_cny,acct.prior_cash_cny,'prior cash',1e-4);near(g.postfill_cash_cny,acct.post_trade_cash_cny,'postfill cash',1e-4)
            _,actual,rec=holdings(g,acct,r,fr,sig[src],k)
            flags={'used_risk_breach':actual['used']>.008+1e-6,'base_risk_breach':actual['base']>.008+1e-6,
                'whole_share_breach':actual['share']>.05+1e-6,'whole_name_breach':actual['name']>.005+1e-6,
                'whole_industry_breach':actual['industry']>.02+1e-6,'whole_beta_breach':abs(actual['beta_style'])>.05+1e-6}
            for key,v in flags.items():assert bool(r[key])==v
            if rec['blocked']:
                assert np.array_equal(g.target_weight,g.current_weight)
                retained.append(dict(trade_date=dt,strategy=arm,status=r.status))
            statuses.append(dict(**rec,outer=any(flags.values()),post_te=actual['used']))
    assert len(report['private_parts_sha256'])==40 and len(statuses)==1028 and all(crows.values())
    stats=pd.DataFrame(statuses)
    realized_risk(pub,day)
    put(OUT/'accounts.json',dict(passed=True,holdout_accessed=False,by_strategy={
        arm:dict(rows=int(g.rows.sum()),statuses=g.status.value_counts().to_dict(),retains=int(g.blocked.sum()),
                 outer_breaches=int(g.outer.sum()),max_used_postfill_te=float(g.post_te.max())) for arm,g in stats.groupby('strategy')},
        optimized_security_rows=int(stats.rows.sum()),decision_groups=len(stats),max_stock_balance_error_cny=float(stats.cny_max_error.max()),
        control_exact_stock_rows=crows,control_exact_daily_cells=4*20*1212,warm_control_match=warm,retained=retained,
        private_parts_sha256=report['private_parts_sha256'],study_manifest_sha256=digest(pub/'manifest.json'),
        source_scale_receipt_sha256=digest(OUT/'scales.json')))


def realized_risk(pub,day):
    ret=day.pivot(index='trade_date',columns='strategy',values='net_return').sort_index()
    e=ret.sub(ret.passive_weekly,axis=0);summary=[]
    out=pd.read_csv(pub/'realized_rolling_risk.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    for w in [20,252]:
        te=e.rolling(w,min_periods=w).std(ddof=1)*np.sqrt(252)
        for arm in e:
            v=te[arm];reported=out.xs(arm,level='strategy').reindex(te.index)
            assert np.allclose(v,reported[f'trailing{w}_tracking_error'],rtol=1e-10,atol=1e-14,equal_nan=True)
            assert np.array_equal(v.gt(.008),reported[f'trailing{w}_exceeds_008'])
            summary.append(dict(strategy=arm,window=w,nonmissing=int(v.notna().sum()),maximum=float(v.max()),above_008=int(v.gt(.008).sum())))
    pd.DataFrame(summary).to_csv(OUT/'realized.csv',index=False,mode='x')


def finalize():
    sc=read_json(OUT/'scales.json');ac=read_json(OUT/'accounts.json')
    builder=Path(__file__).with_name('build_fast_shape_risk.py');runner=Path(__file__).with_name('study_fast_risk_portfolios.py')
    upstream=read_json(ANALYSIS/SCALE/'manifest.json');inputs=read_json(ANALYSIS/STUDY/'inputs.json')
    assert upstream['code_sha256']==digest(builder) and inputs['source_pins'][str(runner.resolve())]==digest(runner)
    assert inputs['calibration_gate']['manifest_sha256']==sc['source_manifest_sha256'] and inputs['base_risk_payload_sha256']=='70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc'
    assert sc['passed'] and ac['passed']
    assert sc['source_manifest_sha256']==digest(ANALYSIS/SCALE/'manifest.json')
    assert ac['study_manifest_sha256']==digest(ANALYSIS/STUDY/'manifest.json')
    names=['audit_fast_risk.py','audit_shape_risk_scaling.py','audit_oldsignal_refinement.py',
           'audit_supervised_quote_study.py','audit_weekly_subsets_independent.py','build_fast_shape_risk.py','study_fast_risk_portfolios.py']
    put(OUT/'manifest.json',dict(passed=True,holdout_accessed=False,
        files_sha256={n:digest(OUT/n) for n in ['protocol.json','scales.json','accounts.json','realized.csv']},
        code_sha256={n:digest(Path(__file__).with_name(n)) for n in names}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['scales','accounts','finalize','check'])
    mode=p.parse_args().mode
    if mode=='scales':verify_scales()
    elif mode=='accounts':accounts()
    elif mode=='finalize':finalize()
    else:
        m=read_json(OUT/'manifest.json')
        for n,h in m['files_sha256'].items():assert digest(OUT/n)==h
        for n,h in m['code_sha256'].items():assert digest(Path(__file__).with_name(n))==h
        print('PASS fast risk independent public receipts')
