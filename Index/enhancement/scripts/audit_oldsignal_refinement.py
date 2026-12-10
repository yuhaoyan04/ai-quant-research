"""Independent accounting, exposure and causal input checks on the fixed old-signal study."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from audit_weekly_subsets_independent import digest, near, portfolio_risk
from index_paths import ENHANCEMENT

STUDY = 'csi1000-oldsignal-refinement-20261210-v2'
OUT = ENHANCEMENT/'analysis/csi1000-oldsignal-refinement-audit-20261210-v1'
OLD = 'csi1000-alpha-allocation-20261210-v3'
ARMS = {'passive_weekly', 'raw_old_guarded', 'smooth_only', 'risk_only', 'smooth_risk'}
SIGNAL = ENHANCEMENT/'data/old-alpha-refinement-20261210-v1/scores.parquet'
RISK = ENHANCEMENT/'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
LEGACY = ENHANCEMENT/'data/csi1000-causal-alpha-20261210-v1/scores.parquet'
FIXED = {SIGNAL:'07a34a8974e9d62134823684db0fbad0a8d3cf681ddf68309e7dde3fc5e062f8',
         RISK:'70a6bd240910c72f89efb911a932225582818ba88f998c2aab077a7cd29535cc',
         LEGACY:'2ddfbbdf175c5946cb0eb5c92120a49e6e5c1763aef6b537bcd47d675e6a01c0'}


def independent_clock(scores, daily):
    raw = pd.read_parquet(LEGACY, columns=['trade_date','security_id','legacy_blend']).set_index(['trade_date','security_id'],verify_integrity=True)
    clock = pd.to_datetime(sorted(set(daily.trade_date) | {'2019-12-31'}))
    first = set(clock[~clock.to_period('W-SUN').duplicated()].strftime('%Y-%m-%d'))
    prev = None
    for day,g in scores.groupby(level='trade_date'):
        s=g.droplevel('trade_date')
        assert s.signal_date.nunique()==1 and s.signal_date.iat[0]<day
        assert s.standard_week.eq(day in first).all()
        prior=raw.loc[prev].legacy_blend.reindex(s.index) if prev else pd.Series(np.nan,index=s.index)
        assert s.previous_standard_decision.fillna('').eq(prev or '').all()
        current=raw.loc[day].legacy_blend.reindex(s.index)
        assert np.array_equal(s.rawold,current)
        smooth=(current+prior.fillna(current))*.5
        assert np.array_equal(s.smoothed,smooth) and np.array_equal(s.fallback_current,prior.isna())
        assert np.array_equal(s.alpha_smooth,smooth*.0025) and np.array_equal(s.alpha_old,current*.0025)
        if day in first:prev=day
    assert set(scores.index.get_level_values(0))-first=={'2020-01-02','2024-08-07'}


def ledger(daily, old):
    assert set(daily.strategy)==ARMS and not daily.duplicated(['trade_date','strategy']).any()
    assert daily.trade_date.max()=='2024-12-31'
    for now,original in [('raw_old_guarded','oldalpha_guarded'),('passive_weekly','passive_weekly')]:
        lhs=daily.loc[daily.strategy.eq(now)].assign(strategy=original).sort_values('trade_date').reset_index(drop=True)
        rhs=old.loc[old.strategy.eq(original)].sort_values('trade_date').reset_index(drop=True)
        assert len(rhs.columns)==20 and len(rhs)==1212
        pd.testing.assert_frame_equal(lhs[rhs.columns],rhs,check_exact=True)
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date')
        prior=np.r_[1e9,g.nav.to_numpy()[:-1]]
        near(g.prior_cash_cny+g.prior_stock_cny,prior,'prior NAV',.001)
        near(g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,g.post_trade_cash_cny,'cash ledger',.001)
        near(g.close_stock_cny+g.post_trade_cash_cny,g.nav,'ending NAV',.001)
        near(prior+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,g.nav,'P&L ledger',.001)
    returns=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    e=returns.raw_old_guarded-returns.passive_weekly
    ir=float(np.sqrt(252)*e.mean()/e.std())
    near(ir,.957312,'Control IR',.000001)
    return ir


def exposures(c, members, a, cash, k):
    root=c['root'][:,members];d=c['d'][members]
    raw=portfolio_risk(root,d,a)['annual_tracking_error']
    used=portfolio_risk(np.sqrt(k)*root,k*d,a)['annual_tracking_error']
    near(used**2,k*raw**2,'scaled variance identity',1e-14)
    return dict(base=raw,used=used,share=(np.abs(a).sum()+cash)/2,name=np.abs(a).max(),
                beta_style=c['beta_style'][members]@a,industry=np.abs(c['h'][members].T@a).max())


def holdings(g, account, row, c, signal, expected_k):
    arm=row.name[1];day=row.name[0];active=arm!='passive_weekly'
    assert not g.security_id.duplicated().any() and row.name==(g.trade_date.iat[0],g.strategy.iat[0])
    loc=c['ids'].get_indexer(g.security_id)
    assert (loc>=0).all() and c['signal_date']<c['risk_date']<day
    b,cur,w,post,bo,co,buy,sell=[g[key].to_numpy(float) for key in (
        'benchmark_weight','current_weight','target_weight','postfill_weight','benchmark_open_weight',
        'current_open_weight','buy_cny','sell_cny')]
    outside=g.outside.to_numpy(bool);locked=g.locked.to_numpy(bool)
    assert np.array_equal(outside,b==0) and np.array_equal(bo==0,b==0)
    near(b.sum(),1.,'Close benchmark');near(bo.sum(),1.,'Open benchmark')
    nav=account.prior_stock_cny+account.prior_cash_cny;opening=account.opening_stock_cny+account.prior_cash_cny
    after=account.post_trade_stock_cny+account.post_trade_cash_cny
    for weights,dollars,label in [(cur,account.prior_stock_cny/nav,'prior holdings'),(post,account.post_trade_stock_cny/after,'post holdings'),
                                   (co,account.opening_stock_cny/opening,'opening holdings')]:
        near(weights.sum(),dollars,label)
    near(buy.sum(),account.buy_cny,'bought CNY',1e-4);near(sell.sum(),account.sell_cny,'sold CNY',1e-4)
    error=np.abs(post*after-co*opening-buy+sell)
    assert error.max()<1e-4 and np.all(buy>=0) and np.all(sell>=0) and np.all(buy*sell==0)
    assert g.optimizer_lock_applies.eq(active).all()
    assert row.signal_date==row.risk_date==c['risk_date'] and row.signal_date<day
    near(g.risk_multiplier,expected_k,'risk scalar')
    near(g.prior_nav_cny,nav,'frozen current NAV',1e-4)
    if active:
        col='alpha_smooth' if arm in {'smooth_only','smooth_risk'} else 'alpha_old'
        sig=signal.loc[day].reindex(g.security_id)
        assert sig[col].notna().sum()==1000 and not np.any(sig[col].isna().to_numpy()!=outside)
        near(g.expected_alpha,sig[col].fillna(0),'unmodified alpha',1e-14)
    over=g.overnight_factor.to_numpy(float)
    assert np.isfinite(over).all() and (over>0).all()
    near(bo,b*over/(b@over),'opening benchmark drift')
    near(co,cur*nav*over/opening,'opening stock drift')
    adv=g.prior_adv_cny.to_numpy(float)
    vol=g.prior_volatility.to_numpy(float)
    assert np.all(buy+sell<=.05*np.nan_to_num(adv)+.0001)
    near(row.planned_turnover,.5*np.abs(w-cur).sum(),'planned one-way turnover')
    valid=(adv>0)&np.isfinite(vol)
    impact=np.divide(.5*vol,np.sqrt(np.maximum(adv,0)),out=np.zeros(len(g)),where=valid)
    stamp=(10. if day<'2023-08-28' else 5.)/10000
    transfer=.2 if day<'2022-04-29' else .1
    handling=.487 if day<'2023-08-28' else .341
    bilateral=(3.+3.+.2+handling+transfer)/10000
    fees=bilateral*(buy+sell).sum()+stamp*sell.sum()+impact@(buy**1.5+sell**1.5)
    near(fees,account.fees_cny,'actual gross fees and sell duty',1e-4)
    change=(w-cur)*nav*over
    assert np.all(buy<=np.maximum(change,0)+.0001) and np.all(sell<=np.maximum(-change,0)+.0001)
    pcash=1-w.sum();cash=account.post_trade_cash_cny/after
    near(g.planned_cash,pcash,'stored target cash');near(g.postfill_cash_weight,cash,'stored post-fill cash')
    p=exposures(c,loc,w-b,pcash,expected_k);r=exposures(c,loc,post-bo,cash,expected_k)
    for metric in ['share','name','beta_style','industry']:
        near(row['planned_whole_'+metric],p[metric],'prior '+metric)
        near(row['postfill_'+metric],r[metric],'postfill '+metric)
    near(row.postfill_cash_weight,cash,'actual cash');near(row.outside_weight,post[outside].sum(),'actual outside')
    blocked='retain_actual' in row.status
    tol=2e-6
    if active:
        assert np.all((buy+sell)[locked]/(nav*over[locked])<=tol)
        assert np.all(buy[outside]/(nav*over[outside])<=tol)
        assert (w[outside]<=cur[outside]+tol).all()
        near(w[locked],cur[locked],'locked holdings',tol)
        if blocked:near(w,cur,'fallback retained current')
        else:
            assert p['used']<=.0064+tol and p['share']<=.04+tol and p['industry']<=.016+tol and abs(p['beta_style'])<=.04+tol
            assert p['name']<=.004+tol and w.min()>=-tol and np.all(w<=np.maximum(b,.01)+tol)
            trades=w-cur
            cost=bilateral*np.abs(trades).sum()+stamp*np.maximum(-trades,0).sum()+np.sqrt(nav)*impact@(np.abs(trades)**1.5)
            near(cost,row.guarded_expected_cost,'target fee and impact funding',1e-8)
            assert row.guarded_expected_cost<=pcash+tol and -tol<=pcash<=.005+tol
            assert np.max(np.abs(w-cur)-.05*np.nan_to_num(g.prior_adv_cny)/nav)<=tol
            assert np.abs(w-cur).sum()/2<=(1 if cur.sum()<1e-8 else .15)+tol
            assert row.solver_cone_form=='soc'
            near(row.solver_objective_gap/1e4,row.solver_economic_objective_gap,'economic duality gap units',1e-14)
            assert max(row.solver_primal_residual,row.solver_dual_residual)<=1e-7 and row.solver_economic_objective_gap<=1e-8
    return p,r,dict(trade_date=day,strategy=arm,status=row.status,blocked=blocked,rows=len(g),cny_max_error=float(error.max()),
                    locked_outside_weight=float(cur[locked&outside].sum()))


def write(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write('\n')


def run():
    pub=ENHANCEMENT/'analysis'/STUDY;private=ENHANCEMENT/'data'/STUDY/'plans.parquet'
    scale_dir=ENHANCEMENT/'analysis/mature-oldsignal-risk-scale-20261210-v1'
    assert digest(scale_dir/'manifest.json')=='c20e60ff4f66ea5a471a828fccf2cf71e850746837a9100a5d1a064d9b58137e'
    assert digest(Path(__file__).with_name('study_oldsignal_refinement.py'))=='6b10f6a6b6157087f70febffdc5a1d899b3d1658bd32e7a332251b720005286f'
    scales=pd.read_csv(scale_dir/'risk_scale.csv').set_index('trade_date',verify_integrity=True)
    reference=pd.read_csv(scale_dir/'source_paired_forecasts.csv')
    reference=reference.loc[reference.book.eq('active') & reference.model.eq('fresh')].copy()
    assert not reference.trade_date.duplicated().any()
    calendar=pd.read_csv(scale_dir/'calendar_2019_2024.csv').trade_date
    next_day=dict(zip(calendar.iloc[:-1],calendar.iloc[1:]))
    for day,scale in scales.iterrows():
        cutoff=(pd.Timestamp(day)-pd.Timedelta(days=364)).strftime('%Y-%m-%d')
        mature=reference.loc[reference.trade_date.ge(cutoff)&reference.trade_date.lt(day)
                             &reference.label_end.lt(scale.risk_date)&reference.label_end.map(next_day).lt(day)]
        n=len(mature)
        k=(26+n*mature.realized_variance.sum()/mature.forecast_variance.sum())/(26+n) if n>=13 else 1.
        assert n==scale.n
        near(k,scale.k,'matured active-book risk variance scalar',1e-12)
    scales_manifest=json.loads((scale_dir/'manifest.json').read_text())
    assert digest(scale_dir/'risk_scale.csv')==scales_manifest['risk_scale_sha256']
    summary=json.loads((pub/'summary.json').read_text())
    assert digest(private)==summary['private_plan_sha256']
    for path,expected in FIXED.items():assert digest(path)==expected,path
    daily=pd.read_csv(pub/'daily.csv')
    interrupted=ENHANCEMENT/'analysis/csi1000-oldsignal-refinement-20261210-v1'
    for name in ['daily.csv','decisions.csv']:
        assert digest(pub/name)==digest(interrupted/name),f'Interrupted study ledger differs: {name}'
    olddaily=ENHANCEMENT/'analysis'/OLD/'daily.csv'
    assert digest(olddaily)=='2b48d1cf54ea1c2dab6208f4102d436d5ce6a9b8d272093a907c6f0a29062305'
    ir=ledger(daily,pd.read_csv(olddaily))
    scores=pd.read_parquet(SIGNAL).set_index(['trade_date','security_id'],verify_integrity=True)
    independent_clock(scores,daily)
    with RISK.open('rb') as stream:contexts=pickle.load(stream)
    dec=pd.read_csv(pub/'decisions.csv').set_index(['trade_date','strategy'],verify_integrity=True)
    accounts=daily.set_index(['trade_date','strategy'],verify_integrity=True)
    replay=ENHANCEMENT/'data/csi1000-holdings-replay-20261210-v1/plans.parquet'
    assert digest(replay)=='e907d87895112966c56dab70e1109dd900e2d2adb1dacdd6791154135dde9244'
    records=[]
    original_control_rows=0
    benchmark_roundoff=0.
    for year in range(2020,2025):
        plans=pd.read_parquet(private,filters=[('trade_date','>=',f'{year}-01-01'),('trade_date','<=',f'{year}-12-31')])
        keys=['trade_date','security_id']
        cols=['benchmark_weight','current_weight','target_weight','postfill_weight','benchmark_open_weight',
              'current_open_weight','buy_cny','sell_cny','outside','prior_nav_cny']
        original=pd.read_parquet(replay,columns=keys+cols,filters=[('strategy','=','oldalpha_guarded'),
            ('trade_date','>=',f'{year}-01-01'),('trade_date','<=',f'{year}-12-31')])
        current=plans.loc[plans.strategy.eq('raw_old_guarded'),keys+cols]
        left=current.sort_values(keys).reset_index(drop=True);right=original.sort_values(keys).reset_index(drop=True)
        field='benchmark_open_weight'
        benchmark_roundoff=max(benchmark_roundoff,float(np.abs(left[field]-right[field]).max()))
        assert benchmark_roundoff<1e-16
        pd.testing.assert_frame_equal(left.drop(columns=field),right.drop(columns=field),check_exact=True)
        original_control_rows+=len(current)
        for (day,arm),g in plans.groupby(['trade_date','strategy']):
            row=dec.loc[(day,arm)];k=scales.loc[day,'k'] if arm in {'risk_only','smooth_risk'} else 1.
            near(row.risk_multiplier,k,'reported risk scale')
            near(row.available_multiplier,scales.loc[day,'k'],'available risk scale')
            assert row.scale_n==scales.loc[day,'n']
            p,r,report=holdings(g,accounts.loc[(day,arm)],row,contexts[day],scores,k)
            for source,value in [('planned_base_forecast_te',p['base']),('planned_forecast_te_used',p['used']),('postfill_base_forecast_te',r['base']),('postfill_forecast_te_used',r['used'])]:
                near(row[source],value,source)
            breach={'risk':r['used']>.008+1e-6,'share':r['share']>.05+1e-6,'name':r['name']>.005+1e-6,
                    'industry':r['industry']>.02+1e-6,'beta':abs(r['beta_style'])>.05+1e-6}
            for key,value in breach.items():assert bool(row['used_risk_breach' if key=='risk' else 'whole_'+key+'_breach'])==bool(value)
            assert bool(row.base_risk_breach)==bool(r['base']>.008+1e-6)
            report['base_outer_risk_breach']=bool(row.base_risk_breach)
            report['outer_breach']=any(breach.values())
            report['postfill_used_te']=r['used']
            report['planned_used_te']=p['used']
            report['postfill_share']=r['share']
            report.update({'actual_outer_'+name:bool(value) for name,value in breach.items()})
            records.append(report)
    facts=pd.DataFrame(records)
    assert len(facts)==len(dec)==1285 and facts.groupby('strategy').size().eq(257).all()
    arms={arm:dict(rows=int(g.rows.sum()),decisions=len(g),solver_status_counts=g.status.value_counts().to_dict(),
                   retain_decisions=int(g.blocked.sum()),postfill_outer_breach_decisions=int(g.outer_breach.sum()),
                   postfill_outer_breaches={key:int(g['actual_outer_'+key].sum()) for key in ['risk','share','name','industry','beta']},
                   base_risk_breach_decisions=int(g.base_outer_risk_breach.sum()),
                   max_postfill_used_forecast_te=float(g.postfill_used_te.max()),max_postfill_active_share=float(g.postfill_share.max()),
                   retained_periods=g.loc[g.blocked,['trade_date','status','locked_outside_weight','postfill_share','planned_used_te']].to_dict('records'),
                   maximum_retained_decision_locked_outside_weight=float(g.loc[g.blocked,'locked_outside_weight'].max()) if g.blocked.any() else 0.)
          for arm,g in facts.groupby('strategy')}
    pins={str(p.relative_to(ENHANCEMENT)):digest(p) for p in [private,replay,olddaily,pub/'daily.csv',pub/'decisions.csv',pub/'summary.json',scale_dir/'manifest.json',scale_dir/'risk_scale.csv',*FIXED]}
    write(OUT/'audit.json',dict(passed=True,rows=int(facts.rows.sum()),decision_groups=len(facts),arms=arms,
          raw_control_ir=ir,exact_control_ledger_cells=2*1212*20,original_control_stock_rows=original_control_rows,all_original_control_fields_exact_except_open_benchmark=True,maximum_open_benchmark_normalization_roundoff=benchmark_roundoff,max_stock_balance_error_cny=float(facts.cny_max_error.max()),
          score_checks=257000,holdout_accessed=False,source_sha256=pins,
          limitations='The audit verifies the frozen modeled account and holding quantities valued at model quotes. Realized executions and outside-sample performance are unobserved.'))
    scripts=[Path(__file__),Path(__file__).with_name('audit_weekly_subsets_independent.py'),Path(__file__).with_name('study_oldsignal_refinement.py')]
    write(OUT/'manifest.json',dict(passed=True,files_sha256={n:digest(OUT/n) for n in ['protocol.json','audit.json']},
                                  code_sha256={p.name:digest(p) for p in scripts}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:
        receipt=json.loads((OUT/'manifest.json').read_text())
        for name,sha in receipt['files_sha256'].items():assert digest(OUT/name)==sha,name
        for name,sha in receipt['code_sha256'].items():assert digest(Path(__file__).with_name(name))==sha,name
        print('PASS public receipts and study/audit code')
    else:run()
