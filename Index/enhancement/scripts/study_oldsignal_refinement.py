"""Prespecified old-price-signal smoothing x matured risk-scaling development study."""
import argparse,json,pickle
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from study_adjusted_weekly import PROJECT,market_inputs,daily_market,score_vectors
from guarded_impact_optimizer import solve_guarded
from index_build.execution_costs import CostModel,public_rates,execute_funded
from index_build.retrospective import paired_metrics
from index_build.sources import digest
import index_build.execution_costs as cost_source
import index_build.retrospective as stats_source
import research_csi1000_optimizer as limit_source

ARMS=('passive_weekly','raw_old_guarded','smooth_only','risk_only','smooth_risk')
FIRST,LAST='2020-01-01','2024-12-31'


def scale_risk(root,d,k):
    if not np.isfinite(k) or k<=0:raise ValueError('Positive finite variance scale required')
    if k==1:return root,d
    return root*np.sqrt(k),d*k


def run(args):
    args.output.mkdir(exist_ok=False,parents=True);private=PROJECT/'data'/args.output.name;private.mkdir(exist_ok=False)
    alpha_public=PROJECT/'analysis'/args.alpha.name;risk_public=PROJECT/'analysis'/args.risk.name
    files=[args.alpha/'scores.parquet',alpha_public/'manifest.json',args.risk/'risk_contexts.pkl',risk_public/'manifest.json',risk_public/'protocol.json',
        args.scaler/'risk_scale.csv',args.scaler/'manifest.json',args.scaler/'protocol.json',args.baseline/'weekly_benchmark.parquet',
        PROJECT/'analysis'/args.baseline.name/'manifest.json',args.comparator/'manifest.json',args.comparator/'daily.csv',args.panel/'manifest.json',
        Path(__file__),Path(__file__).with_name('guarded_impact_optimizer.py'),Path(__file__).with_name('study_adjusted_weekly.py'),
        Path(cost_source.__file__),Path(stats_source.__file__),Path(limit_source.__file__)]
    pins={str(p):digest(p) for p in files}
    am=json.loads((alpha_public/'manifest.json').read_text());rm=json.loads((risk_public/'manifest.json').read_text());km=json.loads((args.scaler/'manifest.json').read_text())
    assert digest(args.alpha/'scores.parquet')==am['scores_sha256']
    assert digest(args.risk/'risk_contexts.pkl')==rm['private_interfaces']['risk_contexts']['sha256']
    assert 'value' not in rm['factor_names'] and rm['financial_value_exposure_excluded']
    assert digest(args.scaler/'risk_scale.csv')==km['risk_scale_sha256']
    assert am['basket_source_sha256']==digest(args.baseline/'weekly_benchmark.parquet')
    protocol=dict(scope='Prespecified observed-development 2x2 old-signal refinement; not final test',arms=ARMS,first=FIRST,last=LAST,
        alpha='alpha_old or alpha_smooth directly from the frozen producer; already .0025 times price score, no additional scaling',
        signal_warmup=False,subset_mask=False,signal_initialization='All four alpha inputs available from first decision; no 15-decision zeroing',
        risk='fresh v5; risk_only/smooth_risk multiply root by sqrt(k), d by k. Industry and legacy price-beta arrays unchanged.',
        scale_formula='n<13: k=1; else (26+n*sumVr/sumVf)/(26+n); trailing364-calendar-day matured reference-book observations',
        scale_clock='next-session(label_end)=available < decision and label_end < prior-session risk_date; available==risk_date allowed',
        budgets=dict(active_share=.04,name=.004,industry=.016,beta_style=.04,predicted_te=.0064,outer_predicted_te=.008,cash_max=.005,turnover=.15),
        execution='Frozen SOC optimizer, costs, 5% prior ADV/realized daily-volume capacity proxy, locks and outside no-new-buy policy',
        risk_reporting='used-model/scaled and common-base-v5 forecast TE both reported; neither is forward realized volatility',
        capital_cny=1e9,workers=3,parameter_search=False,holdout_accessed=False,formal_trading_admission=False,
        controls='raw_old_guarded and passive daily CSV must exactly reproduce original v3 oldalpha_guarded/passive',source_pins=pins)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    scores=pd.read_parquet(args.alpha/'scores.parquet');scores['trade_date']=scores.trade_date.astype(str);scores['signal_date']=scores.signal_date.astype(str)
    assert not scores.duplicated(['trade_date','security_id']).any()
    byscore={day:g.set_index('security_id',verify_integrity=True) for day,g in scores.groupby('trade_date')}
    multipliers=pd.read_csv(args.scaler/'risk_scale.csv').set_index('trade_date',verify_integrity=True)
    basket=pd.read_parquet(args.baseline/'weekly_benchmark.parquet');basket=basket.loc[basket.trade_date.between(FIRST,LAST)]
    ids=pd.Index(sorted(basket.security_id.unique()));days=sorted(basket.trade_date.unique());assert set(multipliers.index)==set(days)
    with (args.risk/'risk_contexts.pkl').open('rb') as f:risks=pickle.load(f)
    data,grids,quote_pins=market_inputs(args.panel,ids);pins.update(quote_pins)
    byday={d:g.set_index('security_id',verify_integrity=True) for d,g in data.groupby('trade_date')};calendar=pd.Index(sorted(byday));ctx={}
    for day,group in basket.groupby('trade_date',sort=True):
        group=group.sort_values('security_id');ix=pd.Index(group.security_id);stamp=calendar[calendar.get_loc(day)-1];sc=byscore[day].reindex(ix);fr=risks[day];ks=multipliers.loc[day]
        assert sc.signal_date.eq(stamp).all() and np.isfinite(sc[['alpha_old','alpha_smooth']]).all(axis=None)
        assert str(fr['risk_date'])[:10]==stamp and str(fr['signal_date'])[:10]<stamp and list(fr['factor_names'])==rm['factor_names']
        raw={key:grid.loc[stamp].reindex(ix) for key,grid in grids.items()}
        assert np.array_equal(sc.alpha_old.to_numpy(),.0025*score_vectors(raw)['blend']),'Old alpha differs from frozen original'
        prior=sc.previous_standard_decision.dropna().astype(str);assert prior.lt(day).all()
        k=float(ks.k);n=int(ks.n);assert np.isfinite(k) and k>0 and str(ks.risk_date)==stamp
        if pd.notna(ks.last_available_date):assert str(ks.last_available_date)<day
        if pd.notna(ks.last_label_end):assert str(ks.last_label_end)<stamp
        if n<13:assert k==1
        else:assert np.isclose(k,(26+n*float(ks.sumVr)/float(ks.sumVf))/(26+n),atol=1e-12,rtol=1e-12)
        ctx[day]=dict(ids=ix,b=group.benchmark_weight.to_numpy(float),score=sc,fr=fr,stamp=stamp,scale=ks,k=k,day=day)
    print('Preflight passed:',len(days),'decisions; no warmup or subset mask',flush=True)
    model=CostModel(add_exchange_fees=True);holds={a:np.zeros(len(ids)) for a in ARMS};cash=dict.fromkeys(ARMS,1e9)
    ledger=[];decisions=[];plans=[]

    def target(arm,c,adv,vol):
        prev=float(holds[arm].sum())+float(cash[arm]);current=holds[arm]/prev;ix=c['ids'];fr=c['fr'];fid=pd.Index(fr['ids'])
        ti=pd.Index(sorted(set(ix)|set(ids[current>1e-12]))) if arm!='passive_weekly' else ix
        gl=ids.get_indexer(ti);gj=fid.get_indexer(ti);assert (gj>=0).all()
        b=pd.Series(c['b'],index=ix).reindex(ti).fillna(0).to_numpy()
        signal='alpha_smooth' if arm in ('smooth_only','smooth_risk') else 'alpha_old'
        alpha=pd.Series(c['score'][signal].to_numpy(float),index=ix).reindex(ti).fillna(0).to_numpy()
        k=c['k'] if arm in ('risk_only','smooth_risk') else 1.
        previous=byday[c['stamp']].reindex(ti)
        locked=~(previous.execution_eligible.astype('boolean').fillna(False).to_numpy(bool)&previous.is_st.notna().to_numpy())
        locked |= ~np.isfinite(vol[gl])|~np.isfinite(adv[gl])|(adv[gl]<=0)
        proof={}
        if arm=='passive_weekly':w=b;status='passive'
        else:
            root,d=scale_risk(fr['root'][:,gj],fr['d'][gj],k);stamp_bp,transfer=public_rates(c['day'])
            base=(model.effective_commission_bp(c['day'])+model.half_spread_bp+transfer)/1e4
            w,status,proof=solve_guarded(b,current[gl],alpha,fr['h'][gj],fr['beta_style'][gj],root,d,
                np.nan_to_num(adv[gl],nan=0.),np.nan_to_num(vol[gl],nan=0.),prev,base,stamp_bp/1e4,outside=b==0,locked=locked)
            if w is None:w=current[gl].copy();status+='_retain_actual'
        tg=np.zeros(len(ids));tg[gl]=w
        if status.endswith('_retain_actual'):tg=current.copy()
        alpha_global=np.zeros(len(ids));alpha_global[gl]=alpha
        return dict(target=tg,current=current,alpha=alpha_global,proof=proof,status=status,k=k)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for count,day in enumerate(calendar[(calendar>=days[0])&(calendar<=LAST)]):
            over,intra,buya,sella,cap_observed,missing=daily_market(byday[day].reset_index(),ids);stamp=calendar[calendar.get_loc(day)-1]
            adv=grids['adv'].loc[stamp].reindex(ids).fillna(0).to_numpy(float);vol=grids['volatility'].loc[stamp].reindex(ids).to_numpy(float);capacity=np.minimum(.05*adv,cap_observed)
            if day in ctx:
                c=ctx[day];present=ids.isin(c['ids']);jobs={a:pool.submit(target,a,c,adv,vol) for a in ARMS};targets={a:jobs[a].result() for a in ARMS}
            for arm in ARMS:
                prior_stock=float(holds[arm].sum());prior_cash=float(cash[arm]);prev=prior_stock+prior_cash;missing_weight=holds[arm][missing].sum()/prev
                holding=holds[arm]*over;opening_stock=float(holding.sum());buy_cny=sell_cny=fee_cny=turn=cost=0.
                if day in ctx:
                    r=targets[arm];open_nav=holding.sum()+cash[arm];cur_open=holding/open_nav;tg=r['target'];frozen=tg*prev*over/open_nav
                    if r['status'].endswith('_retain_actual'):frozen=holding/open_nav
                    diag={};holding,cash[arm],buys,sells,fees=execute_funded(holding,cash[arm],frozen,buya,sella,capacity,adv,vol,day=day,model=model,diagnostics=diag)
                    buy_cny=float(buys.sum());sell_cny=float(sells.sum());fee_cny=float(fees.sum());cost=fee_cny/prev;turn=(buy_cny+sell_cny)/prev/2
                    c=ctx[day];fr=c['fr'];fid=pd.Index(fr['ids']);ix=c['ids'];b=c['b'];bl=ids.get_indexer(ix);bo=b*over[bl];bo/=bo.sum()
                    pi=pd.Index(sorted(set(ix)|set(ids[tg>0])|set(ids[holding>0])|set(ids[holds[arm]>0])));pl=ids.get_indexer(pi);pj=fid.get_indexer(pi);assert (pj>=0).all()
                    pb=pd.Series(b,index=ix).reindex(pi).fillna(0).to_numpy();pbo=pd.Series(bo,index=ix).reindex(pi).fillna(0).to_numpy()
                    current=r['current'][pl];plan=tg[pl];post_nav=holding.sum()+cash[arm];post=holding[pl]/post_nav;active=plan-pb;actual=post-pbo;k=r['k']
                    base_plan=np.sqrt(252*(np.square(fr['root'][:,pj]@active).sum()+fr['d'][pj]@active**2))
                    base_actual=np.sqrt(252*(np.square(fr['root'][:,pj]@actual).sum()+fr['d'][pj]@actual**2))
                    used_plan=base_plan*np.sqrt(k);used_actual=base_actual*np.sqrt(k);planned_cash=1-tg.sum();share=(np.abs(actual).sum()+cash[arm]/post_nav)/2
                    beta=float(fr['beta_style'][pj]@actual);industry=float(np.abs(fr['h'][pj].T@actual).max());name=float(np.abs(actual).max());p=r['proof'];ks=c['scale']
                    decisions.append(dict(trade_date=day,strategy=arm,status=r['status'],signal_date=stamp,risk_date=str(fr['risk_date'])[:10],
                        risk_multiplier=k,available_multiplier=c['k'],scale_n=int(ks.n),last_label_end=ks.last_label_end,last_available_date=ks.last_available_date,
                        planned_base_forecast_te=float(base_plan),planned_forecast_te_used=float(used_plan),postfill_base_forecast_te=float(base_actual),postfill_forecast_te_used=float(used_actual),
                        planned_whole_share=float((np.abs(active).sum()+planned_cash)/2),planned_whole_name=float(np.abs(active).max()),planned_whole_industry=float(np.abs(fr['h'][pj].T@active).max()),
                        planned_whole_beta_style=float(fr['beta_style'][pj]@active),planned_turnover=float(np.abs(tg-r['current']).sum()/2),
                        guarded_planned_cash=p.get('planned_cash',np.nan),guarded_expected_cost=p.get('expected_cost',np.nan),solver_primal_residual=p.get('primal_residual',np.nan),
                        solver_dual_residual=p.get('dual_residual',np.nan),solver_economic_objective_gap=p.get('economic_objective_gap',np.nan),solver_numerical_retries=p.get('numerical_retries',0),
                        solver_objective_gap=p.get('objective_gap',np.nan),solver_objective_value=p.get('objective_value',np.nan),solver_initial_status=p.get('initial_status','not_solver'),solver_cone_form=p.get('cone_form','not_solver'),
                        postfill_share=float(share),postfill_beta_style=beta,postfill_industry=industry,postfill_name=name,postfill_cash_weight=cash[arm]/post_nav,
                        outside_weight=float(post[pb==0].sum()),used_risk_breach=used_actual>.008+1e-6,base_risk_breach=base_actual>.008+1e-6,
                        whole_share_breach=share>.05+1e-6,whole_name_breach=name>.005+1e-6,whole_industry_breach=industry>.02+1e-6,whole_beta_breach=abs(beta)>.05+1e-6,**diag))
                    previous=byday[stamp].reindex(pi);locked=~(previous.execution_eligible.astype('boolean').fillna(False).to_numpy(bool)&previous.is_st.notna().to_numpy())
                    locked |= ~np.isfinite(vol[pl])|~np.isfinite(adv[pl])|(adv[pl]<=0)
                    plans.append(pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=pi,benchmark_weight=pb,current_weight=current,target_weight=plan,
                        postfill_weight=post,benchmark_open_weight=pbo,current_open_weight=cur_open[pl],buy_cny=buys[pl],sell_cny=sells[pl],
                        locked=locked,outside=pb==0,optimizer_lock_applies=arm!='passive_weekly',prior_nav_cny=prev,prior_adv_cny=adv[pl],prior_volatility=vol[pl],
                        expected_alpha=r['alpha'][pl],overnight_factor=over[pl],risk_multiplier=k,planned_cash=planned_cash,postfill_cash_weight=cash[arm]/post_nav)))
                post_stock=float(holding.sum());post_cash=float(cash[arm]);holds[arm]=holding*intra;close_stock=float(holds[arm].sum());nav=holds[arm].sum()+cash[arm]
                ledger.append(dict(trade_date=day,strategy=arm,nav=nav,net_return=nav/prev-1,prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,opening_stock_cny=opening_stock,
                    buy_cny=buy_cny,sell_cny=sell_cny,fees_cny=fee_cny,post_trade_stock_cny=post_stock,post_trade_cash_cny=post_cash,close_stock_cny=close_stock,
                    overnight_pnl_cny=opening_stock-prior_stock,intraday_pnl_cny=close_stock-post_stock,turnover_one_way=turn,cost_fraction=cost,cash_weight=cash[arm]/nav,
                    outside_weight=holds[arm][~present].sum()/nav,missing_held_return_weight=missing_weight))
            if count%100==0:print(day,flush=True)
    daily=pd.DataFrame(ledger);dec=pd.DataFrame(decisions);daily.to_csv(args.output/'daily.csv',index=False);dec.to_csv(args.output/'decisions.csv',index=False)
    pd.concat(plans,ignore_index=True).to_parquet(private/'plans.parquet',index=False)
    summary_rows=[]
    for arm,g in dec.groupby('strategy'):
        sums={name:float(g[name].sum()) for name in ['desired_cny','filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny']}
        summary_rows.append(dict(strategy=arm,**sums,filled_fraction=sums['filled_cny']/sums['desired_cny'],retained_decisions=int(g.status.str.endswith('_retain_actual').sum()),
            **{name:int(g[name].sum()) for name in ['used_risk_breach','base_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']}))
    pd.DataFrame(summary_rows).to_csv(args.output/'execution_summary.csv',index=False)
    windows=[('development',FIRST,LAST),('post_warmup_2021_2024','2021-01-01',LAST)]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)]
    metrics=pd.concat([paired_metrics(daily,'passive_weekly',start=a,end=b,label=label) for label,a,b in windows],ignore_index=True);metrics.to_csv(args.output/'metrics.csv',index=False)
    expected=pd.read_csv(args.comparator/'daily.csv');expected=expected.loc[expected.strategy.isin(['oldalpha_guarded','passive_weekly'])].copy();expected['strategy']=expected.strategy.replace({'oldalpha_guarded':'raw_old_guarded'})
    actual=pd.read_csv(args.output/'daily.csv');actual=actual.loc[actual.strategy.isin(['raw_old_guarded','passive_weekly'])];keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),expected.sort_values(keys).reset_index(drop=True),check_exact=True)
    for path,value in pins.items():assert digest(Path(path))==value,'Input source changed: '+path
    summary=dict(holdout_accessed=False,raw_control_and_passive_exact=True,input_sha256=pins,days=daily.trade_date.nunique(),decisions=len(days),
        status_counts=dec.status.value_counts().to_dict(),private_plan_sha256=digest(private/'plans.parquet'),
        output_sha256={p.name:digest(p) for p in args.output.iterdir() if p.is_file()})
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(metrics.loc[metrics.window.eq('development')].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PROJECT/'analysis/csi1000-oldsignal-refinement-20261210-v1')
    p.add_argument('--alpha',type=Path,default=PROJECT/'data/old-alpha-refinement-20261210-v1')
    p.add_argument('--scaler',type=Path,default=PROJECT/'analysis/mature-oldsignal-risk-scale-20261210-v1')
    p.add_argument('--risk',type=Path,default=PROJECT/'data/fresh-adjusted-risk-20261210-v5')
    p.add_argument('--panel',type=Path,default=PROJECT/'data/causal-adjusted-quotes-20261210-v1')
    p.add_argument('--baseline',type=Path,default=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7')
    p.add_argument('--comparator',type=Path,default=PROJECT/'analysis/csi1000-alpha-allocation-20261210-v3')
    run(p.parse_args())
