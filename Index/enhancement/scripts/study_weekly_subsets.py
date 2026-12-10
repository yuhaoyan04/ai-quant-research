"""Three fixed price scores crossed with diffuse/industry-subset guarded allocation."""
import argparse,json,pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from study_adjusted_weekly import PROJECT,market_inputs,daily_market
from guarded_impact_optimizer import solve_guarded
from subset_impact_optimizer import solve_subset
from index_build.execution_costs import CostModel,public_rates,execute_funded
from index_build.retrospective import paired_metrics
from index_build.sources import digest
import index_build.execution_costs as cost_source
import index_build.retrospective as stats_source
import research_csi1000_optimizer as limit_source

ARMS=('passive_weekly','momentum_diffuse','momentum_subset','trend_diffuse','trend_subset','causal_diffuse','causal_subset')
FIRST,LAST='2020-01-01','2024-12-31'


def run(args):
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True);private=PROJECT/'data'/args.output.name;private.mkdir(exist_ok=False)
    score_public=PROJECT/'analysis'/args.scores.name;risk_public=PROJECT/'analysis'/args.risk.name
    frozen_alpha_path=PROJECT/'data/csi1000-rank-alpha-fixedscale-20261210-v2/scores.parquet'
    files=[args.scores/'scores.parquet',score_public/'manifest.json',args.risk/'risk_contexts.pkl',risk_public/'manifest.json',
        risk_public/'protocol.json',args.baseline/'weekly_benchmark.parquet',PROJECT/'analysis'/args.baseline.name/'manifest.json',
        args.comparator/'manifest.json',frozen_alpha_path,args.panel/'manifest.json',Path(cost_source.__file__),Path(stats_source.__file__),Path(limit_source.__file__),Path(__file__),Path(__file__).with_name('guarded_impact_optimizer.py'),
        Path(__file__).with_name('subset_impact_optimizer.py'),Path(__file__).with_name('study_adjusted_weekly.py')]
    pins={str(p):digest(p) for p in files}
    sm=json.loads((score_public/'manifest.json').read_text());rm=json.loads((risk_public/'manifest.json').read_text())
    assert digest(args.risk/'risk_contexts.pkl')==rm['private_interfaces']['risk_contexts']['sha256']
    assert rm['financial_value_exposure_excluded'] and 'value' not in rm['factor_names']
    # Producer score payload schema is independently pinned; exact field name may be source-specific.
    assert digest(args.scores/'scores.parquet')==sm['scores_sha256']
    protocol=dict(scope='Prespecified observed-development 3-score x 2-allocation experiment, not a new holdout',
        first=FIRST,last=LAST,arms=ARMS,signals=['industry-centered momentum','industry-centered trend stability','frozen causal_blend'],
        score_scale=.0025,selection='ceil(20% of finite scores) in each prior industry, stable security-ID ties; no size or liquidity selection filter',
        warmup='Original first 15 decisions: all alpha inputs zero and subset mask disabled; archive selections but mask_applied=false',
        mask_domain='Current 1000 benchmark constituents only. Outside holdings retain original no-new-buy upper bound and cost/ADV reduction policy.',
        mask_stages='Strict a<=0 for nonselected current members first; on any uncertified failure retry carry a<=max(0,current-b). Carry failure is not proof of economic infeasibility. Carry cannot buy inherited overweight.',
        member_underweight='May buy toward benchmark; initial passive establishment remains feasible.',
        lock_scope='Previous-quote optimizer locks apply to active arms only; passive uses original current-day funded execution permissions. Private state coverage includes every positive prior/post holding.',
        budgets=dict(active_share=.04,name=.004,industry=.016,beta_style=.04,postfill_forecast_te=.0064,cash_max=.005,turnover=.15),
        costs='Same dated funded fees, spread, exact SOC impact and 5% prior ADV/realized-day volume proxy as frozen diffuse',
        capital_cny=1e9,workers=3,parameter_search=False,holdout_accessed=False,formal_trading_admission=False,
        risk_scope='fresh v5 F/D without value; industry/size/momentum are declared dated proxies; legacy price-beta constraint common',
        source_pins=pins,comparator='causal_diffuse must reproduce frozen newrank_guarded including every daily ledger field')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    scores=pd.read_parquet(args.scores/'scores.parquet');scores['trade_date']=scores.trade_date.astype(str);scores['signal_date']=scores.signal_date.astype(str)
    assert not scores.duplicated(['trade_date','security_id']).any()
    byscore={d:g.set_index('security_id',verify_integrity=True) for d,g in scores.groupby('trade_date')}
    basket=pd.read_parquet(args.baseline/'weekly_benchmark.parquet');basket=basket.loc[basket.trade_date.between(FIRST,LAST)]
    ids=pd.Index(sorted(basket.security_id.unique()));days=sorted(basket.trade_date.unique())
    with (args.risk/'risk_contexts.pkl').open('rb') as stream:risks=pickle.load(stream)
    frozen_alpha=pd.read_parquet(frozen_alpha_path);frozen_alpha['trade_date']=frozen_alpha.trade_date.astype(str)
    frozen_alpha={d:g.set_index('security_id').expected_alpha for d,g in frozen_alpha.groupby('trade_date')}
    data,grids,market_pins=market_inputs(args.panel,ids);pins.update(market_pins)
    all_byday={d:g.set_index('security_id',verify_integrity=True) for d,g in data.groupby('trade_date')}
    sessions=pd.Index(sorted(all_byday));contexts={}
    for day,block in basket.groupby('trade_date',sort=True):
        block=block.sort_values('security_id');ix=pd.Index(block.security_id);sc=byscore[day].reindex(ix)
        stamp=sessions[sessions.get_loc(day)-1];fr=risks[day]
        assert sc.signal_date.eq(stamp).all() and str(fr['risk_date'])[:10]==stamp and str(fr['signal_date'])[:10]<stamp
        assert list(fr['factor_names'])==rm['factor_names']
        assert sc.warmup.nunique()==1
        csignal=.0025*sc.score_causal.to_numpy(float)
        if bool(sc.warmup.iat[0]):csignal=np.zeros(len(ix))
        assert np.array_equal(csignal,frozen_alpha[day].reindex(ix).to_numpy()),'Causal control alpha differs'
        fi=pd.Index(fr['ids']).get_indexer(ix);assert (fi>=0).all()
        labels=np.asarray(fr['industry_names'])[fr['h'][fi].argmax(axis=1)]
        assert np.array_equal(sc.industry.astype(str).to_numpy(),labels),'Industry mapping differs'
        contexts[day]=dict(ids=ix,b=block.benchmark_weight.to_numpy(float),sc=sc,stamp=stamp,fr=fr,warm=bool(sc.warmup.iat[0]))
    assert sum(c['warm'] for c in contexts.values())==15
    print('Preflight:',len(days),'decisions, immutable inputs ready',flush=True)
    model=CostModel(add_exchange_fees=True);holds={a:np.zeros(len(ids)) for a in ARMS};cash=dict.fromkeys(ARMS,1e9)
    daily=[];decision_rows=[];plans=[]

    def target(arm,c,adv,vol):
        prior_stock=float(holds[arm].sum());prev=prior_stock+float(cash[arm]);current=holds[arm]/prev
        ix=c['ids'];fr=c['fr'];fid=pd.Index(fr['ids']);loc=ids.get_indexer(ix);b=c['b']
        selected_current=np.zeros(len(ix),bool);score_name=arm.split('_')[0] if arm!='passive_weekly' else 'causal'
        if arm!='passive_weekly':selected_current=c['sc']['selected_'+score_name].to_numpy(bool)
        ti=pd.Index(sorted(set(ix)|set(ids[current>1e-12]))) if arm!='passive_weekly' else ix
        gl=ids.get_indexer(ti);gj=fid.get_indexer(ti);assert (gj>=0).all()
        full_b=pd.Series(b,index=ix).reindex(ti).fillna(0).to_numpy();sel=pd.Series(selected_current,index=ix).reindex(ti).astype('boolean').fillna(False).to_numpy(bool)
        prevq=all_byday[c['stamp']].reindex(ti)
        locked=~(prevq.execution_eligible.astype('boolean').fillna(False).to_numpy(bool)&prevq.is_st.notna().to_numpy())
        locked |= ~np.isfinite(vol[gl])|~np.isfinite(adv[gl])|(adv[gl]<=0)
        proof={};strict='not_attempted';carry=False;applied=arm.endswith('subset') and not c['warm'];policy='disabled' if c['warm'] else 'diffuse'
        if arm=='passive_weekly':w=full_b;status='passive'
        else:
            alpha=.0025*c['sc']['score_'+score_name].fillna(0).to_numpy(float)
            if c['warm']:alpha=np.zeros(len(ix))
            alpha=pd.Series(alpha,index=ix).reindex(ti).fillna(0).to_numpy()
            stamp_bp,transfer=public_rates(c['day']);base=(model.effective_commission_bp(c['day'])+model.half_spread_bp+transfer)/1e4
            kw=dict(b=full_b,current=current[gl],alpha=alpha,h=fr['h'][gj],beta=fr['beta_style'][gj],root=fr['root'][:,gj],d=fr['d'][gj],
                adv=np.nan_to_num(adv[gl],nan=0.),vol=np.nan_to_num(vol[gl],nan=0.),nav=prev,base_fee=base,stamp_fee=stamp_bp/1e4,outside=full_b==0,locked=locked)
            if applied:
                policy='strict';w,status,proof=solve_subset(**kw,selection_mask=sel,mask_policy='strict');strict=status
                if w is None:
                    carry=True;policy='carry';w,status,proof=solve_subset(**kw,selection_mask=sel,mask_policy='carry')
                    status='carry_'+status
            else:w,status,proof=solve_guarded(**kw)
            if w is None:w=current[gl].copy();status+='_retain_actual'
        tg=np.zeros(len(ids));tg[gl]=w
        if status.endswith('_retain_actual'):tg=current.copy()
        return dict(target=tg,prior=prev,current=current,ids=ti,gl=gl,gj=gj,b=full_b,selected=sel,locked=locked,proof=proof,
            status=status,strict_status=strict,carry=carry,applied=applied,policy=policy,fr=fr)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for count,day in enumerate(sessions[(sessions>=days[0])&(sessions<=LAST)]):
            q=all_byday[day].reset_index();over,intra,buy_allowed,sell_allowed,observed_cap,missing=daily_market(q,ids)
            stamp=sessions[sessions.get_loc(day)-1]
            adv=grids['adv'].loc[stamp].reindex(ids).fillna(0).to_numpy(float);vol=grids['volatility'].loc[stamp].reindex(ids).to_numpy(float)
            capacity=np.minimum(.05*adv,observed_cap)
            if day in contexts:
                c=contexts[day];c['day']=day;present=ids.isin(c['ids'])
                jobs={a:pool.submit(target,a,c,adv,vol) for a in ARMS}
                targets={a:jobs[a].result() for a in ARMS}
            for arm in ARMS:
                prior_stock=float(holds[arm].sum());prior_cash=float(cash[arm]);prev=prior_stock+prior_cash
                missing_weight=holds[arm][missing].sum()/prev;holding=holds[arm]*over;opening_stock=float(holding.sum())
                buy_cny=sell_cny=fee_cny=turn=cost=0.
                if day in contexts:
                    r=targets[arm];tg=r['target'];open_nav=holding.sum()+cash[arm];frozen=tg*prev*over/open_nav
                    if r['status'].endswith('_retain_actual'):frozen=holding/open_nav
                    diagnostics={};holding,cash[arm],buys,sells,fees=execute_funded(holding,cash[arm],frozen,buy_allowed,sell_allowed,capacity,adv,vol,day=day,model=model,diagnostics=diagnostics)
                    buy_cny=float(buys.sum());sell_cny=float(sells.sum());fee_cny=float(fees.sum());cost=fee_cny/prev;turn=(buy_cny+sell_cny)/prev/2
                    c=contexts[day];fr=c['fr'];fid=pd.Index(fr['ids']);ix=c['ids'];bl=ids.get_indexer(ix);b=c['b'];b_open=b*over[bl];b_open/=b_open.sum()
                    pi=pd.Index(sorted(set(r['ids'])|set(ids[holding>0])|set(ids[holds[arm]>0])));pl=ids.get_indexer(pi);pj=fid.get_indexer(pi);assert (pj>=0).all()
                    pb=pd.Series(b,index=ix).reindex(pi).fillna(0).to_numpy();pbo=pd.Series(b_open,index=ix).reindex(pi).fillna(0).to_numpy()
                    selected=pd.Series(c['sc']['selected_'+(arm.split('_')[0] if arm!='passive_weekly' else 'causal')].to_numpy(bool),index=ix).reindex(pi).astype('boolean').fillna(False).to_numpy(bool)
                    previous=all_byday[c['stamp']].reindex(pi)
                    locked=~(previous.execution_eligible.astype('boolean').fillna(False).to_numpy(bool)&previous.is_st.notna().to_numpy())
                    locked |= ~np.isfinite(vol[pl])|~np.isfinite(adv[pl])|(adv[pl]<=0)
                    current=r['current'][pl];plan=tg[pl];postnav=holding.sum()+cash[arm];post=holding[pl]/postnav;cur_open=holds[arm][pl]*over[pl]/open_nav
                    a=plan-pb;actual=post-pbo;pa_cash=1-tg.sum();actual_cash=cash[arm]/postnav
                    planned_te=float(np.sqrt(252*(np.square(fr['root'][:,pj]@a).sum()+fr['d'][pj]@a**2)))
                    te=float(np.sqrt(252*(np.square(fr['root'][:,pj]@actual).sum()+fr['d'][pj]@actual**2)))
                    share=float((np.abs(actual).sum()+actual_cash)/2);beta=float(fr['beta_style'][pj]@actual);industry=float(np.abs(fr['h'][pj].T@actual).max());name=float(np.abs(actual).max())
                    domain=(pb>0)&~selected;inherited=domain&(current>pb+1e-6);allow=np.maximum(pb,current)
                    planned_increase=np.maximum(plan-allow,0)[domain];actual_order_increase=np.maximum(holding[pl]-allow*prev*over[pl],0)[domain]
                    proof=r['proof'];decision_rows.append(dict(trade_date=day,strategy=arm,status=r['status'],strict_status=r['strict_status'],carry_attempted=r['carry'],
                        mask_applied=r['applied'],mask_policy=r['policy'],selected_count=int(c['sc']['selected_'+(arm.split('_')[0] if arm!='passive_weekly' else 'causal')].sum()),
                        inherited_nonselected_active_weight=float(np.maximum(current-pb,0)[domain].sum()),inherited_nonselected_active_cny=float(np.maximum(current-pb,0)[domain].sum()*prev),
                        target_nonselected_positive_weight=float(np.maximum(a,0)[domain].sum()),target_nonselected_positive_max=float(np.maximum(a,0)[domain].max()) if domain.any() else 0.,
                        nonselected_existing_overweight_increase_max=float(planned_increase.max()) if domain.any() else 0.,
                        inherited_nonselected_buy_cny=float(buys[pl][inherited].sum()),nonselected_new_overweight_order_cny=float(actual_order_increase.sum()),
                        postfill_nonselected_positive_weight=float(np.maximum(actual,0)[domain].sum()),
                        postopen_nonselected_overweight_increase=float(np.maximum(actual-np.maximum(cur_open-pbo,0),0)[domain].sum()),
                        planned_fresh_te=planned_te,planned_whole_share=float((np.abs(a).sum()+pa_cash)/2),planned_whole_name=float(np.abs(a).max()),
                        planned_whole_industry=float(np.abs(fr['h'][pj].T@a).max()),planned_whole_beta_style=float(fr['beta_style'][pj]@a),planned_turnover=float(np.abs(tg-r['current']).sum()/2),
                        guarded_planned_cash=proof.get('planned_cash',np.nan),guarded_expected_cost=proof.get('expected_cost',np.nan),
                        solver_primal_residual=proof.get('primal_residual',np.nan),solver_dual_residual=proof.get('dual_residual',np.nan),solver_economic_objective_gap=proof.get('economic_objective_gap',np.nan),
                        solver_numerical_retries=proof.get('numerical_retries',0),postfill_forecast_te=te,whole_te=te,whole_share=share,whole_beta_style=beta,whole_industry=industry,whole_name=name,
                        whole_raw_beta=float(fr['beta'][pj]@actual),outside_weight=float(post[pb==0].sum()),cash_weight=actual_cash,
                        whole_risk_breach=te>.008+1e-6,whole_share_breach=share>.05+1e-6,whole_name_breach=name>.005+1e-6,whole_industry_breach=industry>.02+1e-6,whole_beta_breach=abs(beta)>.05+1e-6,**diagnostics))
                    plans.append(pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=pi,benchmark_weight=pb,current_weight=current,target_weight=plan,
                        selected=selected,locked=locked,optimizer_lock_applies=arm!='passive_weekly',outside=pb==0,mask_applied=r['applied'],mask_policy=r['policy'],postfill_weight=post,benchmark_open_weight=pbo,
                        current_open_weight=cur_open,buy_cny=buys[pl],sell_cny=sells[pl],
                        prior_adv_cny=adv[pl],prior_volatility=vol[pl],prior_nav_cny=prev)))
                post_stock=float(holding.sum());post_cash=float(cash[arm]);holds[arm]=holding*intra;close_stock=float(holds[arm].sum());nav=holds[arm].sum()+cash[arm]
                daily.append(dict(trade_date=day,strategy=arm,nav=nav,net_return=nav/prev-1,prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,opening_stock_cny=opening_stock,
                    buy_cny=buy_cny,sell_cny=sell_cny,fees_cny=fee_cny,post_trade_stock_cny=post_stock,post_trade_cash_cny=post_cash,close_stock_cny=close_stock,
                    overnight_pnl_cny=opening_stock-prior_stock,intraday_pnl_cny=close_stock-post_stock,turnover_one_way=turn,cost_fraction=cost,cash_weight=cash[arm]/nav,
                    outside_weight=holds[arm][~present].sum()/nav,missing_held_return_weight=missing_weight))
            if count%100==0:print(day,flush=True)
    daily=pd.DataFrame(daily);dec=pd.DataFrame(decision_rows)
    daily.to_csv(args.output/'daily.csv',index=False);dec.to_csv(args.output/'decisions.csv',index=False)
    pd.concat(plans,ignore_index=True).to_parquet(private/'plans.parquet',index=False)
    execution=[]
    for arm,g in dec.groupby('strategy'):
        sums={k:float(g[k].sum()) for k in ['desired_cny','filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny']}
        execution.append(dict(strategy=arm,**sums,filled_fraction=sums['filled_cny']/sums['desired_cny'],carry_decisions=int(g.carry_attempted.sum()),
            retained_decisions=int(g.status.str.endswith('_retain_actual').sum()),mask_applied_decisions=int(g.mask_applied.sum()),
            max_nonselected_increase=float(g.nonselected_existing_overweight_increase_max.max()),max_inherited_buy_cny=float(g.inherited_nonselected_buy_cny.max()),
            **{k:int(g[k].sum()) for k in ['whole_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']}))
    pd.DataFrame(execution).to_csv(args.output/'execution_summary.csv',index=False)
    windows=[('development',FIRST,LAST),('post_warmup_2021_2024','2021-01-01',LAST)]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)]
    metrics=pd.concat([paired_metrics(daily,'passive_weekly',start=a,end=b,label=label) for label,a,b in windows],ignore_index=True)
    metrics.to_csv(args.output/'metrics.csv',index=False)
    prior=pd.read_csv(args.comparator/'daily.csv');expected=prior.loc[prior.strategy.isin(['passive_weekly','newrank_guarded'])].copy();expected['strategy']=expected.strategy.replace({'newrank_guarded':'causal_diffuse'})
    keys=['trade_date','strategy'];actual=pd.read_csv(args.output/'daily.csv');actual=actual.loc[actual.strategy.isin(['passive_weekly','causal_diffuse'])]
    pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),expected.sort_values(keys).reset_index(drop=True),check_exact=True)
    for path,value in pins.items():
        if digest(Path(path))!=value:raise AssertionError('Frozen input changed: '+path)
    summary=dict(holdout_accessed=False,causal_diffuse_and_passive_exact=True,input_sha256=pins,private_plan_sha256=digest(private/'plans.parquet'),
        decisions=len(days),days=daily.trade_date.nunique(),status_counts=dec.status.value_counts().to_dict(),
        output_sha256={p.name:digest(p) for p in args.output.iterdir() if p.is_file()})
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(metrics.loc[metrics.window.eq('development')].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PROJECT/'analysis/csi1000-weekly-subsets-20261210-v1')
    p.add_argument('--scores',type=Path,default=PROJECT/'data/csi1000-industry-subsets-20261210-v1')
    p.add_argument('--risk',type=Path,default=PROJECT/'data/fresh-adjusted-risk-20261210-v5')
    p.add_argument('--panel',type=Path,default=PROJECT/'data/causal-adjusted-quotes-20261210-v1')
    p.add_argument('--baseline',type=Path,default=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7')
    p.add_argument('--comparator',type=Path,default=PROJECT/'analysis/csi1000-newrank-guarded-20261210-v2')
    run(p.parse_args())
