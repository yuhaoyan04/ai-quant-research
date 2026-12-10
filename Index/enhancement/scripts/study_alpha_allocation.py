"""Fixed two-alpha by three-allocation conditional development experiment.

Run with PYTHONPATH=Index/replication/src:Index/enhancement/scripts.
Reconstructed benchmark availability is unverified; results are conditional research.
"""
import argparse
from dataclasses import asdict
import json
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from index_build.execution_costs import CostModel, execute_funded, public_rates
from index_build.retrospective import paired_metrics
from index_build.sources import digest
from research_csi1000_optimizer import ranked, solve_target, price_limit_fraction
from study_retrospective_enhancement import dated_risk, RISK
from export_factor_covariance import loadings
from build_factor_risk import PROJECT
from sweep_index_enhancement import PANEL

FIRST, LAST = '2020-01-01', '2024-12-31'
ARMS = ('passive_weekly','old_exact','newalpha_oldcost','oldalpha_freshcost','newalpha_freshcost','oldalpha_guarded','newalpha_guarded')
from guarded_impact_optimizer import solve_guarded


from study_adjusted_weekly import market_inputs,score_vectors,daily_market

def run(args):
    if args.output.exists():
        raise FileExistsError('Choose a fresh immutable study destination')
    args.output.mkdir(parents=True)
    baseline_manifest=PROJECT/'analysis'/args.baseline.name/'manifest.json'
    baseline_manifest_sha256=digest(baseline_manifest)
    source_sha256=digest(Path(__file__))
    guard_source=Path(__file__).with_name('guarded_impact_optimizer.py');guard_pin=digest(guard_source)
    legacy_helper=Path(__file__).with_name('study_adjusted_weekly.py');legacy_helper_pin=digest(legacy_helper)
    alpha_manifest=PROJECT/'analysis'/args.alpha_package.name/'manifest.json';risk_manifest=PROJECT/'analysis'/args.risk_package.name/'manifest.json'
    alpha_pin=digest(alpha_manifest);risk_pin=digest(risk_manifest)
    alpha_file=args.alpha_package/'scores.parquet';risk_file=args.risk_package/'risk_contexts.pkl'
    am=json.loads(alpha_manifest.read_text());rm=json.loads(risk_manifest.read_text())
    if digest(alpha_file)!=am['scores_sha256'] or digest(risk_file)!=rm['private_interfaces']['risk_contexts']['sha256']:
        raise ValueError('Alpha/risk payloads do not match pinned manifests')
    if am['basket_source_sha256']!=digest(args.baseline/'weekly_benchmark.parquet'):
        raise ValueError('Alpha package used a different benchmark basket')
    risk_protocol_path=risk_manifest.parent/'protocol.json'
    if digest(risk_protocol_path)!=rm['files_sha256']['protocol.json']:
        raise ValueError('Risk source protocol changed')
    risk_protocol=json.loads(risk_protocol_path.read_text())
    factor_names=rm['factor_names']
    if 'value' in factor_names or not rm['financial_value_exposure_excluded'] or not risk_protocol['financial_value_exposure_excluded']:
        raise ValueError('Fresh risk still contains uncertified financial value channel')
    alpha_table=pd.read_parquet(alpha_file)
    alpha_table['trade_date']=alpha_table.trade_date.astype(str)
    alpha_table['signal_date']=alpha_table.signal_date.astype(str)
    alphas={d:g.set_index('security_id',verify_integrity=True) for d,g in alpha_table.groupby('trade_date')}
    with risk_file.open('rb') as stream: fresh=pickle.load(stream)
    cfg = json.loads((PROJECT / 'config/research-v1.json').read_text())
    cfg['signals']['forecast_horizon_sessions'] = 5
    cfg['construction']['score_expected_return_scale_per_horizon'] = .0025
    cfg['construction']['equity_constraints']['annualized_tracking_error_limit'] = .008
    model = CostModel(add_exchange_fees=True)
    protocol = dict(baseline_manifest_path=str(baseline_manifest), baseline_manifest_sha256=baseline_manifest_sha256, scope='conditional_retrospective_weekly_development', first=FIRST, last=LAST,
        arms=ARMS,guarded_optimizer_sha256=guard_pin,legacy_helper_sha256=legacy_helper_pin,
        alpha_manifest_path=str(alpha_manifest),risk_manifest_path=str(risk_manifest), alpha_manifest_sha256=alpha_pin,risk_manifest_sha256=risk_pin,
        allocation_design='two alpha variants crossed with legacy risk/current cost, fresh risk/current cost, fresh risk/guarded exact impact',
        guarded_budgets=dict(active_share=.04,name=.004,beta_style=.04,industry=.016,forecast_te=.0064,cash_max=.005),
        guarded_margin_basis='20% engineering reserve against previously observed execution/overnight drift, not performance optimization',
        numerical_retry_protocol='exact two-SOC impact epigraph equivalent to original PowerCone(2/3), same financial objective/constraints; first certified solution at default,False-.99,False-.95,True-.95,False-.9; primal/dual<=1e-7 and raw_scaled_gap/1e4<=1e-8 NAV (10 CNY at 1bn)',
        whole_te_definition='post-fill forecast TE from prior risk context; not forward realized return volatility',
        main_beta_constraint='legacy standardized style in all six arms; fresh raw beta reported separately',
        fixed_before_evaluation=True, parameter_search=False, training='alpha package matured-label calibration only; allocation no retraining',
        signal='old equal price-rank blend versus one predeclared causal alpha package expected_alpha',
        availability_gate='available_date <= immediately following exchange session; exclude delayed fields from rolling windows',
        coverage_minimum=.8, signal_lag_sessions=1, capital_cny=1_000_000_000,
        constraints=cfg['construction']['equity_constraints'], active_share_cap=.05,
        budget_basis='Reuse prior frozen weekly policy 5% active share and 0.8% forecast TE; research budget, not selected optimal values',
        execution='prior-close frozen adjusted-share quantities; fractional funded open, limit blocks; min(5% prior ADV,5% realized day volume*open)',
        capacity='daily volume proxy, not verified opening auction capacity; unknown ST status blocks execution', costs=asdict(model),
        risk='legacy control plus fresh fixed risk package from finalized adjusted returns; standardized beta-style constraint kept common',
        missing_held_return='carry unresolved last mark; report missing and residual equity NAV (zero-value loss bound); no account certification',
        realized_constraint_coverage='whole_* and postfill_forecast fields cover all actually held stocks plus cash; legacy_partial_* fields cover current benchmark only; stale exposures explicitly reported',
        fresh_source_scope='Fresh F/D excludes unverified PB/value channel; industry/size and reused dated momentum loadings remain declared historical proxy assumptions. Legacy F/D controls retain source limitations; legacy beta is price-only and common across six cells',
        forecast_alpha_scale=.0025, forecast_horizon=5,
        benchmark_publication_before_order_verified=False, formal_trading_admission=False,
        reference='matched same-calendar same-fee same-capacity passive_weekly proxy portfolio',
        dividends='reference-price proxy only; no physical account entitlement certification',
        holdout_accessed=False, reserved_partitions_opened=0,
        multiplicity='all six fixed active variants reported; previously viewed development years; Holm within six cells; no new holdout')
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    basket = pd.read_parquet(args.baseline / 'weekly_benchmark.parquet')
    basket = basket.loc[basket.trade_date.between(FIRST, LAST)].copy()
    days = sorted(basket.trade_date.unique())
    ids = pd.Index(sorted(basket.security_id.unique()))
    calendar = pd.Index(pd.read_csv(PANEL/'calendar.csv', dtype=str).trade_date)
    names, risks, covs, risk_dates = dated_risk(days, calendar)
    print(f'Risk ready: {len(days)} decisions', flush=True)
    data, grids, hashes = market_inputs(args.panel, ids)
    byday = dict(iter(data.loc[data.trade_date.between(FIRST, LAST)].groupby('trade_date', sort=True)))
    contexts, coverage = {}, []
    style_carry=pd.Series(dtype=float)
    for day, block in basket.groupby('trade_date', sort=True):
        block = block.sort_values('security_id')
        ix = pd.Index(block.security_id)
        rawrisk = risks[day].reindex(block.instrument_id)
        if (rawrisk.security_id.to_numpy() != ix.to_numpy()).any() or not rawrisk.exposure_date.lt(day).all():
            raise ValueError(f'Risk identity/timing mismatch: {day}')
        stamp = calendar[calendar.get_loc(day)-1]
        raw = {key: grid.loc[stamp].reindex(ix) for key, grid in grids.items()}
        minimum = min(raw[k].notna().mean() for k in ('momentum', 'reversal', 'lowvol'))
        h = rawrisk.industry.to_numpy()[:,None] == np.array([n.removeprefix('industry_') for n in names if n.startswith('industry_')])
        exposure = loadings(rawrisk, names)
        beta = rawrisk.beta.to_numpy(float)  # archived lagged standardized beta style, no future-union market
        eig, vec = np.linalg.eigh(covs[day])
        root = (np.sqrt(eig.clip(0))[:,None]*vec.T) @ exposure.T
        fr=fresh[day];fid=pd.Index(fr['ids'])
        if list(fr['factor_names'])!=factor_names or fr['root'].shape[0]!=len(factor_names):
            raise ValueError('Fresh risk factor labels/loadings differ from approved price-only contract')
        if str(fr['risk_date'])[:10]!=stamp or not str(fr['signal_date'])[:10]<stamp:
            raise ValueError('Fresh risk context timing mismatch')
        if 'beta_style' not in fr or 'beta_style_stale' not in fr:
            raise ValueError('Fresh risk lacks the common archived beta style contract')
        fr['beta_style_missing']=~np.isfinite(fr['beta_style'])
        fresh_loc=fid.get_indexer(ix)
        if (fresh_loc<0).any() or not np.allclose(fr['beta_style'][fresh_loc],beta,atol=1e-12,rtol=0):
            raise ValueError('Fresh beta style differs from the old exact control')
        alpha_rows=alphas[day].reindex(ix)
        if not alpha_rows.signal_date.eq(stamp).all() or not np.isfinite(alpha_rows.expected_alpha).all():
            raise ValueError('Alpha rows missing, nonfinite, or wrong timing')
        if (np.abs(alpha_rows.legacy_blend.fillna(0).to_numpy()-score_vectors(raw)['blend'])>1e-10).any():
            raise ValueError('Alpha package legacy scores do not exactly reproduce control')
        contexts[day] = dict(ids=ix, b=block.benchmark_weight.to_numpy(float), h=h,
            beta=beta, root=root, d=rawrisk.specific_variance_daily.to_numpy(float),
            scores=score_vectors(raw), expected_alpha=alpha_rows.expected_alpha.to_numpy(float),
            fresh=fr,coverage=minimum, signal_date=stamp)
        coverage.append(dict(trade_date=day, signal_date=stamp, risk_date=risk_dates[day],
            minimum_coverage=minimum, **{k+'_coverage':float(raw[k].notna().mean()) for k in ('momentum','reversal','lowvol')}))
    pd.DataFrame(coverage).to_csv(args.output/'coverage.csv', index=False)
    holds = {s: np.zeros(len(ids)) for s in ARMS}
    cash = dict.fromkeys(ARMS, 1e9)
    ledgers, decisions, books = [], [], []
    for count, day in enumerate(sorted(byday)):
        if day < days[0]:
            continue
        over, intra, buy, sell, observed_cap, missing = daily_market(byday[day], ids)
        stamp = calendar[calendar.get_loc(day)-1]
        adv = grids['adv'].loc[stamp].reindex(ids).fillna(0).to_numpy(float)
        vol = grids['volatility'].loc[stamp].reindex(ids).to_numpy(float)
        capacity = np.minimum(.05*adv, observed_cap)
        if day in contexts:
            present = ids.isin(contexts[day]['ids'])
        for arm in ARMS:
            prior_stock=float(holds[arm].sum());prior_cash=float(cash[arm])
            prev = prior_stock+prior_cash
            missing_weight = holds[arm][missing].sum()/prev
            holding = holds[arm]*over
            opening_stock=float(holding.sum())
            cost, turn = 0., 0.
            buy_cny=sell_cny=fee_cny=0.
            if day in contexts:
                c = contexts[day]; loc = ids.get_indexer(c['ids']); b = c['b']
                current = holds[arm]/prev
                status = 'passive'; w = b.copy()
                guarded=arm.endswith('guarded')
                is_new=arm.startswith('newalpha')
                target_ids=c['ids'];prediction={}
                score=c['scores']['blend']
                expected=c['expected_alpha'] if is_new else None
                fr=c['fresh'];fid=pd.Index(fr['ids'])
                fj=fid.get_indexer(c['ids'])
                if (fj<0).any():raise ValueError('Fresh risk lacks current benchmark')
                if arm != ARMS[0] and c['coverage'] >= .8:
                    stamp_bp, transfer = public_rates(day)
                    base=(model.effective_commission_bp(day)+model.half_spread_bp+transfer)/1e4
                    est=(model.effective_commission_bp(day)+model.half_spread_bp+transfer+stamp_bp/2)/1e4
                    impact=np.divide(.5*vol[loc]*np.sqrt(.01*prev),np.sqrt(adv[loc]),
                        out=np.full(len(loc),.01),where=adv[loc]>0)
                    impact=np.nan_to_num(impact,nan=.01)
                    outside=current.sum()-current[loc].sum()
                    if guarded:
                        target_ids=pd.Index(sorted(set(c['ids'])|set(ids[current>1e-12])))
                        gj=fid.get_indexer(target_ids);gl=ids.get_indexer(target_ids)
                        if (gj<0).any() or fr['beta_style_missing'][gj].any():
                            w=current[gl].copy();status='incomplete_risk_retain_actual'
                        else:
                            full_b=pd.Series(b,index=c['ids']).reindex(target_ids).fillna(0).to_numpy()
                            aa=expected if is_new else .0025*score
                            aa=pd.Series(aa,index=c['ids']).reindex(target_ids).fillna(0).to_numpy()
                            prevq=byday[stamp].set_index('security_id').reindex(target_ids) if stamp in byday else data.loc[data.trade_date.eq(stamp)].set_index('security_id').reindex(target_ids)
                            locked=~(prevq.execution_eligible.astype('boolean').fillna(False).to_numpy(bool)&prevq.is_st.notna().to_numpy())
                            locked |= ~np.isfinite(vol[gl]) | ~np.isfinite(adv[gl]) | (adv[gl]<=0)
                            gv=np.nan_to_num(vol[gl],nan=0.);ga=np.nan_to_num(adv[gl],nan=0.)
                            w,status,prediction=solve_guarded(full_b,current[gl],aa,fr['h'][gj],fr['beta_style'][gj],
                                fr['root'][:,gj],fr['d'][gj],ga,gv,prev,base,stamp_bp/1e4,
                                outside=full_b==0,locked=locked)
                            if w is None:w=current[gl].copy();status+='_retain_actual'
                    else:
                        rroot=c['root'] if arm in ('old_exact','newalpha_oldcost') else fr['root'][:,fj]
                        rd=c['d'] if arm in ('old_exact','newalpha_oldcost') else fr['d'][fj]
                        w,status=solve_target(b,current[loc],outside,score,c['h'],c['beta'],rroot,rd,cfg,
                            'O2',1,active_share_limit=.05,risk_cap=.008,trade_cost=est+impact,expected_alpha=expected)
                        if w is None:w=current[loc].copy();status+='_retain_actual'
                elif arm != ARMS[0]:status='coverage_passive'
                target_loc=ids.get_indexer(target_ids)
                target=np.zeros(len(ids));target[target_loc]=w
                retain = status.endswith('_retain_actual')
                if retain:
                    target = current
                # Freeze adjusted-share quantities at the prior close. Their open
                # value is determined only during execution, never fed to the solver.
                open_nav=holding.sum()+cash[arm]
                frozen_open_target=target*prev*over/open_nav
                plan_ids=pd.Index(sorted(set(c['ids'])|set(ids[target>1e-12])))
                pl=ids.get_indexer(plan_ids);pj=fid.get_indexer(plan_ids)
                plan_a=target[pl]-pd.Series(b,index=c['ids']).reindex(plan_ids).fillna(0).to_numpy()
                planned_cash=1-target.sum()
                plan_complete=bool((pj>=0).all())
                plan_te=float(np.sqrt(252*(np.square(fr['root'][:,pj]@plan_a).sum()+fr['d'][pj]@plan_a**2))) if plan_complete else np.nan
                plan_share=float((np.abs(plan_a).sum()+planned_cash)/2)
                plan_beta=float(fr['beta_style'][pj]@plan_a) if plan_complete else np.nan
                plan_industry=float(np.abs(fr['h'][pj].T@plan_a).max()) if plan_complete else np.nan
                plan_name=float(np.abs(plan_a).max())
                diagnostics = {}
                if retain:
                    frozen_open_target=holding/open_nav
                holding, cash[arm], buys, sells, fees = execute_funded(holding, cash[arm], frozen_open_target, buy, sell,
                    capacity, adv, vol, day=day, model=model, diagnostics=diagnostics)
                fee_cny=float(fees.sum());buy_cny=float(buys.sum());sell_cny=float(sells.sum())
                cost = fee_cny/prev; turn = (buy_cny+sell_cny)/prev/2
                in_basket_target=pd.Series(w,index=target_ids).reindex(c['ids']).fillna(0).to_numpy()
                active = in_basket_target-b
                b_open=b*over[loc]
                b_open=b_open/b_open.sum()
                realized = holding[loc]/(holding.sum()+cash[arm])-b_open
                realized_te=float(np.sqrt(252*(np.square(c['root']@realized).sum()+c['d']@realized**2)))
                outside_weight=float(holding[np.setdiff1d(np.arange(len(ids)),loc)].sum()/(holding.sum()+cash[arm]))
                realized_share=float((np.abs(realized).sum()+outside_weight+cash[arm]/(holding.sum()+cash[arm]))/2)
                eval_ids=pd.Index(sorted(set(c['ids'])|set(ids[holding>1e-8])))
                ej=fid.get_indexer(eval_ids);el=ids.get_indexer(eval_ids)
                complete=bool((ej>=0).all())
                whole_a=holding[el]/(holding.sum()+cash[arm])-pd.Series(b_open,index=c['ids']).reindex(eval_ids).fillna(0).to_numpy()
                whole_te=float(np.sqrt(252*(np.square(fr['root'][:,ej]@whole_a).sum()+fr['d'][ej]@whole_a**2))) if complete else np.nan
                whole_beta=float(fr['beta_style'][ej]@whole_a) if complete else np.nan
                whole_raw_beta=float(fr['beta'][ej]@whole_a) if complete else np.nan
                whole_industry=float(np.abs(fr['h'][ej].T@whole_a).max()) if complete else np.nan
                whole_name=float(np.abs(whole_a).max())
                decisions.append(dict(trade_date=day,strategy=arm,status=status,
                    complete_whole_risk=complete,whole_te=whole_te,whole_beta_style=whole_beta,
                    planned_fresh_te=plan_te,planned_whole_name=plan_name,planned_whole_industry=plan_industry,
                    planned_turnover=float(np.abs(target-current).sum()/2),planned_risk_complete=plan_complete,planned_whole_share=plan_share,planned_whole_beta_style=plan_beta,
                    guarded_solver_te=prediction.get('predicted_te',np.nan),postfill_forecast_te=whole_te,
                    solver_primal_residual=prediction.get('primal_residual',np.nan),solver_dual_residual=prediction.get('dual_residual',np.nan),
                    solver_objective_gap=prediction.get('objective_gap',np.nan),solver_objective_value=prediction.get('objective_value',np.nan),solver_economic_objective_gap=prediction.get('economic_objective_gap',np.nan),solver_numerical_retries=prediction.get('numerical_retries',0),
                    solver_initial_status=prediction.get('initial_status','not_power_solver'),
                    whole_risk_breach=(whole_te>.008+1e-6) if complete else np.nan,whole_share_breach=realized_share>.05+1e-6,
                    whole_name_breach=whole_name>.005+1e-6,whole_industry_breach=(whole_industry>.02+1e-6) if complete else np.nan,
                    whole_beta_breach=(abs(whole_beta)>.05+1e-6) if complete else np.nan,
                    guard_band_risk_breach=whole_te>.0064+1e-6,guard_band_share_breach=realized_share>.04+1e-6,
                    whole_raw_beta=whole_raw_beta,whole_beta_style_new=float(fr['beta_style_new'][ej]@whole_a) if complete else np.nan,
                    whole_industry=whole_industry,whole_name=whole_name,
                    whole_style_stale_weight=float((holding[el]/(holding.sum()+cash[arm]))[fr['beta_style_stale'][ej]].sum()) if complete else np.nan,
                    whole_fresh_stale_weight=float((holding[el]/(holding.sum()+cash[arm]))[fr['stale'][ej]].sum()) if complete else np.nan,
                    guarded_planned_cash=prediction.get('planned_cash',np.nan),guarded_expected_cost=prediction.get('expected_cost',np.nan),
                    legacy_partial_predicted_te=float(np.sqrt(252*(np.square(c['root']@active).sum()+c['d']@active**2))),
                    active_share=float(np.abs(active).sum()/2), legacy_partial_realized_te=realized_te,
                    realized_active_share=realized_share, realized_outside_weight=outside_weight,
                    realized_cash_weight=cash[arm]/(holding.sum()+cash[arm]), legacy_partial_risk_breach=realized_te>.008+1e-6,
                    realized_share_breach=realized_share>.05+1e-6,
                    realized_name_breach=bool((np.abs(realized)>.005+1e-6).any()),
                    realized_industry_breach=bool((np.abs(c['h'].T@realized)>.02+1e-6).any()),
                    realized_beta_breach=bool(abs(c['beta']@realized)>.05+1e-6), **diagnostics))
                books.append(pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=target_ids,target_weight=w)))
            post_trade_stock=float(holding.sum());post_trade_cash=float(cash[arm])
            holds[arm] = holding*intra
            close_stock=float(holds[arm].sum())
            nav = holds[arm].sum()+cash[arm]
            ledgers.append(dict(trade_date=day,strategy=arm,nav=nav,net_return=nav/prev-1,
                prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,opening_stock_cny=opening_stock,
                buy_cny=buy_cny,sell_cny=sell_cny,fees_cny=fee_cny,
                post_trade_stock_cny=post_trade_stock,post_trade_cash_cny=post_trade_cash,close_stock_cny=close_stock,
                overnight_pnl_cny=opening_stock-prior_stock,intraday_pnl_cny=close_stock-post_trade_stock,
                turnover_one_way=turn,cost_fraction=cost,cash_weight=cash[arm]/nav,
                outside_weight=holds[arm][~present].sum()/nav,missing_held_return_weight=missing_weight))
        if count%100 == 0:
            print(day, flush=True)
    daily = pd.DataFrame(ledgers)
    daily.to_csv(args.output/'daily.csv', index=False)
    decision_table=pd.DataFrame(decisions)
    decision_table.to_csv(args.output/'decisions.csv', index=False)
    execution=[]
    for arm,rows in decision_table.groupby('strategy'):
        sums={key:float(rows[key].sum()) for key in ('desired_cny','filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny')}
        execution.append(dict(strategy=arm,**sums,filled_fraction=sums['filled_cny']/sums['desired_cny'] if sums['desired_cny'] else 1.,
            max_outside_weight=float(rows.realized_outside_weight.max()),max_cash_weight=float(rows.realized_cash_weight.max()),
            max_realized_partial_te=float(rows.legacy_partial_realized_te.max()),max_realized_active_share=float(rows.realized_active_share.max()),
            legacy_partial_risk_breach_decisions=int(rows.legacy_partial_risk_breach.sum()),share_breach_decisions=int(rows.realized_share_breach.sum()),
            name_breach_decisions=int(rows.realized_name_breach.sum()),industry_breach_decisions=int(rows.realized_industry_breach.sum()),
            beta_breach_decisions=int(rows.realized_beta_breach.sum()),
            whole_risk_breach_decisions=int(rows.whole_risk_breach.sum()),whole_share_breach_decisions=int(rows.whole_share_breach.sum()),
            whole_name_breach_decisions=int(rows.whole_name_breach.sum()),whole_industry_breach_decisions=int(rows.whole_industry_breach.sum()),
            whole_beta_breach_decisions=int(rows.whole_beta_breach.sum()),complete_whole_risk=bool(rows.complete_whole_risk.all()),
            incomplete_whole_risk_decisions=int((~rows.complete_whole_risk).sum()),max_whole_te=float(rows.whole_te.max()),max_abs_whole_beta_style=float(rows.whole_beta_style.abs().max())))
    pd.DataFrame(execution).to_csv(args.output/'execution_summary.csv',index=False)
    private = PROJECT/'data'/args.output.name
    private.mkdir(exist_ok=False)
    pd.concat(books, ignore_index=True).to_parquet(private/'targets.parquet', index=False)
    windows = [('development', FIRST, LAST),('post_warmup_2021_2024','2021-01-01',LAST)]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)]
    metrics = pd.concat([paired_metrics(daily, ARMS[0], start=a,end=b,label=name) for name,a,b in windows])
    extra=[]
    for label,start,end in windows:
        part=daily.loc[daily.trade_date.between(start,end)]
        wide=part.pivot(index='trade_date',columns='strategy',values='net_return')
        for arm in ARMS:
            ratio=np.r_[1.,np.cumprod((1+wide[arm])/(1+wide[ARMS[0]]))]
            rows=part.loc[part.strategy.eq(arm)]
            ongoing=rows.loc[rows.trade_date.ne(days[0])]
            extra.append(dict(window=label,strategy=arm,
                active_annual_arithmetic=float(252*(wide[arm]-wide[ARMS[0]]).mean()),
                active_max_drawdown=float(-np.min(ratio/np.maximum.accumulate(ratio)-1)),
                ongoing_annual_one_way_turnover=float(252*ongoing.turnover_one_way.mean()),
                maximum_missing_held_return_weight=float(rows.missing_held_return_weight.max())))
    metrics=metrics.merge(pd.DataFrame(extra),on=['window','strategy'],validate='one_to_one')
    metrics.to_csv(args.output/'metrics.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    wide=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    wealth=(1+wide).cumprod()
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    wealth.set_axis(pd.to_datetime(wealth.index)).plot(ax=axes[0])
    ((wealth.div(wealth[ARMS[0]],axis=0)-1)*100).set_axis(pd.to_datetime(wealth.index)).plot(ax=axes[1])
    axes[0].set_ylabel('Net wealth, initial=1')
    axes[1].set_ylabel('Wealth relative to matched passive (%)')
    axes[0].set_title('CSI 1000 causal alpha / allocation factorial, 2020–2024 development; CNY 1bn')
    fig.tight_layout();fig.savefig(args.output/'comparison.png',dpi=150);plt.close(fig)
    hashes.update({str(legacy_helper):legacy_helper_pin,str(guard_source):guard_pin,str(alpha_manifest):alpha_pin,str(risk_manifest):risk_pin,str(alpha_file):digest(alpha_file),str(risk_file):digest(risk_file)})
    hashes.update({str(args.baseline/'weekly_benchmark.parquet'):digest(args.baseline/'weekly_benchmark.parquet'),
        str(args.panel/'manifest.json'):digest(args.panel/'manifest.json'),str(Path(__file__)):digest(Path(__file__))})
    hashes.update({str(RISK/f'stock_risk/{year}.parquet'):digest(RISK/f'stock_risk/{year}.parquet') for year in range(2019,2025)})
    hashes.update({str(RISK/name):digest(RISK/name) for name in ('manifest.json','fit_diagnostics.csv')})
    risk_covariance_sha256={day:hashlib.sha256(np.asarray(cov).tobytes()).hexdigest() for day,cov in covs.items()}
    if digest(Path(__file__)) != source_sha256 or digest(baseline_manifest)!=baseline_manifest_sha256 or digest(alpha_manifest)!=alpha_pin or digest(risk_manifest)!=risk_pin or digest(guard_source)!=guard_pin or digest(legacy_helper)!=legacy_helper_pin:
        raise ValueError('Source code or baseline manifest changed during the run')
    hashes[str(baseline_manifest)]=baseline_manifest_sha256
    summary = dict(risk_covariance_sha256=risk_covariance_sha256, private_targets_sha256=digest(private/'targets.parquet'), protocol_sha256=digest(args.output/'protocol.json'),inputs_sha256=hashes,
        output_sha256={p.name:digest(p) for p in args.output.iterdir() if p.is_file()},
        days=daily.trade_date.nunique(),decisions=len(days),holdout_accessed=False,
        missing_held_return_max=float(daily.missing_held_return_weight.max()),
        residual_valuation_exposure=daily.groupby('strategy').agg(
            max_missing_held_weight=('missing_held_return_weight','max'),max_outside_weight=('outside_weight','max'),
            terminal_outside_weight=('outside_weight','last'),terminal_cash_weight=('cash_weight','last')).to_dict(orient='index'),
        solver_status_counts=pd.DataFrame(decisions).status.value_counts().to_dict())
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(metrics.loc[metrics.window.eq('development')].to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--panel',type=Path,default=PROJECT/'data/causal-adjusted-quotes-20261210-v1')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--alpha-package',type=Path,default=PROJECT/'data/csi1000-causal-alpha-20261210-v1')
    p.add_argument('--risk-package',type=Path,default=PROJECT/'data/fresh-adjusted-risk-20261210-v5')
    run(p.parse_args())

if __name__=='__main__':
    main()
