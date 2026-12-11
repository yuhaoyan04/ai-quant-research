"""Frozen HGB forecast consensus and coordinate-box allocation with exact source controls."""
import argparse,json,pickle,traceback,multiprocessing as mp
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from study_adjusted_weekly import PROJECT,market_inputs,daily_market
from consensus_impact_optimizer import solve_consensus
from study_fast_risk_portfolios import seal_arrays,scale_risk,scale_contexts_from_frame,lane_fit_date
from index_build.execution_costs import CostModel,public_rates,execute_funded
from index_build.retrospective import paired_metrics
from index_build.sources import digest
import index_build.execution_costs as cost_source
import index_build.retrospective as stats_source
import research_csi1000_optimizer as limit_source

SHAPES=('hgb_cardinal','hgb_blend_cubic')
NEW=('hgb_mean_fast20','hgb_mean_fast60','hgb_box_fast20','hgb_box_fast60')
HALF_LIFE={a:int(a.rsplit('_fast',1)[1]) for a in NEW}
MODEL_LANES=set(NEW)
CONTROL_MODELS=('hgb_cardinal_fast20','hgb_cardinal_fast60','hgb_blend_cubic_fast20','hgb_blend_cubic_fast60')
ARMS=('passive_weekly','raw_old_guarded')+CONTROL_MODELS+NEW
FIRST,LAST='2020-01-02','2024-12-31'
STATE={}
CONFIG_SHA='de6ca3feb58d159b7155a5949321cd50b15f9102cfb23dd02a21702644b1607f'
OPTIMIZER_SHA='4f36c42af2aa0e3e899c9180de7325b8c2e7a7abdae39e68f89d290bd7a338b3'


def consensus_alpha(cardinal,blend,box):
    cardinal=np.asarray(cardinal,float);blend=np.asarray(blend,float)
    assert cardinal.shape==blend.shape and np.isfinite(cardinal).all() and np.isfinite(blend).all()
    mean=(cardinal+blend)*.5;radius=np.abs(cardinal-blend)*.5
    return mean,radius if box else np.zeros_like(mean),radius


def consensus_scales(source):
    result={day:dict(rows) for day,rows in source.items()}
    for day,rows in source.items():
        for arm in NEW:
            hl=HALF_LIFE[arm];a=rows['hgb_cardinal_fast'+str(hl)];b=rows['hgb_blend_cubic_fast'+str(hl)]
            result[day][arm]=dict(effective_k=max(a['effective_k'],b['effective_k']),slow_k=max(a['slow_k'],b['slow_k']),fast_ratio=np.nan,
                n=min(a['n'],b['n']),n_eff=min(a['n_eff'],b['n_eff']),half_life=hl,
                last_label_day=max(a['last_label_day'],b['last_label_day']),last_known_date=max(a['last_known_date'],b['last_known_date']),
                cardinal_k=a['effective_k'],blend_k=b['effective_k'],cardinal_slow_k=a['slow_k'],blend_slow_k=b['slow_k'],
                cardinal_n=a['n'],blend_n=b['n'],cardinal_last_label=a['last_label_day'],blend_last_label=b['last_label_day'],
                cardinal_last_known=a['last_known_date'],blend_last_known=b['last_known_date'])
    return result


def account(arm,output,private):
    s=STATE;ids=s['ids'];risks=s['risks'];model=CostModel(add_exchange_fees=True)
    holds=np.zeros(len(ids));cash=1e9;ledger=[];decisions=[];writer=None;last_year=None;parts=[]
    try:
        for number,day in enumerate(s['calendar']):
            over,intra,missing=s['market'][day];prior_stock=float(holds.sum());prior_cash=float(cash);prev=prior_stock+prior_cash
            current=holds/prev;missing_weight=holds[missing].sum()/prev;holding=holds*over;opening_stock=float(holding.sum())
            buy_cny=sell_cny=fee_cny=turn=cost=0.
            if day in s['contexts']:
                c=s['contexts'][day];fr=risks[day];fid=pd.Index(fr['ids']);ix=c['ids'];b=c['b'];present=ids.isin(ix)
                adv,vol,buy_allowed,sell_allowed,capacity,locked_global=c['execution'];proof={};source_status='not_archived'
                if arm in NEW:calibration=c['scales'][arm]
                elif arm in CONTROL_MODELS:calibration=c['scales'][arm]
                else:
                    slow_k=1.
                    calibration=dict(effective_k=slow_k,slow_k=slow_k,fast_ratio=np.nan,n=0,n_eff=0.,half_life=0,last_label_day='',last_known_date='')
                k=float(calibration['effective_k']);slow_k=float(calibration['slow_k'])
                if arm in NEW:
                    ti=pd.Index(sorted(set(ix)|set(ids[current>1e-12])));gl=ids.get_indexer(ti);gj=fid.get_indexer(ti);assert (gj>=0).all()
                    full_b=pd.Series(b,index=ix).reindex(ti).fillna(0).to_numpy()
                    alpha=pd.Series(c['alpha'][arm],index=ix).reindex(ti).fillna(0).to_numpy()
                    uncertainty=pd.Series(c['uncertainty'][arm],index=ix).reindex(ti).fillna(0).to_numpy()
                    stamp_bp,transfer=public_rates(day);base=(model.effective_commission_bp(day)+model.half_spread_bp+transfer)/1e4
                    root_used,d_used=scale_risk(fr['root'][:,gj],fr['d'][gj],k)
                    w,status,proof=solve_consensus(full_b,current[gl],alpha,fr['h'][gj],fr['beta_style'][gj],root_used,d_used,
                        np.nan_to_num(adv[gl],nan=0.),np.nan_to_num(vol[gl],nan=0.),prev,base,stamp_bp/1e4,alpha_uncertainty=uncertainty,outside=full_b==0,locked=locked_global[gl])
                    if w is None:w=current[gl].copy();status+='_retain_actual'
                    target=np.zeros(len(ids));target[gl]=w
                    alpha_global=np.zeros(len(ids));alpha_global[gl]=alpha
                    uncertainty_global=np.zeros(len(ids));uncertainty_global[gl]=uncertainty
                else:
                    original=arm
                    target=s['targets'][(day,original)].reindex(ids).fillna(0).to_numpy(float)
                    source_status=s['source_decisions'].loc[(day,original),'status'];status='archived_'+source_status
                    alpha_global=np.zeros(len(ids));uncertainty_global=np.zeros(len(ids))
                    if arm!='passive_weekly':
                        row=s['source_decisions'].loc[(day,original)]
                        for key in ['primal_residual','dual_residual','economic_objective_gap','objective_gap','objective_value','numerical_retries','initial_status']:
                            source='solver_'+key
                            if source in row:proof[key]=row[source]
                        for key in ['expected_cost','planned_cash']:
                            if 'guarded_'+key in row:proof[key]=row['guarded_'+key]
                retain=status.endswith('_retain_actual')
                if retain:target=current.copy()
                open_nav=holding.sum()+cash;cur_open=holding/open_nav;frozen=target*prev*over/open_nav
                if retain:frozen=holding/open_nav
                diag={};holding,cash,buys,sells,fees=execute_funded(holding,cash,frozen,buy_allowed,sell_allowed,capacity,adv,vol,day=day,model=model,diagnostics=diag)
                buy_cny=float(buys.sum());sell_cny=float(sells.sum());fee_cny=float(fees.sum());turn=(buy_cny+sell_cny)/prev/2;cost=fee_cny/prev
                pi=pd.Index(sorted(set(ix)|set(ids[target>0])|set(ids[holds>0])|set(ids[holding>0])));pl=ids.get_indexer(pi);pj=fid.get_indexer(pi);assert (pj>=0).all()
                pb=pd.Series(b,index=ix).reindex(pi).fillna(0).to_numpy();bl=ids.get_indexer(ix);bo=b*over[bl];bo/=bo.sum()
                pbo=pd.Series(bo,index=ix).reindex(pi).fillna(0).to_numpy();plan=target[pl];post_nav=holding.sum()+cash;post=holding[pl]/post_nav
                a=plan-pb;actual=post-pbo;planned_cash=1-target.sum();postcash=cash/post_nav
                planned_te=float(np.sqrt(252*(np.square(fr['root'][:,pj]@a).sum()+fr['d'][pj]@a**2)))
                post_te=float(np.sqrt(252*(np.square(fr['root'][:,pj]@actual).sum()+fr['d'][pj]@actual**2)))
                used_planned_te=planned_te*np.sqrt(k);used_post_te=post_te*np.sqrt(k)
                slow_planned_te=planned_te*np.sqrt(slow_k);slow_post_te=post_te*np.sqrt(slow_k)
                share=float((np.abs(actual).sum()+postcash)/2);beta=float(fr['beta_style'][pj]@actual);industry=float(np.abs(fr['h'][pj].T@actual).max());name=float(np.abs(actual).max())
                is_new=arm in NEW
                source_alpha=c['metadata'][arm].reindex(pi) if is_new else None
                fit_date=c['fit_date'][arm] if is_new else str(s['source_decisions'].loc[(day,original)].get('model_fit_date',''))
                if fit_date=='nan':fit_date=''
                def source_vector(key):return pd.Series(c[key],index=ix).reindex(pi).fillna(0).to_numpy() if is_new else np.zeros(len(pi))
                source_cardinal=source_vector('source_cardinal');source_blend=source_vector('source_blend');halfwidth=np.abs(source_cardinal-source_blend)*.5
                plan_uncertainty=float(uncertainty_global[pl]@np.abs(a));post_uncertainty=float(uncertainty_global[pl]@np.abs(actual)) 
                decisions.append(dict(trade_date=day,strategy=arm,status=status,execution_mode='optimized' if is_new else 'archived_target_replay',target_source_status=source_status,
                    signal_date=c['stamp'],risk_date=str(fr['risk_date'])[:10],model_fit_date=fit_date,source_model_fit_date=fit_date,risk_multiplier=k,source_arm='hgb_consensus' if is_new else arm,scale_n=int(calibration['n']),n_eff=float(calibration['n_eff']),half_life=int(calibration['half_life']),slow_k=slow_k,fast_ratio=calibration['fast_ratio'],effective_k=k,last_label_day=calibration['last_label_day'],last_known_date=calibration['last_known_date'],
                    planned_nominal_active_alpha=float(alpha_global[pl]@a),planned_worst_box_alpha=float(alpha_global[pl]@a-plan_uncertainty),planned_alpha_uncertainty_penalty=plan_uncertainty,postfill_alpha_uncertainty_penalty=post_uncertainty,solver_alpha_uncertainty_penalty=proof.get('alpha_uncertainty_penalty',np.nan),cardinal_effective_k=calibration.get('cardinal_k',np.nan),blend_effective_k=calibration.get('blend_k',np.nan),cardinal_slow_k=calibration.get('cardinal_slow_k',np.nan),blend_slow_k=calibration.get('blend_slow_k',np.nan),score_coverage=c['coverage'][arm] if is_new else np.nan,planned_base_forecast_te=planned_te,planned_slow_forecast_te=slow_planned_te,planned_forecast_te_used=used_planned_te,
                    postfill_base_forecast_te=post_te,postfill_slow_forecast_te=slow_post_te,postfill_forecast_te_used=used_post_te,planned_whole_share=float((np.abs(a).sum()+planned_cash)/2),
                    planned_whole_name=float(np.abs(a).max()),planned_whole_industry=float(np.abs(fr['h'][pj].T@a).max()),planned_whole_beta_style=float(fr['beta_style'][pj]@a),
                    planned_turnover=float(np.abs(target-current).sum()/2),planned_cash=planned_cash,guarded_planned_cash=proof.get('planned_cash',planned_cash),
                    guarded_expected_cost=proof.get('expected_cost',np.nan),solver_primal_residual=proof.get('primal_residual',np.nan),solver_dual_residual=proof.get('dual_residual',np.nan),
                    solver_economic_objective_gap=proof.get('economic_objective_gap',np.nan),solver_objective_gap=proof.get('objective_gap',np.nan),solver_objective_value=proof.get('objective_value',np.nan),
                    solver_numerical_retries=proof.get('numerical_retries',0),solver_initial_status=proof.get('initial_status','not_solver'),solver_cone_form=proof.get('cone_form','archived' if not is_new else 'unknown'),
                    postfill_share=share,postfill_beta_style=beta,postfill_industry=industry,postfill_name=name,postfill_cash_weight=postcash,
                    outside_weight=float(post[pb==0].sum()),postfill_stale_risk_weight=float(post[np.asarray(fr['stale'])[pj]].sum()),
                    used_risk_breach=used_post_te>.008+1e-6,base_risk_breach=post_te>.008+1e-6,slow_risk_breach=slow_post_te>.008+1e-6,whole_share_breach=share>.05+1e-6,
                    whole_name_breach=name>.005+1e-6,whole_industry_breach=industry>.02+1e-6,whole_beta_breach=abs(beta)>.05+1e-6,**diag))
                plan_frame=pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=pi,signal_date=c['stamp'],risk_date=str(fr['risk_date'])[:10],model_fit_date=fit_date,source_model_fit_date=fit_date,
                    benchmark_weight=pb,current_weight=current[pl],target_weight=plan,postfill_weight=post,benchmark_open_weight=pbo,current_open_weight=cur_open[pl],
                    buy_cny=buys[pl],sell_cny=sells[pl],locked=locked_global[pl],outside=pb==0,optimizer_lock_applies=arm!='passive_weekly',
                    prior_nav_cny=prev,postfill_nav_cny=post_nav,prior_cash_cny=prior_cash,postfill_cash_cny=cash,prior_adv_cny=adv[pl],prior_volatility=vol[pl],impact_daily_volatility=vol[pl],execution_capacity_cny=capacity[pl],buy_allowed=buy_allowed[pl],sell_allowed=sell_allowed[pl],
                    expected_alpha=alpha_global[pl],alpha_mean=alpha_global[pl],alpha_cardinal=source_cardinal,alpha_blend_cubic=source_blend,alpha_uncertainty=uncertainty_global[pl],alpha_disagreement_halfwidth=halfwidth,cardinal_effective_k=calibration.get('cardinal_k',np.nan),blend_effective_k=calibration.get('blend_k',np.nan),cardinal_slow_k=calibration.get('cardinal_slow_k',np.nan),blend_slow_k=calibration.get('blend_slow_k',np.nan),source_model_fit_date_cardinal=c['source_fits'][0] if is_new else '',source_model_fit_date_blend=c['source_fits'][1] if is_new else '',fallback_reason_cardinal=c['fallbacks'][0].reindex(pi).fillna('outside').to_numpy() if is_new else 'archived_control',fallback_reason_blend=c['fallbacks'][1].reindex(pi).fillna('outside').to_numpy() if is_new else 'archived_control',overnight_factor=over[pl],risk_multiplier=k,source_arm='hgb_consensus' if is_new else arm,scale_n=int(calibration['n']),n_eff=float(calibration['n_eff']),half_life=int(calibration['half_life']),slow_k=slow_k,fast_ratio=calibration['fast_ratio'],effective_k=k,last_label_day=calibration['last_label_day'],last_known_date=calibration['last_known_date'],planned_base_forecast_te=planned_te,planned_slow_forecast_te=slow_planned_te,planned_forecast_te_used=used_planned_te,postfill_base_forecast_te=post_te,postfill_slow_forecast_te=slow_post_te,postfill_forecast_te_used=used_post_te,base_risk_payload_sha256=s['base_risk_payload_sha256'],planned_cash=planned_cash,postfill_cash_weight=postcash,
                    risk_stale=np.asarray(fr['stale'])[pj],execution_mode='optimized' if is_new else 'archived_target_replay',
                    x_eligible=source_alpha.x_eligible.astype('boolean').fillna(False).to_numpy(bool) if is_new else False,eligibility_applies=arm in MODEL_LANES,
                    fallback_reason=source_alpha.fallback_reason.fillna('outside').astype(str).to_numpy() if is_new else 'archived_control'))
                year=day[:4]
                if year!=last_year:
                    if writer:writer.close()
                    path=private/'plans'/arm/year/'data.parquet';path.parent.mkdir(parents=True,exist_ok=True)
                    table=pa.Table.from_pandas(plan_frame,preserve_index=False);writer=pq.ParquetWriter(path,table.schema,compression='zstd');parts.append(path);last_year=year
                else:table=pa.Table.from_pandas(plan_frame,preserve_index=False)
                writer.write_table(table)
            post_stock=float(holding.sum());post_cash=float(cash);holds=holding*intra;close_stock=float(holds.sum());nav=holds.sum()+cash
            ledger.append(dict(trade_date=day,strategy=arm,nav=nav,net_return=nav/prev-1,prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,opening_stock_cny=opening_stock,
                buy_cny=buy_cny,sell_cny=sell_cny,fees_cny=fee_cny,post_trade_stock_cny=post_stock,post_trade_cash_cny=post_cash,close_stock_cny=close_stock,
                overnight_pnl_cny=opening_stock-prior_stock,intraday_pnl_cny=close_stock-post_stock,turnover_one_way=turn,cost_fraction=cost,cash_weight=cash/nav,
                outside_weight=holds[~present].sum()/nav,missing_held_return_weight=missing_weight))
            if number%200==0:print(arm,day,flush=True)
    finally:
        if writer:writer.close()
    folder=output/'workers';folder.mkdir(exist_ok=True)
    pd.DataFrame(ledger).to_csv(folder/f'{arm}_daily.csv',index=False);pd.DataFrame(decisions).to_csv(folder/f'{arm}_decisions.csv',index=False)
    report=dict(strategy=arm,completed=True,daily_rows=len(ledger),decision_rows=len(decisions),private_parts_sha256={str(p.relative_to(private)):digest(p) for p in parts})
    (folder/f'{arm}_complete.json').write_text(json.dumps(report,indent=2)+'\n')


def child(arm,output,private):
    try:account(arm,output,private)
    except BaseException:
        (output/f'{arm}_failure.txt').write_text(traceback.format_exc());raise


def run(args):
    global STATE
    protocol_path=args.output/'protocol.json';protocol=json.loads(protocol_path.read_text());assert tuple(protocol['arms'])==ARMS
    assert not (args.output/'inputs.json').exists(),'Output is already locked; choose a new version for an engineering retry'
    private=PROJECT/'data'/args.output.name;private.mkdir(exist_ok=False)
    assert digest(args.config)==CONFIG_SHA
    config=json.loads(args.config.read_text());assert tuple(config['new_arms'])==NEW
    stats_config=PROJECT/'config/consensus-statistics-20261211-v1.json';stats_source_file=Path(__file__).with_name('summarize_consensus.py')
    assert digest(stats_config)=='d38eb67b8fef23ce6518d3e91ad4ec7c413a5ad8359f9c9f947944e6370101ab'
    assert digest(stats_source_file)=='3016f49bc72a75cfc04d38c78c95784a741791154ab54f9a7d9750c9c62e4c78'
    assert digest(Path(__file__).with_name('consensus_impact_optimizer.py'))==OPTIMIZER_SHA
    source=PROJECT/'analysis/csi1000-fast-risk-portfolios-20261211-v1'
    supervised=source;super_private=PROJECT/'data'/supervised.name
    super_summary=json.loads((supervised/'summary.json').read_text())
    parent_inputs=json.loads((supervised/'inputs.json').read_text())
    assert digest(args.slow/'manifest.json')==parent_inputs['slow_floor_gate']['manifest_sha256']
    assert digest(args.slow/'risk_scale.csv')==parent_inputs['slow_floor_gate']['risk_scale_sha256']
    assert digest(source/'manifest.json')==config['source_account_manifest_sha256']
    assert asdict(CostModel(add_exchange_fees=True))==parent_inputs['costs']
    model_public=PROJECT/'analysis'/args.models.name;risk_public=PROJECT/'analysis'/args.risk.name
    mm=json.loads((model_public/'manifest.json').read_text());rm=json.loads((risk_public/'manifest.json').read_text())
    validation=json.loads((args.validation/'manifest.json').read_text());receipt=json.loads((args.validation/'receipt.json').read_text())
    checker=Path(__file__).with_name('check_alpha_shapes.py')
    assert receipt['passed'] and receipt['independent_check_passed'] and receipt['original_builtin_check_failed'] and receipt['numerical_payload_accepted_by_independent_check']
    assert receipt['holdout_accessed'] is False and validation['holdout_accessed'] is False
    assert validation['source_manifest_sha256']==receipt['source_manifest_sha256']==digest(model_public/'manifest.json')
    assert validation['source_scores_sha256']==receipt['source_scores_sha256']==digest(args.models/'scores.parquet')
    assert validation['checker_sha256']==receipt['checker_sha256']==digest(checker)
    for name,pin in validation['files_sha256'].items():assert digest(args.validation/name)==pin
    calibration_manifest=json.loads((args.scaler/'manifest.json').read_text());calibration_receipt=json.loads((args.scaler/'receipt.json').read_text())
    calibration_checker=Path(__file__).with_name('check_fast_shape_risk_v2.py')
    expected=json.loads((args.output/'expected_calibration.json').read_text())
    assert digest(args.scaler/'manifest.json')==expected['manifest_sha256'] and digest(args.scaler/'receipt.json')==expected['receipt_sha256']
    scale_audit=PROJECT/'analysis/csi1000-fast-risk-independent-audit-20261211-v1/scales.json';scale_audit_source=Path(__file__).with_name('audit_fast_risk.py')
    assert digest(scale_audit)==expected['private_audit_receipt_sha256'] and digest(scale_audit_source)==expected['private_audit_source_sha256']
    private_audit=json.loads(scale_audit.read_text())
    assert private_audit['passed'] and private_audit['source_manifest_sha256']==expected['manifest_sha256'] and private_audit['verified_scalar_rows']==1028 and private_audit['daily_proxy_rows']==2422 and private_audit['forward_summary_cells']==56
    assert digest(args.scaler/'scales.csv')==expected['scales_sha256']
    producer=Path(__file__).with_name('build_fast_shape_risk.py');original_checker=Path(__file__).with_name('check_fast_shape_risk.py');sealer=Path(__file__).with_name('seal_fast_shape_risk.py')
    assert calibration_manifest['original_builtin_check_failed'] and calibration_manifest['numerical_payload_accepted_by_independent_check']
    assert calibration_receipt['original_builtin_check_failed'] and calibration_receipt['numerical_payload_accepted_by_independent_check']
    assert calibration_manifest['code_sha256']==expected['producer_sha256']==digest(producer)
    assert calibration_manifest['original_checker_sha256']==calibration_receipt['original_checker_sha256']==expected['original_checker_sha256']==digest(original_checker)
    assert calibration_manifest['sealer_sha256']==expected['sealer_sha256']==digest(sealer)
    assert calibration_manifest['checker_sha256']==expected['checker_sha256']
    assert calibration_receipt['original_failure_log_sha256']==digest(args.scaler/'original_builtin_check_failure.log')
    assert calibration_receipt['passed'] and calibration_receipt['holdout_accessed'] is False
    assert digest(args.scaler/'receipt.json')==calibration_manifest['files_sha256']['receipt.json']
    assert calibration_receipt['checker_sha256']==calibration_manifest['checker_sha256']==digest(calibration_checker)
    assert calibration_receipt['unscaled_source_manifest_sha256']==digest(PROJECT/'analysis/csi1000-alpha-shape-portfolios-20261211-v1/manifest.json')
    assert calibration_receipt['slow_calibration_manifest_sha256']==digest(args.slow/'manifest.json')
    assert calibration_receipt['parent_scaled_strategy_manifest_sha256']==digest(PROJECT/'analysis/csi1000-shape-risk-portfolios-20261211-v1/manifest.json')
    assert calibration_receipt['source_shape_validation_manifest_sha256']==digest(args.validation/'manifest.json')
    assert calibration_receipt['base_risk_payload_sha256']==digest(args.risk/'risk_contexts.pkl')
    assert digest(args.scaler/'scales.csv')==calibration_manifest['scales_sha256']==calibration_receipt['scales_sha256']
    for name,pin in calibration_manifest['files_sha256'].items():assert digest(args.scaler/name)==pin
    calibration_private=PROJECT/'data'/args.scaler.name
    assert calibration_manifest['private_files_sha256']
    for name,pin in calibration_manifest['private_files_sha256'].items():assert digest(calibration_private/name)==pin
    assert digest(model_public/'manifest.json')==config['source_scores_manifest_sha256']
    assert digest(args.scaler/'manifest.json')==config['source_scales_manifest_sha256']
    assert digest(args.models/'scores.parquet')==mm['scores_sha256']
    assert {'alpha_'+a for a in SHAPES}.issubset(mm['already_scaled_alpha_columns'])
    assert digest(args.risk/'risk_contexts.pkl')==rm['private_interfaces']['risk_contexts']['sha256'] and rm['financial_value_exposure_excluded'] and 'value' not in rm['factor_names']
    assert digest(args.baseline/'weekly_benchmark.parquet')==mm['basket_source_sha256']
    for path,pin in protocol['helper_pins'].items():assert digest(Path(path))==pin
    files=[stats_config,stats_source_file,args.output/'metadata_addendum.json',args.config,Path(__file__).with_name('consensus_impact_optimizer.py'),Path(__file__).with_name('study_fast_risk_portfolios.py'),scale_audit,scale_audit_source,protocol_path,args.output/'realized_risk_protocol.json',args.output/'expected_calibration.json',producer,original_checker,sealer,args.models/'scores.parquet',model_public/'manifest.json',model_public/'protocol.json',args.risk/'risk_contexts.pkl',risk_public/'manifest.json',
        args.baseline/'weekly_benchmark.parquet',PROJECT/'analysis'/args.baseline.name/'manifest.json',args.panel/'manifest.json',source/'manifest.json',source/'summary.json',source/'protocol.json',source/'daily.csv',source/'decisions.csv',
        supervised/'manifest.json',supervised/'summary.json',supervised/'inputs.json',supervised/'daily.csv',supervised/'decisions.csv',
        Path(__file__),Path(__file__).with_name('guarded_impact_optimizer.py'),Path(__file__).with_name('study_adjusted_weekly.py'),Path(cost_source.__file__),Path(stats_source.__file__),Path(limit_source.__file__)]
    files.extend([args.validation/'manifest.json',checker,*[args.validation/name for name in validation['files_sha256']]])
    files.extend([PROJECT/'analysis/csi1000-alpha-shape-portfolios-20261211-v1/manifest.json',args.slow/'manifest.json',args.slow/'risk_scale.csv',args.scaler/'manifest.json',calibration_checker,*[args.scaler/name for name in calibration_manifest['files_sha256']],*[calibration_private/name for name in calibration_manifest['private_files_sha256']]])
    pins={str(p.resolve()):digest(p) for p in files}
    for groupkey in ('files_sha256','public_files_sha256'):
        for name,pin in mm.get(groupkey,{}).items():
            path=model_public/name
            if path.is_file() and path.suffix not in ('.parquet','.pkl','.npz'):assert digest(path)==pin;pins[str(path.resolve())]=pin
    scores=pd.read_parquet(args.models/'scores.parquet');assert not scores.duplicated(['trade_date','security_id']).any()
    scores.trade_date=scores.trade_date.astype(str);scores.signal_date=scores.signal_date.astype(str)
    assert np.isfinite(scores[['alpha_'+a for a in SHAPES]]).all(axis=None)
    byscore={day:g.set_index('security_id',verify_integrity=True) for day,g in scores.groupby('trade_date')}
    basket=pd.read_parquet(args.baseline/'weekly_benchmark.parquet');basket=basket.loc[basket.trade_date.between(FIRST,LAST)]
    ids=pd.Index(sorted(basket.security_id.unique()));days=sorted(basket.trade_date.unique());assert len(days)==257 and set(byscore)==set(days) and len(scores)==257000
    target_frames=[]
    for name,pin in super_summary['private_parts_sha256'].items():
        if name.split('/')[1] not in ('raw_old_guarded','passive_weekly',*CONTROL_MODELS):continue
        path=super_private/name;assert digest(path)==pin;pins[str(path.resolve())]=pin
        target_frames.append(pd.read_parquet(path,columns=['trade_date','strategy','security_id','target_weight']))
    targets=pd.concat(target_frames,ignore_index=True);targets.trade_date=targets.trade_date.astype(str)
    assert not targets.duplicated(['trade_date','strategy','security_id']).any() and np.isfinite(targets.target_weight).all() and targets.target_weight.ge(0).all()
    targets={(d,a):g.set_index('security_id',verify_integrity=True).target_weight for (d,a),g in targets.groupby(['trade_date','strategy'])}
    source_dec=pd.read_csv(source/'decisions.csv');source_dec=source_dec.loc[source_dec.strategy.isin(('raw_old_guarded','passive_weekly',*CONTROL_MODELS))].set_index(['trade_date','strategy'],verify_integrity=True)
    assert set(targets)=={(d,a) for d in days for a in ('raw_old_guarded','passive_weekly',*CONTROL_MODELS)}
    for weights in targets.values():assert weights.index.isin(ids).all() and weights.sum()<=1+1e-6
    with (args.risk/'risk_contexts.pkl').open('rb') as f:risks=pickle.load(f)
    slow_scales=pd.read_csv(args.slow/'risk_scale.csv')
    raw_scale_contexts=scale_contexts_from_frame(pd.read_csv(args.scaler/'scales.csv',float_precision='round_trip'),days,risks,slow_scales)
    scale_contexts=consensus_scales(raw_scale_contexts)
    data,grids,quote_pins=market_inputs(args.panel,ids);pins.update(quote_pins)
    byday={d:g.set_index('security_id',verify_integrity=True) for d,g in data.groupby('trade_date')};all_dates=pd.Index(sorted(byday));calendar=all_dates[(all_dates>=FIRST)&(all_dates<=LAST)]
    market={};contexts={};groups=dict(tuple(basket.groupby('trade_date')))
    for day in calendar:
        stamp=all_dates[all_dates.get_loc(day)-1];over,intra,buya,sella,observed,missing=daily_market(byday[day].reset_index(),ids);market[day]=(over,intra,missing)
        if day not in groups:continue
        group=groups[day].sort_values('security_id');ix=pd.Index(group.security_id);sc=byscore[day].reindex(ix);fr=risks[day]
        assert len(sc)==1000 and sc.signal_date.eq(stamp).all()
        source_fits=[lane_fit_date(sc,base,day) for base in SHAPES];assert source_fits[0]==source_fits[1]
        fit_dates={arm:source_fits[0] for arm in NEW}
        for base in SHAPES:assert sc['fallback_reason_'+base].notna().all()
        centers={};uncertainties={}
        for arm in NEW:centers[arm],uncertainties[arm],_=consensus_alpha(sc.alpha_hgb_cardinal,sc.alpha_hgb_blend_cubic,'_box_' in arm)
        assert sc.x_eligible.notna().all() and sc.fallback_reason.notna().all()
        assert str(fr['risk_date'])[:10]==stamp and str(fr['signal_date'])[:10]<stamp and fr['factor_names']==rm['factor_names']
        adv=grids['adv'].loc[stamp].reindex(ids).fillna(0).to_numpy(float);vol=grids['volatility'].loc[stamp].reindex(ids).to_numpy(float);previous=byday[stamp].reindex(ids)
        locked=~(previous.execution_eligible.astype('boolean').fillna(False).to_numpy(bool)&previous.is_st.notna().to_numpy())
        locked|=~np.isfinite(adv)|~np.isfinite(vol)|(adv<=0)
        contexts[day]=dict(ids=ix,b=group.benchmark_weight.to_numpy(float),alpha=centers,uncertainty=uncertainties,
            source_cardinal=sc.alpha_hgb_cardinal.to_numpy(float),source_blend=sc.alpha_hgb_blend_cubic.to_numpy(float),source_fits=source_fits,
            fallbacks=[sc['fallback_reason_'+base] for base in SHAPES],
            metadata={a:pd.DataFrame({'x_eligible':sc.x_eligible,'fallback_reason':sc.fallback_reason_hgb_cardinal+'|'+sc.fallback_reason_hgb_blend_cubic},index=ix) for a in NEW},
            fit_date=fit_dates,coverage={a:float(sc.x_eligible.mean()) for a in NEW},stamp=stamp,scales=scale_contexts[day],execution=(adv,vol,buya,sella,np.minimum(.05*adv,observed),locked))
    assert len(calendar)==1212 and len(contexts)==257
    for path,pin in pins.items():assert digest(Path(path))==pin
    lock=dict(holdout_accessed=False,financial_config_sha256=digest(args.config),consensus_optimizer_sha256=OPTIMIZER_SHA,statistical_config_sha256=digest(stats_config),statistical_source_sha256=digest(stats_source_file),statistical_note='The frozen financial config early 24 comparison count is superseded only statistically by the pre-run 28-pair IR/net family, adding box-vs-mean. Financial parameters unchanged.',independent_private_scale_gate=dict(passed=True,receipt_sha256=digest(scale_audit),source_sha256=digest(scale_audit_source)),slow_floor_gate=dict(manifest_sha256=digest(args.slow/'manifest.json'),risk_scale_sha256=digest(args.slow/'risk_scale.csv'),parent_manifest_sha256=digest(supervised/'manifest.json')),impact_volatility_source='Original lagged quote volatility; never multiplied by effective_k',calibration_proxy_policy=json.loads((args.scaler/'protocol.json').read_text())['quote_policy'],calibration_gate=dict(passed=True,original_builtin_check_failed=True,numerical_payload_accepted_by_independent_check=True,producer_sha256=digest(producer),original_checker_sha256=digest(original_checker),checker_sha256=digest(calibration_checker),sealer_sha256=digest(sealer),manifest_sha256=digest(args.scaler/'manifest.json'),receipt_sha256=digest(args.scaler/'receipt.json'),risk_scale_sha256=digest(args.scaler/'scales.csv'),private_files_sha256=calibration_manifest['private_files_sha256']),base_risk_payload_sha256=rm['private_interfaces']['risk_contexts']['sha256'],base_risk_manifest_sha256=digest(risk_public/'manifest.json'),independent_shape_gate=dict(passed=True,original_builtin_check_failed=True,receipt_sha256=digest(args.validation/'receipt.json'),checker_sha256=digest(checker),scores_sha256=receipt['source_scores_sha256']),protocol_sha256=digest(protocol_path),source_pins=pins,costs=asdict(CostModel(add_exchange_fees=True)),model_fit_clock='Two model-derived HGB source shapes inherit original Jan1 fit before execution; alpha packet unchanged. Fast risk labels have their separately enforced strict known/label clocks.',private_plan_schema='Partitioned plans/ARM/YYYY/data.parquet; all benchmark and positive prior/target/post holdings, no private holdings published')
    (args.output/'inputs.json').write_text(json.dumps(lock,indent=2)+'\n')
    STATE=dict(ids=ids,risks=risks,market=market,contexts=contexts,calendar=calendar,targets=targets,source_decisions=source_dec,base_risk_payload_sha256=rm['private_interfaces']['risk_contexts']['sha256'],slow_scales=slow_scales.set_index(['trade_date','source_arm'],verify_integrity=True))
    seal_arrays(STATE);del data,grids,byday,byscore,scores
    import gc;gc.collect()
    print('Preflight passed; fork ten accounts, four consensus optimized; private plans streamed annually',flush=True)
    fork=mp.get_context('fork');jobs=[fork.Process(target=child,args=(a,args.output,private),name=a) for a in ARMS]
    for job in jobs:job.start()
    for job in jobs:job.join()
    statuses={job.name:job.exitcode for job in jobs}
    (args.output/'process_status.json').write_text(json.dumps(statuses,indent=2)+'\n')
    if any(code!=0 for code in statuses.values()):raise RuntimeError('Failed account preserved: '+str(statuses))
    daily=pd.concat([pd.read_csv(args.output/'workers'/f'{a}_daily.csv',float_precision='round_trip') for a in ARMS],ignore_index=True)
    dec=pd.concat([pd.read_csv(args.output/'workers'/f'{a}_decisions.csv',float_precision='round_trip',keep_default_na=False) for a in ARMS],ignore_index=True)
    order={a:i for i,a in enumerate(ARMS)}
    daily=daily.assign(_order=daily.strategy.map(order)).sort_values(['trade_date','_order']).drop(columns='_order');dec=dec.assign(_order=dec.strategy.map(order)).sort_values(['trade_date','_order']).drop(columns='_order')
    daily.to_csv(args.output/'daily.csv',index=False);dec.to_csv(args.output/'decisions.csv',index=False)
    execution=[];quality=[]
    for arm,g in dec.groupby('strategy'):
        sums={f:float(pd.to_numeric(g[f]).sum()) for f in ['desired_cny','filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny']}
        flags=['used_risk_breach','base_risk_breach','slow_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']
        execution.append(dict(strategy=arm,**sums,filled_fraction=sums['filled_cny']/sums['desired_cny'],retained_decisions=int(g.status.str.endswith('_retain_actual').sum()),**{f:int(g[f].sum()) for f in flags}))
        q=daily.loc[daily.strategy.eq(arm)].sort_values('trade_date');quality.append(dict(strategy=arm,max_missing_held_return_weight=float(q.missing_held_return_weight.max()),max_outside_weight=float(q.outside_weight.max()),terminal_outside_weight=float(q.outside_weight.iat[-1]),terminal_cash_weight=float(q.cash_weight.iat[-1]),max_postfill_stale_risk_weight=float(g.postfill_stale_risk_weight.max())))
    pd.DataFrame(execution).to_csv(args.output/'execution_summary.csv',index=False);pd.DataFrame(quality).to_csv(args.output/'quality.csv',index=False)
    windows=[('development',FIRST,LAST),('common_2021_2024','2021-01-01',LAST)]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)]
    metrics=pd.concat([paired_metrics(daily,'passive_weekly',start=a,end=b,label=w) for w,a,b in windows],ignore_index=True)
    metrics.to_csv(args.output/'metrics.csv',index=False)
    wide=daily.pivot(index='trade_date',columns='strategy',values='net_return');rolling_frames=[]
    for arm in ARMS:
        excess=wide[arm]-wide.passive_weekly;record=pd.DataFrame(dict(trade_date=wide.index,strategy=arm))
        for window in (20,252):
            te=excess.rolling(window,min_periods=window).std(ddof=1)*np.sqrt(252)
            record[f'trailing{window}_tracking_error']=te.to_numpy()
            record[f'trailing{window}_available']=te.notna().to_numpy()
            record[f'trailing{window}_exceeds_008']=(te>.008).to_numpy()
        rolling_frames.append(record)
    pd.concat(rolling_frames,ignore_index=True).to_csv(args.output/'realized_rolling_risk.csv',index=False)
    metrics.loc[metrics.window.isin([str(y) for y in range(2020,2025)])].to_csv(args.output/'annual.csv',index=False)
    original=pd.read_csv(source/'daily.csv');original=original.loc[original.strategy.isin(('raw_old_guarded','passive_weekly',*CONTROL_MODELS))]
    actual=pd.read_csv(args.output/'daily.csv');actual=actual.loc[actual.strategy.isin(('raw_old_guarded','passive_weekly',*CONTROL_MODELS))];keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(actual[original.columns].sort_values(keys).reset_index(drop=True),original.sort_values(keys).reset_index(drop=True),check_exact=True)
    for path,pin in pins.items():assert digest(Path(path))==pin,'Pinned source changed: '+path
    private_parts={str(f.relative_to(private)):digest(f) for f in sorted((private/'plans').rglob('*.parquet'))}
    report=dict(holdout_accessed=False,all_six_controls_exact=True,days=1212,decisions=257,optimized_accounts=list(NEW),control_mode='archived targets replay',status_counts=dec.status.value_counts().to_dict(),
        private_parts_sha256=private_parts,input_sha256=pins,output_sha256={str(f.relative_to(args.output)):digest(f) for f in args.output.rglob('*') if f.is_file()})
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(metrics.loc[metrics.window.eq('development')].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=PROJECT/'analysis/csi1000-consensus-portfolios-20261211-v1')
    p.add_argument('--config',type=Path,default=PROJECT/'config/consensus-evaluation-20261211-v1.json')
    p.add_argument('--slow',type=Path,default=PROJECT/'analysis/csi1000-shape-risk-scales-20261211-v1')
    p.add_argument('--scaler',type=Path,default=PROJECT/'analysis/csi1000-fast-shape-risk-scales-20261211-v1')
    p.add_argument('--validation',type=Path,default=PROJECT/'analysis/csi1000-alpha-shape-validation-20261211-v1')
    p.add_argument('--models',type=Path,default=PROJECT/'data/csi1000-alpha-shapes-20261211-v1');p.add_argument('--risk',type=Path,default=PROJECT/'data/fresh-adjusted-risk-20261210-v5')
    p.add_argument('--baseline',type=Path,default=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7');p.add_argument('--panel',type=Path,default=PROJECT/'data/causal-adjusted-quotes-20261210-v1');run(p.parse_args())
