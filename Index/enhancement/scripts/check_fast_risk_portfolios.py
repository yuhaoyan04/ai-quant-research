"""Public-only fast causal risk floors, exact slow controls, accounting and forecast budgets."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from check_adjusted_weekly import same,digest
import check_adjusted_weekly as accounting_source

SHAPES={'hgb_cardinal','hgb_blend_cubic'}
NEW={'hgb_cardinal_fast20','hgb_cardinal_fast60','hgb_blend_cubic_fast20','hgb_blend_cubic_fast60'}
SOURCE={a:a.rsplit('_fast',1)[0] for a in NEW}
HALF_LIFE={a:int(a.rsplit('_fast',1)[1]) for a in NEW}
PARENT={a:SOURCE[a]+'_risk_scaled' for a in NEW}
MODEL_LANES=NEW
CONTROL_MODELS={a+'_risk_scaled' for a in SHAPES}
ARMS={'passive_weekly','raw_old_guarded'}|CONTROL_MODELS|NEW


def ledger_check(daily):
    assert set(daily.strategy)==ARMS
    assert not daily.duplicated(['trade_date','strategy']).any()
    wide=daily.pivot(index='trade_date',columns='strategy',values='nav')
    assert not wide.isna().any(axis=None)
    assert wide.index.min()>='2020-01-01' and wide.index.max()<='2024-12-31'
    assert np.isfinite(daily.select_dtypes(include='number')).all(axis=None)
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date');prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        same(g.prior_stock_cny+g.prior_cash_cny,prev,'Prior NAV')
        same(g.prior_stock_cny.iloc[1:],g.close_stock_cny.iloc[:-1],'Stock continuity')
        same(g.prior_cash_cny.iloc[1:],g.post_trade_cash_cny.iloc[:-1],'Cash continuity')
        same(g.opening_stock_cny+g.buy_cny-g.sell_cny,g.post_trade_stock_cny,'Stock conservation')
        same(g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,g.post_trade_cash_cny,'Cash conservation')
        same(g.close_stock_cny+g.post_trade_cash_cny,g.nav,'Closing NAV')
        same(g.opening_stock_cny-g.prior_stock_cny,g.overnight_pnl_cny,'Overnight P&L')
        same(g.close_stock_cny-g.post_trade_stock_cny,g.intraday_pnl_cny,'Intraday P&L')
        same(prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,g.nav,'P&L conservation')
        same(g.net_return,g.nav/prev-1,'Return',atol=2e-14)
        same(g.cost_fraction,g.fees_cny/prev,'Fees',atol=2e-14)
        same(g.turnover_one_way,(g.buy_cny+g.sell_cny)/prev/2,'Turnover',atol=2e-14)
        assert not (g[['buy_cny','sell_cny','fees_cny','post_trade_cash_cny']]<-1e-5).any(axis=None)
        same(g.loc[(g.buy_cny+g.sell_cny).eq(0),'fees_cny'],0,'No fill no fee')
    return dict(arms=8,days=len(wide),rows=len(daily),cash_stock_and_pnl_conservation=True)


def metric_check(daily,metrics):
    for window,table in metrics.groupby('window'):
        assert len(table)==8 and set(table.strategy)==ARMS
        part=daily.loc[daily.trade_date.between(table['first'].iat[0],table['last'].iat[0])]
        wide=part.pivot(index='trade_date',columns='strategy',values='net_return');base=wide.passive_weekly.to_numpy();n=len(wide)
        starts=np.random.default_rng(852).integers(n,size=(2000,(n+19)//20))
        ix=(starts[:,:,None]+np.arange(20)).reshape(2000,-1)[:,:n]%n
        ps={}
        for row in table.itertuples(index=False):
            r=wide[row.strategy].to_numpy();e=r-base;logs=np.log1p(r)-np.log1p(base)
            te=np.std(e,ddof=1)*np.sqrt(252);nav=np.r_[1,np.cumprod(1+r)];ratio=np.r_[1,np.exp(np.cumsum(logs))]
            vals=dict(annual_return=np.expm1(np.log1p(r).mean()*252),tracking_error=te,
                geometric_net_excess=np.expm1(logs.mean()*252),
                active_sharpe=e.mean()*252/te if te else np.nan,
                max_drawdown=-np.min(nav/np.maximum.accumulate(nav)-1),
                annual_one_way_turnover=part.loc[part.strategy.eq(row.strategy),'turnover_one_way'].mean()*252)
            for key,value in vals.items():same(getattr(row,key),value,f'{window}/{row.strategy}/{key}',atol=1e-11)
            draws=logs[ix].mean(axis=1);p=(1+(np.abs(draws-logs.mean())>=abs(logs.mean())).sum())/(1+len(draws))
            same(row.p_two_sided,p,'Bootstrap p',atol=1e-12)
            if row.strategy!='passive_weekly':ps[row.strategy]=p
        order=sorted(ps,key=ps.get)
        holm=np.minimum(1,np.maximum.accumulate([ps[s]*(7-i) for i,s in enumerate(order)]))
        for name,value in zip(order,holm):same(table.loc[table.strategy.eq(name),'holm_p_within_this_experiment'].item(),value,'Holm seven versus passive',atol=1e-12)
    return dict(windows=metrics.window.nunique(),holm_family_size=7,all_cells_reported=True,core_metrics_independently_recomputed=True,
        risk_audit_scope='public thresholds recomputed; underlying F/D not independently reconstructed in this public checker')



def public_path(recorded,study):
    old=Path(recorded)
    if old.suffix=='.py':
        suffix=str(old).split('/Index/',1)[1]
        local=Path(__file__).resolve().parents[2]/suffix
    else:local=study.parent/old.parent.name/old.name
    if not local.is_file():raise FileNotFoundError('Missing isolated public artifact: '+str(local))
    return local


def check(study,write=False):
    protocol=json.loads((study/'protocol.json').read_text());inputs=json.loads((study/'inputs.json').read_text());summary=json.loads((study/'summary.json').read_text())
    assert not protocol['holdout_accessed'] and not inputs['holdout_accessed'] and not summary['holdout_accessed']
    assert not protocol['signal_warmup'] and not protocol['subset_mask'] and protocol['capital_cny']==1e9
    assert inputs['protocol_sha256']==digest(study/'protocol.json')
    if (study/'manifest.json').is_file():
        for name,pin in json.loads((study/'manifest.json').read_text())['files_sha256'].items():assert digest(study/name)==pin
        validation=json.loads((study/'validation.json').read_text())
        assert digest(Path(__file__))==validation['checker_sha256'] and digest(Path(accounting_source.__file__))==validation['checker_helper_sha256']
    for name,pin in summary['output_sha256'].items():assert digest(study/name)==pin
    assert summary['input_sha256']==inputs['source_pins']
    manifests={}
    for path,pin in inputs['source_pins'].items():
        if '/data/' in path:continue
        local=public_path(path,study);assert digest(local)==pin,local
        if local.name=='manifest.json':manifests[local.parent.name]=(local,json.loads(local.read_text()))
    for path,pin in protocol['helper_pins'].items():assert digest(public_path(path,study))==pin
    model=manifests['csi1000-alpha-shapes-20261211-v1'];supervised=manifests['csi1000-shape-risk-portfolios-20261211-v1'];risk=manifests['fresh-adjusted-risk-20261210-v5'];old=manifests['csi1000-alpha-allocation-20261210-v3']
    shape_validation=manifests['csi1000-alpha-shape-validation-20261211-v1']
    receipt=json.loads((shape_validation[0].parent/'receipt.json').read_text())
    assert receipt['passed'] and receipt['independent_check_passed'] and receipt['original_builtin_check_failed'] and receipt['numerical_payload_accepted_by_independent_check']
    assert receipt['source_manifest_sha256']==shape_validation[1]['source_manifest_sha256']==digest(model[0])
    assert receipt['source_scores_sha256']==shape_validation[1]['source_scores_sha256']==model[1]['scores_sha256']
    assert inputs['independent_shape_gate']['passed'] and inputs['independent_shape_gate']['original_builtin_check_failed']
    assert inputs['independent_shape_gate']['receipt_sha256']==digest(shape_validation[0].parent/'receipt.json')
    for name,pin in shape_validation[1]['files_sha256'].items():assert digest(shape_validation[0].parent/name)==pin
    checker_path=Path(__file__).with_name('check_alpha_shapes.py')
    assert receipt['checker_sha256']==shape_validation[1]['checker_sha256']==digest(checker_path)
    calibration=manifests['csi1000-fast-shape-risk-scales-20261211-v1'];slow_package=manifests['csi1000-shape-risk-scales-20261211-v1'];creceipt=json.loads((calibration[0].parent/'receipt.json').read_text())
    expected=json.loads((study/'expected_calibration.json').read_text())
    assert digest(calibration[0])==expected['manifest_sha256'] and digest(calibration[0].parent/'receipt.json')==expected['receipt_sha256']
    scale_audit=study.parent/'csi1000-fast-risk-independent-audit-20261211-v1/scales.json';private_audit=json.loads(scale_audit.read_text())
    assert digest(scale_audit)==expected['private_audit_receipt_sha256']==inputs['independent_private_scale_gate']['receipt_sha256']
    assert digest(Path(__file__).with_name('audit_fast_risk.py'))==expected['private_audit_source_sha256']==inputs['independent_private_scale_gate']['source_sha256']
    assert private_audit['passed'] and private_audit['source_manifest_sha256']==expected['manifest_sha256'] and private_audit['verified_scalar_rows']==1028 and private_audit['daily_proxy_rows']==2422 and private_audit['forward_summary_cells']==56
    assert calibration[1]['scales_sha256']==expected['scales_sha256']
    assert calibration[1]['original_builtin_check_failed'] and calibration[1]['numerical_payload_accepted_by_independent_check']
    assert creceipt['original_builtin_check_failed'] and creceipt['numerical_payload_accepted_by_independent_check']
    assert creceipt['original_failure_log_sha256']==digest(calibration[0].parent/'original_builtin_check_failure.log')
    assert calibration[1]['code_sha256']==expected['producer_sha256']==digest(Path(__file__).with_name('build_fast_shape_risk.py'))
    assert calibration[1]['original_checker_sha256']==expected['original_checker_sha256']==digest(Path(__file__).with_name('check_fast_shape_risk.py'))
    assert calibration[1]['sealer_sha256']==expected['sealer_sha256']==digest(Path(__file__).with_name('seal_fast_shape_risk.py'))
    assert inputs['calibration_gate']['original_builtin_check_failed'] and inputs['calibration_gate']['numerical_payload_accepted_by_independent_check']
    assert creceipt['passed'] and creceipt['holdout_accessed'] is False
    assert digest(calibration[0].parent/'receipt.json')==calibration[1]['files_sha256']['receipt.json']
    assert creceipt['checker_sha256']==calibration[1]['checker_sha256']==digest(Path(__file__).with_name('check_fast_shape_risk_v2.py'))
    assert creceipt['unscaled_source_manifest_sha256']==digest(study.parent/'csi1000-alpha-shape-portfolios-20261211-v1/manifest.json')
    assert creceipt['slow_calibration_manifest_sha256']==digest(slow_package[0])
    assert creceipt['parent_scaled_strategy_manifest_sha256']==digest(supervised[0])
    assert creceipt['source_shape_validation_manifest_sha256']==digest(shape_validation[0])
    assert creceipt['base_risk_payload_sha256']==risk[1]['private_interfaces']['risk_contexts']['sha256']
    assert creceipt['scales_sha256']==calibration[1]['scales_sha256']==digest(calibration[0].parent/'scales.csv')
    parent_inputs=json.loads((supervised[0].parent/'inputs.json').read_text())
    assert inputs['slow_floor_gate']['manifest_sha256']==digest(slow_package[0])==parent_inputs['calibration_gate']['manifest_sha256']
    assert inputs['slow_floor_gate']['risk_scale_sha256']==digest(slow_package[0].parent/'risk_scale.csv')==parent_inputs['calibration_gate']['risk_scale_sha256']
    assert inputs['calibration_gate']['passed'] and inputs['calibration_gate']['manifest_sha256']==digest(calibration[0])
    assert inputs['calibration_gate']['receipt_sha256']==digest(calibration[0].parent/'receipt.json')
    for name,pin in calibration[1]['files_sha256'].items():assert digest(calibration[0].parent/name)==pin
    for name,pin in calibration[1]['private_files_sha256'].items():
        recorded=next(v for path,v in inputs['source_pins'].items() if path.endswith('/data/csi1000-fast-shape-risk-scales-20261211-v1/'+name))
        assert recorded==pin==inputs['calibration_gate']['private_files_sha256'][name]
    assert {'alpha_'+a for a in SHAPES}.issubset(model[1]['already_scaled_alpha_columns']) and risk[1]['financial_value_exposure_excluded'] and 'value' not in risk[1]['factor_names']
    for path,pin in inputs['source_pins'].items():
        if path.endswith('/scores.parquet'):assert pin==model[1]['scores_sha256']
        if path.endswith('/risk_contexts.pkl'):assert pin==risk[1]['private_interfaces']['risk_contexts']['sha256']
        if path.endswith('/weekly_benchmark.parquet'):assert pin==model[1]['basket_source_sha256']
        if path.endswith('/targets.parquet'):assert pin==json.loads((old[0].parent/'summary.json').read_text())['private_targets_sha256']
        if '/data/csi1000-shape-risk-portfolios-20261211-v1/plans/' in path:
            relative='plans/'+path.split('/plans/',1)[1]
            assert pin==json.loads((supervised[0].parent/'summary.json').read_text())['private_parts_sha256'][relative]
    recorded_control_parts={path:pin for path,pin in inputs['source_pins'].items() if '/data/csi1000-shape-risk-portfolios-20261211-v1/plans/' in path}
    assert len(recorded_control_parts)==10
    for package_,keys in [(model,['files_sha256','public_files_sha256']),(risk,['files_sha256'])]:
        for key in keys:
            for name,pin in package_[1].get(key,{}).items():
                if name.endswith(('.parquet','.pkl','.npz')):continue
                assert digest(package_[0].parent/name)==pin
    daily=pd.read_csv(study/'daily.csv');metrics=pd.read_csv(study/'metrics.csv');dec=pd.read_csv(study/'decisions.csv')
    accounting=ledger_check(daily);statistics=metric_check(daily,metrics)
    annual=pd.read_csv(study/'annual.csv');annual['window']=annual.window.astype(str);pd.testing.assert_frame_equal(annual,metrics.loc[metrics.window.astype(str).isin([str(y) for y in range(2020,2025)])].reset_index(drop=True),check_exact=True)
    expected=pd.read_csv(old[0].parent/'daily.csv');expected=expected.loc[expected.strategy.isin(['oldalpha_guarded','passive_weekly'])].copy();expected.strategy=expected.strategy.replace({'oldalpha_guarded':'raw_old_guarded'})
    model_expected=pd.read_csv(supervised[0].parent/'daily.csv');model_expected=model_expected.loc[model_expected.strategy.isin(CONTROL_MODELS)]
    expected=pd.concat([expected,model_expected],ignore_index=True)
    actual=daily.loc[daily.strategy.isin({'raw_old_guarded','passive_weekly'}|CONTROL_MODELS)];keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),expected.sort_values(keys).reset_index(drop=True),check_exact=True)
    assert len(daily.columns)==20 and set(dec.strategy)==ARMS and not dec.duplicated(keys).any() and dec.groupby('strategy').size().eq(257).all()
    assert np.isfinite(dec.risk_multiplier).all() and dec.risk_multiplier.gt(0).all() and dec.risk_date.eq(dec.signal_date).all() and dec.signal_date.lt(dec.trade_date).all()
    new=dec.loc[dec.strategy.isin(NEW)];controls=dec.loc[~dec.strategy.isin(NEW)]
    assert new.execution_mode.eq('optimized').all() and controls.execution_mode.eq('archived_target_replay').all()
    fit=new.loc[new.strategy.isin(MODEL_LANES)]
    assert fit.model_fit_date.eq(fit.trade_date.str[:4]+'-01-01').all() and fit.model_fit_date.lt(fit.trade_date).all()
    assert new.model_fit_date.notna().all()
    assert dec.source_model_fit_date.fillna('').eq(dec.model_fit_date.fillna('')).all()
    scales=pd.read_csv(calibration[0].parent/'scales.csv',float_precision='round_trip').set_index(['trade_date','source_arm','half_life'],verify_integrity=True)
    canonical_slow=pd.read_csv(slow_package[0].parent/'risk_scale.csv').set_index(['trade_date','source_arm'],verify_integrity=True)
    assert len(scales)==1028 and set(scales.index)=={(d,SOURCE[a],HALF_LIFE[a]) for d in new.trade_date.unique() for a in NEW}
    for row in new.itertuples(index=False):
        base=SOURCE[row.strategy];r=scales.loc[(row.trade_date,base,HALF_LIFE[row.strategy])]
        assert row.source_arm==base and row.scale_n==r.n and row.half_life==HALF_LIFE[row.strategy] and row.risk_date==r.risk_date
        assert r.slow_k==canonical_slow.loc[(row.trade_date,base),'k']
        same(row.risk_multiplier,r.effective_k,'Effective risk scale',atol=1e-12);same(row.slow_k,r.slow_k,'Slow floor',atol=1e-12)
        same(row.fast_ratio,r.fast_ratio,'Fast ratio',atol=1e-12);same(row.effective_k,r.effective_k,'Effective alias',atol=1e-12)
        for exported,source in [('last_label_day',r.last_label_day),('last_known_date',r.last_known_date)]:assert ('' if pd.isna(getattr(row,exported)) else getattr(row,exported))==('' if pd.isna(source) else source)
        if pd.notna(r.last_label_day):assert r.last_label_day<r.risk_date
        if pd.notna(r.last_known_date):assert r.last_known_date<row.trade_date
        available=r.n>=60 and np.isfinite(r.fast_ratio) and r.fast_ratio>0
        assert bool(r.fast_available)==available
        assert r.effective_k==(max(r.slow_k,r.fast_ratio) if available else r.slow_k) and r.effective_k>=r.slow_k
    for row in controls.itertuples(index=False):
        expected=canonical_slow.loc[(row.trade_date,row.strategy.removesuffix('_risk_scaled')),'k'] if row.strategy in CONTROL_MODELS else 1.
        same(row.risk_multiplier,expected,'Frozen control covariance',atol=1e-12)
    for strategy,parent in PARENT.items():
        checkpoints=new.loc[new.strategy.eq(strategy)].sort_values('trade_date');changed=checkpoints.loc[checkpoints.effective_k.gt(checkpoints.slow_k),'trade_date']
        cutoff=changed.min() if len(changed) else '2025-01-01'
        a=daily.loc[daily.strategy.eq(strategy)&daily.trade_date.lt(cutoff)].copy();a['strategy']=parent
        b=daily.loc[daily.strategy.eq(parent)&daily.trade_date.lt(cutoff)]
        pd.testing.assert_frame_equal(a.reset_index(drop=True),b.reset_index(drop=True),check_exact=True)
    accepted=new.loc[new.status.isin(['Solved','AlmostSolved'])];failed=new.loc[~new.status.isin(['Solved','AlmostSolved'])]
    assert not accepted.empty and set(accepted.strategy)==NEW and failed.status.str.endswith('_retain_actual').all()
    for field,cap in [('solver_primal_residual',1e-7),('solver_dual_residual',1e-7),('solver_economic_objective_gap',1e-8)]:assert accepted[field].le(cap).all()
    same(accepted.solver_economic_objective_gap,accepted.solver_objective_gap/1e4,'Economic objective unit',atol=1e-14)
    for field,cap in [('planned_forecast_te_used',.0064),('planned_whole_share',.04),('planned_whole_name',.004),('planned_whole_industry',.016)]:assert accepted[field].le(cap+2e-6).all()
    assert accepted.planned_whole_beta_style.abs().le(.04+2e-6).all() and accepted.guarded_planned_cash.between(-2e-6,.005+2e-6).all()
    assert (accepted.guarded_planned_cash+2e-6>=accepted.guarded_expected_cost).all()
    assert accepted.loc[accepted.trade_date.ne(daily.trade_date.min()),'planned_turnover'].le(.15+2e-6).all()
    same(dec.planned_base_forecast_te*np.sqrt(dec.risk_multiplier),dec.planned_forecast_te_used,'Scaled planned risk',atol=1e-14)
    same(dec.postfill_base_forecast_te*np.sqrt(dec.risk_multiplier),dec.postfill_forecast_te_used,'Scaled post-fill risk',atol=1e-14)
    same(dec.planned_base_forecast_te*np.sqrt(dec.slow_k),dec.planned_slow_forecast_te,'Slow planned risk',atol=1e-14)
    same(dec.postfill_base_forecast_te*np.sqrt(dec.slow_k),dec.postfill_slow_forecast_te,'Slow post-fill risk',atol=1e-14)
    flags=[('used_risk_breach',dec.postfill_forecast_te_used.gt(.008+1e-6)),('base_risk_breach',dec.postfill_base_forecast_te.gt(.008+1e-6)),('slow_risk_breach',dec.postfill_slow_forecast_te.gt(.008+1e-6)),
        ('whole_share_breach',dec.postfill_share.gt(.05+1e-6)),('whole_name_breach',dec.postfill_name.gt(.005+1e-6)),
        ('whole_industry_breach',dec.postfill_industry.gt(.02+1e-6)),('whole_beta_breach',dec.postfill_beta_style.abs().gt(.05+1e-6))]
    for field,values in flags:assert np.array_equal(dec[field],values)
    same(dec.desired_cny,dec[['filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny']].sum(axis=1),'Order intent partition')
    fills=daily.set_index(keys)[['buy_cny','sell_cny']].sum(axis=1);same(dec.filled_cny,[fills.loc[(r.trade_date,r.strategy)] for r in dec.itertuples()],'Executed notional')
    execution=pd.read_csv(study/'execution_summary.csv').set_index('strategy',verify_integrity=True);quality=pd.read_csv(study/'quality.csv').set_index('strategy',verify_integrity=True)
    assert set(execution.index)==set(quality.index)==ARMS
    for arm,g in dec.groupby('strategy'):
        row=execution.loc[arm];assert row.retained_decisions==g.status.str.endswith('_retain_actual').sum()
        for f,_ in flags:assert row[f]==g[f].sum()
        for f in ['desired_cny','filled_cny','missing_input_cny','direction_blocked_cny','capacity_blocked_cny','cash_blocked_cny']:same(row[f],g[f].sum(),'Execution summary '+f)
        same(row.filled_fraction,g.filled_cny.sum()/g.desired_cny.sum(),'Filled fraction',atol=1e-12)
        q=daily.loc[daily.strategy.eq(arm)].sort_values('trade_date');r=quality.loc[arm]
        for field,value in [('max_missing_held_return_weight',q.missing_held_return_weight.max()),('max_outside_weight',q.outside_weight.max()),('terminal_outside_weight',q.outside_weight.iat[-1]),('terminal_cash_weight',q.cash_weight.iat[-1]),('max_postfill_stale_risk_weight',g.postfill_stale_risk_weight.max())]:same(r[field],value,'Residual/stale quality '+field,atol=1e-12)
    rolling=pd.read_csv(study/'realized_rolling_risk.csv')
    assert len(rolling)==len(daily) and not rolling.duplicated(keys).any()
    rp=json.loads((study/'realized_risk_protocol.json').read_text());assert rp['windows_sessions']==[20,252] and not rp['holdout_accessed']
    wide=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    for arm in ARMS:
        rows=rolling.loc[rolling.strategy.eq(arm)].sort_values('trade_date');assert rows.trade_date.tolist()==wide.index.tolist()
        e=(wide[arm]-wide.passive_weekly).to_numpy()
        for window in (20,252):
            expected=np.r_[np.full(window-1,np.nan),np.std(np.lib.stride_tricks.sliding_window_view(e,window),axis=1,ddof=1)*np.sqrt(252)]
            same(rows[f'trailing{window}_tracking_error'],expected,'Actual trailing risk',atol=1e-11)
            assert np.array_equal(rows[f'trailing{window}_available'],np.isfinite(expected))
            assert np.array_equal(rows[f'trailing{window}_exceeds_008'],rows[f'trailing{window}_tracking_error']>.008)
    statuses=json.loads((study/'process_status.json').read_text());assert set(statuses)==ARMS and all(v==0 for v in statuses.values())
    for arm in ARMS:
        complete=json.loads((study/'workers'/f'{arm}_complete.json').read_text());assert complete['completed'] and complete['daily_rows']==1212 and complete['decision_rows']==257
        assert complete['private_parts_sha256']=={p:v for p,v in summary['private_parts_sha256'].items() if p.split('/')[1]==arm}
    assert len(summary['private_parts_sha256'])==40
    report=dict(passed=True,public_only=True,private_payloads_opened=0,holdout_accessed=False,accounting=accounting,statistics=statistics,all_four_controls_exact=True,
        controls_are_frozen_target_replays=True,fast_source_original_builtin_check_failed=True,fast_source_independent_check_passed=True,effective_equals_slow_prefix_daily_exact=True,used_covariance_budget_enforced_base_forecasts_reported_only=True,actual_risk_windows_sessions=[20,252],source_shape_original_builtin_check_failed=True,source_shape_independent_check_passed=True,accepted_new_decisions=len(accepted),total_new_decisions=len(new),retained_new_decisions=len(failed),
        status_counts=dec.groupby(['strategy','status']).size().unstack(fill_value=0).to_dict(orient='index'),
        outer_postfill_forecast_budget_breaches=dec.groupby('strategy')[[f for f,_ in flags]].sum().astype(int).to_dict(orient='index'),
        risk_audit_scope='Public scalar threshold checks; independent private plans audit is required for per-stock alpha, transaction and F/D reconstruction.',
        execution_admitted=False,checker_sha256=digest(Path(__file__)),checker_helper_sha256=digest(Path(accounting_source.__file__)))
    if write:
        (study/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
        (study/'manifest.json').write_text(json.dumps(dict(protocol='fast_risk_portfolios_evidence_v1',validated=True,holdout_accessed=False,
            private_interfaces=dict(plans=dict(path=str(Path('data')/study.name/'plans'),parts_sha256=summary['private_parts_sha256'])),
            files_sha256={str(f.relative_to(study)):digest(f) for f in study.rglob('*') if f.is_file() and f.name!='manifest.json'}),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('--write',action='store_true');a=p.parse_args();check(a.study,a.write)
