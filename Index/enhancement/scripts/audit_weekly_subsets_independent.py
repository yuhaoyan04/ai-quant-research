"""Independent subset-policy, full-account factor-risk and exact diffuse-control audit."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

ARMS={'passive_weekly',*[f'{s}_{m}' for s in ['momentum','trend','causal'] for m in ['diffuse','subset']]}
TOL=2e-6


def digest(path):
    import hashlib
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def near(a,b,label,tol=1e-10):
    if not np.allclose(a,b,atol=tol,rtol=1e-10,equal_nan=False):raise AssertionError(label)


def portfolio_risk(root,d,active):
    root,d,active=np.asarray(root,float),np.asarray(d,float),np.asarray(active,float)
    if root.ndim!=2 or root.shape[1]!=len(d) or d.shape!=active.shape:raise ValueError('Risk dimension mismatch')
    if not all(np.isfinite(x).all() for x in [root,d,active]) or not (d>0).all():raise ValueError('Nonfinite or nonpositive model risk')
    common=float(np.square(root@active).sum());specific=float(d@active**2)
    return dict(common_daily_variance=common,specific_daily_variance=specific,total_daily_variance=common+specific,annual_tracking_error=float(np.sqrt(252*(common+specific))))


def selection_check(b,current,target,selected,locked,outside,applied,policy):
    b,current,target=map(lambda x:np.asarray(x,float),(b,current,target))
    selected,locked,outside=map(lambda x:np.asarray(x,bool),(selected,locked,outside))
    assert all(x.shape==b.shape for x in [current,target,selected,locked,outside])
    assert np.isfinite(np.r_[b,current,target]).all()
    assert (target>=-TOL).all()
    assert (target[outside]<=current[outside]+TOL).all(),'New basket-external purchase'
    near(target[locked],current[locked],'Locked positions changed',TOL)
    domain=(b>0)&(~selected)
    old_over=domain&(current>b+1e-12)
    if applied:
        assert (target[old_over]<=current[old_over]+TOL).all(),'Nonselected inherited overweight increased'
        if policy=='carry':
            assert (target[domain]-b[domain]<=np.maximum(current-b,0)[domain]+TOL).all(),'Carry subset bound breached'
        elif policy=='strict':
            assert (target[domain]<=b[domain]+TOL).all(),'Strict subset bound breached'
        else:raise AssertionError('Applied subset requires explicit strict/carry policy')
    return dict(nonselected_inherited_overweight_count=int(old_over.sum()),nonselected_overweight_increase_max=float(np.maximum(target-current,0)[old_over].max()) if old_over.any() else 0.,outside_added_weight=float(np.maximum(target-current,0)[outside].sum()),locked_max_change=float(np.abs(target-current)[locked].max()) if locked.any() else 0.)


def ledger_check(daily):
    assert set(daily.strategy)==ARMS and not daily.duplicated(['trade_date','strategy']).any()
    assert daily.trade_date.min()>='2020-01-01' and daily.trade_date.max()<='2024-12-31'
    assert np.isfinite(daily.select_dtypes(include='number')).all(axis=None)
    calendar=daily.pivot(index='trade_date',columns='strategy',values='nav');assert not calendar.isna().any(axis=None)
    for _,g in daily.groupby('strategy'):
        g=g.sort_values('trade_date');prior=np.r_[1e9,g.nav.to_numpy()[:-1]]
        for a,b,label in [(g.prior_stock_cny+g.prior_cash_cny,prior,'prior NAV'),(g.opening_stock_cny+g.buy_cny-g.sell_cny,g.post_trade_stock_cny,'stock balance'),(g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,g.post_trade_cash_cny,'cash balance'),(g.close_stock_cny+g.post_trade_cash_cny,g.nav,'closing NAV'),(prior+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,g.nav,'P&L balance')]:near(a,b,label,.01)
        near(g.net_return,g.nav/prior-1,'daily returns',2e-14)
        assert (g[['buy_cny','sell_cny','fees_cny','post_trade_cash_cny']]>=-1e-5).all(axis=None)
    return len(calendar)


def exact_diffuse(study,reference):
    report={}
    for file,keys in [('daily.csv',['trade_date','strategy']),('decisions.csv',['trade_date','strategy']),('metrics.csv',['window','strategy'])]:
        old=pd.read_csv(reference/file);now=pd.read_csv(study/file)
        old=old.loc[old.strategy.isin(['passive_weekly','newrank_guarded'])].copy()
        old.strategy=old.strategy.replace({'newrank_guarded':'causal_diffuse'})
        now=now.loc[now.strategy.isin(['passive_weekly','causal_diffuse'])].copy()
        if file=='metrics.csv':now=now.loc[now.window.isin(old.window)]
        original_cols=[c for c in old if not c.lower().startswith('holm')]
        if file=='decisions.csv':
            # The new engine deliberately omits legacy partial-risk diagnostics.
            cols=[c for c in original_cols if c in now]
        else:
            cols=original_cols
            assert set(cols)<=set(now),f'{file} lost original fields: {set(cols)-set(now)}'
        left=old[cols].sort_values(keys).reset_index(drop=True);right=now[cols].sort_values(keys).reset_index(drop=True)
        if file!='daily.csv':
            differences={}
            tolerance=1e-10 if file=='decisions.csv' else 1e-12
            for column in cols:
                if pd.api.types.is_float_dtype(left[column]) and column!='p_two_sided':
                    assert np.allclose(left[column],right[column],rtol=tolerance,atol=tolerance,equal_nan=True),f'Numerical diagnostic changed: {column}'
                    delta=np.abs(left[column].to_numpy(float)-right[column].to_numpy(float))
                    differences[column]=float(np.nanmax(delta)) if np.isfinite(delta).any() else 0.
                else:pd.testing.assert_series_equal(left[column],right[column],check_exact=True)
        else:
            differences={}
            pd.testing.assert_frame_equal(left,right,check_exact=True)
        report[file]=dict(rows=len(old),comparison='exact all fields' if file=='daily.csv' else 'tokens/counts/p-values exact; float tolerance '+str(tolerance),compared_original_fields=cols,numerical_diagnostic_max_absolute_differences=differences,not_exported_old_diagnostics=[c for c in original_cols if c not in now],holm_excluded_only=file=='metrics.csv')
    return report


def field(frame,names,required=True):
    for name in names:
        if name in frame:return name
    if required:raise ValueError(f'Missing private state field, expected one of {names}')


def private_state_check(path,signals_path,risk_path,decisions,daily=None,year=None,context_cache=None,signal_cache=None):
    """Per-security plans are read privately; only aggregate verification is returned."""
    filters=None if year is None else [('trade_date','>=',f'{year}-01-01'),('trade_date','<=',f'{year}-12-31')]
    f=pd.read_parquet(path,filters=filters)
    signal=signal_cache if signal_cache is not None else pd.read_parquet(signals_path).set_index(['trade_date','security_id'],verify_integrity=True)
    if context_cache is None:
        with Path(risk_path).open('rb') as stream:contexts=pickle.load(stream)
    else:contexts=context_cache
    if year is not None:decisions=decisions.loc[decisions.trade_date.str.startswith(str(year))]
    actual_keys=set(map(tuple,f[['trade_date','strategy']].drop_duplicates().to_numpy()))
    expected_keys=set(map(tuple,decisions[['trade_date','strategy']].to_numpy()))
    assert actual_keys==expected_keys,'Private state coverage differs from decision ledger'
    daily_index=None if daily is None else daily.set_index(['trade_date','strategy'],verify_integrity=True)
    aliases=dict(b=field(f,['benchmark_weight','b']),current=field(f,['current_weight','current']),target=field(f,['target_weight','target']),selected=field(f,['selected','selection_mask']),locked=field(f,['locked']),outside=field(f,['outside']),applied=field(f,['mask_applied','subset_applied']),policy=field(f,['mask_policy','subset_policy']))
    records=[];decision_index=decisions.set_index(['trade_date','strategy'],verify_integrity=True)
    for (day,arm),g in f.groupby(['trade_date','strategy'],sort=True):
        assert day<='2024-12-31';assert not g.security_id.duplicated().any()
        c=contexts[day];loc=c['ids'].get_indexer(g.security_id);assert (loc>=0).all()
        assert c['signal_date']<c['risk_date']<day
        assert 'value' not in c['factor_names'] and len(c['factor_names'])==24
        applied=g[aliases['applied']].unique();policy=g[aliases['policy']].fillna('none').unique()
        assert len(applied)==1 and len(policy)==1
        b,cur,w=[g[aliases[k]].to_numpy(float) for k in ['b','current','target']]
        assert abs(b.sum()-1)<1e-8 and (b>=0).all() and (cur>=0).all()
        assert np.array_equal(g[aliases['outside']].to_numpy(bool),b==0),'Outside membership differs from zero benchmark weight'
        if daily_index is not None:
            account=daily_index.loc[(day,arm)]
            near(cur.sum(),account.prior_stock_cny/(account.prior_stock_cny+account.prior_cash_cny),'Omitted prior holdings',1e-10)
        lock_applies=(arm!='passive_weekly')
        if 'optimizer_lock_applies' in g:
            assert g.optimizer_lock_applies.eq(lock_applies).all()
        enforced_locks=g[aliases['locked']].to_numpy(bool)&lock_applies
        checks=selection_check(b,cur,w,g[aliases['selected']],enforced_locks,g[aliases['outside']],bool(applied[0]),str(policy[0]))
        if arm!='passive_weekly':
            leg,kind=arm.split('_',1);src=signal.reindex(pd.MultiIndex.from_arrays([[day]*len(g),g.security_id]))
            selected=src['selected_'+leg].astype('boolean').fillna(False).to_numpy(bool)
            assert np.array_equal(g[aliases['selected']].to_numpy(bool),selected),'Selection membership differs from frozen industry mask'
            warm=bool(src.warmup.dropna().unique().item())
            assert bool(applied[0])==(kind=='subset' and not warm),'Warmup or diffuse mask applied incorrectly'
            signal_dates=src.signal_date.dropna().unique();assert len(signal_dates)==1 and signal_dates[0]==c['risk_date']<day
            alpha_col=field(g,['expected_alpha','alpha'],False)
            if alpha_col:
                alpha=np.zeros(len(g)) if warm else .0025*src['score_'+leg].fillna(0).to_numpy(float)
                near(g[alpha_col],alpha,'Frozen alpha or warmup changed',1e-12)
        a=w-b;r=portfolio_risk(c['root'][:,loc],c['d'][loc],a)
        row=decision_index.loc[(day,arm)]
        plan_cash=1-w.sum();plan_share=(np.abs(a).sum()+plan_cash)/2
        plan_beta=c['beta_style'][loc]@a;plan_industry=np.abs(c['h'][loc].T@a).max()
        for key,value in [('planned_whole_share',plan_share),('planned_whole_beta_style',plan_beta),('planned_whole_industry',plan_industry),('planned_whole_name',np.abs(a).max())]:
            if key in row:near(row[key],value,'Private plan '+key,1e-10)
        buys=field(g,['buy_cny','actual_buy_cny'],False);sells=field(g,['sell_cny','actual_sell_cny'],False)
        numeric_trades={}
        if buys:
            navbase=float(g.prior_nav_cny.iloc[0]) if 'prior_nav_cny' in g else float(daily_index.loc[(day,arm)].prior_stock_cny+daily_index.loc[(day,arm)].prior_cash_cny)
            overnight=np.ones(len(g))
            if daily_index is not None and 'current_open_weight' in g:
                account=daily_index.loc[(day,arm)];opennav=account.opening_stock_cny+account.prior_cash_cny
                positive=cur>0
                overnight[positive]=g.current_open_weight.to_numpy(float)[positive]*opennav/(cur[positive]*navbase)
            assert np.isfinite(overnight).all() and (overnight>0).all()
            buy_weight=g[buys].to_numpy(float)/(navbase*overnight)
            sell_weight=np.zeros(len(g)) if not sells else g[sells].to_numpy(float)/(navbase*overnight)
            outside=g[aliases['outside']].to_numpy(bool)
            old_over=(b>0)&(~g[aliases['selected']].to_numpy(bool))&(cur>b+1e-12)
            assert (buy_weight[outside]<=TOL).all(),'Outside buy exceeds declared weight tolerance'
            assert (g.loc[outside&(cur==0),buys]<=1e-5).all(),'Entirely new basket-external position'
            if bool(applied[0]):assert (buy_weight[old_over]<=TOL).all(),'Inherited overweight buy exceeds declared weight tolerance'
            assert ((buy_weight+sell_weight)[enforced_locks]<=TOL).all(),'Locked trade exceeds declared weight tolerance'
            positive=cur>0
            assert (buy_weight[positive]<=np.maximum(w-cur,0)[positive]+1e-12).all(),'Execution buys exceed frozen plan quantities'
            assert (sell_weight[positive]<=np.maximum(cur-w,0)[positive]+1e-12).all(),'Execution sells exceed frozen plan quantities'
            def maximum(x):return float(np.max(x)) if len(x) else 0.
            numeric_trades=dict(raw_outside_buy_cny=float(g.loc[outside,buys].sum()),raw_restricted_inherited_buy_cny=float(g.loc[old_over,buys].sum()) if bool(applied[0]) else 0.,raw_locked_buy_cny=float(g.loc[enforced_locks,buys].sum()),raw_locked_sell_cny=float(g.loc[enforced_locks,sells].sum()) if sells else 0.,max_outside_buy_equivalent_prior_weight=maximum(buy_weight[outside]),max_restricted_inherited_buy_equivalent_prior_weight=maximum(buy_weight[old_over]) if bool(applied[0]) else 0.,max_locked_trade_equivalent_prior_weight=maximum((buy_weight+sell_weight)[enforced_locks]))
        if 'planned_fresh_te' in row:near(row.planned_fresh_te,r['annual_tracking_error'],'Private planned F/D TE',1e-10)
        post=field(g,['postfill_weight','actual_weight'],False);benchmark_open=field(g,['benchmark_open_weight','b_open'],False)
        post_verified=False
        selected_mask=g[aliases['selected']].to_numpy(bool)&(b>0)
        nonselected_current=(~selected_mask)&(b>0)
        inherited=nonselected_current&(cur>b+1e-12)
        composition=dict(selected_eligible_count=int(selected_mask.sum()),selected_target_positive_count=int(((a>1e-12)&selected_mask).sum()),selected_target_material_positive_count=int(((a>TOL)&selected_mask).sum()),selected_target_positive_weight=float(np.maximum(a,0)[selected_mask].sum()),nonselected_inherited_positive_active_weight=float(np.maximum(a,0)[inherited].sum()),nonselected_other_positive_active_weight=float(np.maximum(a,0)[nonselected_current&~inherited].sum()),outside_target_weight=float(w[b==0].sum()),target_long_count=int((w>TOL).sum()),new_selected_overweight_weight=float(np.maximum(w-np.maximum(b,cur),0)[selected_mask].sum()))
        near(sum([composition['selected_target_positive_weight'],float(np.maximum(a,0)[nonselected_current].sum()),composition['outside_target_weight']]),np.maximum(a,0).sum(),'Positive active decomposition',1e-12)
        if post and benchmark_open:
            if daily_index is not None:
                account=daily_index.loc[(day,arm)]
                near(g[post].sum(),account.post_trade_stock_cny/(account.post_trade_stock_cny+account.post_trade_cash_cny),'Omitted post-fill holdings',1e-10)
            near(g[benchmark_open].sum(),1.,'Opening benchmark normalization',1e-10)
            if daily_index is not None and 'current_open_weight' in g and buys and sells:
                opennav=account.opening_stock_cny+account.prior_cash_cny
                postnav=account.post_trade_stock_cny+account.post_trade_cash_cny
                near(g[post]*postnav,g.current_open_weight*opennav+g[buys]-g[sells],'Per-stock execution quantity conservation',1e-5)
            post_a=g[post].to_numpy(float)-g[benchmark_open].to_numpy(float);actual=portfolio_risk(c['root'][:,loc],c['d'][loc],post_a)
            te_name='whole_te' if 'whole_te' in row else 'postfill_forecast_te'
            near(row[te_name],actual['annual_tracking_error'],'Whole-account postfill F/D risk',1e-10)
            if 'whole_beta_style' in row:near(row.whole_beta_style,c['beta_style'][loc]@post_a,'Whole beta',1e-10)
            if 'whole_industry' in row:near(row.whole_industry,np.abs(c['h'][loc].T@post_a).max(),'Whole industry',1e-10)
            if 'whole_name' in row:near(row.whole_name,np.abs(post_a).max(),'Whole name',1e-10)
            if daily_index is not None:
                cash=account.post_trade_cash_cny/(account.post_trade_stock_cny+account.post_trade_cash_cny)
                share=(np.abs(post_a).sum()+cash)/2
                for share_col in ['realized_active_share','whole_share']:
                    if share_col in row:near(row[share_col],share,'Whole active share including cash',1e-10)
            for key,mask in [('whole_fresh_stale_weight',c['stale'][loc]),('whole_style_stale_weight',c['beta_style_stale'][loc])]:
                if key in row:near(row[key],g[post].to_numpy(float)[mask].sum(),'Retained uncertain exposure '+key,1e-10)
            composition.update(outside_postfill_weight=float(g.loc[b==0,post].sum()),postfill_long_count=int((g[post]>TOL).sum()))
            post_verified=True
        records.append(dict(trade_date=day,strategy=arm,mask_applied=bool(applied[0]),mask_policy=str(policy[0]),private_plan_rows=len(g),planned_te=r['annual_tracking_error'],postfill_risk_independently_verified=post_verified,**composition,**numeric_trades,**checks))
    return pd.DataFrame(records)


def verify_source_pins(pins,study):
    index_root=Path(study).resolve().parents[2]
    checked=skipped=0
    for recorded,expected in pins.items():
        parts=Path(recorded).parts
        if 'Index' not in parts:raise ValueError('Unexpected source reference outside Index')
        relative=Path(*parts[len(parts)-1-list(reversed(parts)).index('Index')+1:])
        if relative.parts[:2]==('enhancement','data'):
            skipped+=1;continue
        local=(index_root/relative).resolve()
        if not local.is_relative_to(index_root):raise ValueError('Source reference escapes checkout')
        if not local.is_file():raise FileNotFoundError(f'Checkout source/receipt missing: {relative}')
        assert digest(local)==expected,f'Checkout source/receipt hash changed: {relative}'
        checked+=1
    return dict(public_checkout_files_checked=checked,private_hash_only_references=skipped,original_absolute_path_fallback=False)


def run(args):
    output=args.output
    if (output/'manifest.json').exists():raise ValueError('Audit already finalized')
    output.mkdir(parents=True,exist_ok=True)
    study=args.study
    # Public references always come from the selected checkout, never recorded root paths.
    args.reference=study.parent/args.reference.name
    producer=json.loads((study/'summary.json').read_text());protocol=json.loads((study/'protocol.json').read_text())
    pin_report=verify_source_pins(protocol['source_pins'],study)
    daily=pd.read_csv(study/'daily.csv');decisions=pd.read_csv(study/'decisions.csv')
    days=ledger_check(daily);control=exact_diffuse(study,args.reference)
    report=dict(scope='independent_subset_fixed_design_audit',holdout_accessed=False,days=days,candidates=6,passive=1,ledger_and_pnl_verified=True,causal_diffuse_exact=control,private_stock_outputs_published=False,private_inputs_opened=3 if args.states else 0,source_resolution=pin_report)
    if args.states:
        assert digest(args.states)==producer['private_plan_sha256'],'Private plan content changed'
        pinned=protocol['source_pins']
        for local in [args.signals,args.risk_package/'risk_contexts.pkl']:
            matches=[h for name,h in pinned.items() if Path(name).parts[-3:]==local.parts[-3:]]
            assert len(matches)==1 and digest(local)==matches[0],'Private risk/signal content changed'
        print('Public ledger/control/source pins pass; loading cached risk and signal contracts',flush=True)
        with (args.risk_package/'risk_contexts.pkl').open('rb') as stream:context_cache=pickle.load(stream)
        signal_cache=pd.read_parquet(args.signals).set_index(['trade_date','security_id'],verify_integrity=True)
        parts=[]
        for year in range(2020,2025):
            print(f'Auditing private state year {year}',flush=True)
            part=private_state_check(args.states,args.signals,args.risk_package/'risk_contexts.pkl',decisions,daily,year,context_cache,signal_cache)
            part.to_csv(output/f'private_state_checks_{year}.csv',index=False)
            parts.append(part)
            print(f'Year {year} passed: {len(part)} account-decision groups',flush=True)
        result=pd.concat(parts,ignore_index=True)
        result.to_csv(output/'private_state_aggregate_checks.csv',index=False)
        report.update(private_plan_mask_checks=True,all_postfill_risk_independently_verified=bool(result.postfill_risk_independently_verified.all()),private_plan_groups=len(result))
    else:report.update(private_plan_mask_checks=False,limitation='No private plan-state interface supplied; public scalar flags do not independently prove per-security selection or covariance arithmetic.')
    report['source_sha256']=digest(Path(__file__))
    (output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    (output/'manifest.json').write_text(json.dumps(dict(scope=report['scope'],holdout_accessed=False,source_study_receipt_name='manifest.json' if (study/'manifest.json').exists() else 'summary.json',source_study_receipt_sha256=digest(study/('manifest.json' if (study/'manifest.json').exists() else 'summary.json')),reference_manifest_sha256=digest(args.reference/'manifest.json'),private_inputs_sha256={} if not args.states else dict(plans=digest(args.states),signals=digest(args.signals),risk_contexts=digest(args.risk_package/'risk_contexts.pkl')),files_sha256={p.name:digest(p) for p in output.iterdir() if p.is_file() and p.name!='manifest.json'}),indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,default=root/'analysis/csi1000-weekly-subsets-20261210-v1');p.add_argument('--reference',type=Path,default=root/'analysis/csi1000-newrank-guarded-20261210-v2');p.add_argument('--states',type=Path);p.add_argument('--signals',type=Path,default=root/'data/csi1000-industry-subsets-20261210-v1/scores.parquet');p.add_argument('--risk-package',type=Path,default=root/'data/fresh-adjusted-risk-20261210-v5');p.add_argument('--output',type=Path,default=root/'analysis/csi1000-subset-independent-audit-20261210-v1');run(p.parse_args())
