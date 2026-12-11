"""Independent public-return statistics audit of three frozen development batches."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT as ROOT

PASSIVE='passive_weekly';OLD='hgb_mean_fast20'
ORIGINAL=['old_mean_horizon5']+[f'N{i}' for i in range(7)]
FIRST=ORIGINAL+['N7','N8'];PRIOR=FIRST+['N9','N10','N11'];ALL=PRIOR+['N1_ownrisk20']
PREFIX='csi1000-research-v2-';SUFFIX='-20261211-v1'
OUT=ROOT/'analysis'/(PREFIX+'statistics-audit'+SUFFIX)
EVALS=dict(first=PREFIX+'evaluation'+SUFFIX,prior=PREFIX+'combined-evaluation'+SUFFIX,complete=PREFIX+'complete-evaluation'+SUFFIX)
STUDIES=[PREFIX+s+SUFFIX for s in ['portfolios','prior-portfolios','ownrisk-portfolios']]
AUDITS=[PREFIX+'portfolios-audit-20261211-v3',PREFIX+'prior-portfolios-audit-20261211-v2',PREFIX+'ownrisk-portfolios-audit'+SUFFIX]
PINNED_CODE={
 'summarize_research_v2.py':'548a1876a7583c8073dd23b992de760d4719b401e1dd5d8358cdee4cd4ae28c6',
 'summarize_combined_research_v2.py':'84256c6db313dab1ac514bd7638e3d8212abd63fd19516dfa54071747c33f48c',
 'summarize_complete_research_v2.py':'77a99b279487fa3771965968b2bee2569883a3826063943b09b502a2e3b674d6',
 'research_v2_statistics_core.py':'a2ecc1fee3a189c9a1d876f45ce21a580875b54cff8a35882f58384e02cc75a7',
 'summarize_final_reserved.py':'5ba65465d800416f1898687e84e6af71d1572bf3bb04d480a7d1a03ac83193b1'}
FLAGS=['used_risk_breach','base_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def put(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def annual_ir(values):
    x=np.asarray(values,float);mean=np.sum(x,axis=-1)/x.shape[-1]
    variance=np.sum((x-mean[...,None])**2,axis=-1)/(x.shape[-1]-1)
    sd=np.sqrt(variance)
    return np.divide(np.sqrt(252)*mean,sd,out=np.zeros_like(mean),where=sd>1e-15)


def step_down(pvalues):
    """Holm step-down via sorted scalar running bound; no external core."""
    p=[float(v) for v in pvalues]
    if any(not np.isfinite(v) or v<0 or v>1 for v in p):raise ValueError('Invalid p')
    adjusted=[0.]*len(p);running=0.
    for rank,index in enumerate(sorted(range(len(p)),key=lambda i:(p[i],i))):
        running=max(running,(len(p)-rank)*p[index]);adjusted[index]=min(1.,running)
    return adjusted


def maximum_drawdown(gross):
    wealth=peak=1.;worst=0.
    for factor in gross:
        wealth*=float(factor);peak=max(peak,wealth);worst=min(worst,wealth/peak-1.)
    return worst


def measure(s,p):
    x=s.net_return.to_numpy(float);y=p.net_return.to_numpy(float);n=len(x)
    if not n>1 or not np.isfinite(np.r_[x,y]).all() or (np.r_[x,y]<=-1).any():raise ValueError('Invalid common returns')
    a=x-y;logs=np.log(1+x)-np.log(1+y)
    te=float(np.sqrt(252*np.sum((a-a.mean())**2)/(n-1)))
    volatility=float(np.sqrt(252*np.sum((x-x.mean())**2)/(n-1)))
    top=sorted(range(n),key=lambda i:(-float(logs[i]),i))[:min(5,n)]
    stressed=logs.copy();stressed[top]=0.
    total=float(np.expm1(252*np.sum(np.log(1+x))/n));relative=float(np.expm1(252*np.sum(logs)/n))
    dd=maximum_drawdown(1+x);rdd=maximum_drawdown((1+x)/(1+y))
    return dict(days=n,first=str(s.trade_date.iat[0]),last=str(s.trade_date.iat[-1]),active_ir=float(annual_ir(a)),
      realized_annual_te=te,annual_arithmetic_active=float(252*np.sum(a)/n),geometric_net_active=relative,
      cumulative_relative=float(np.expm1(np.sum(logs))),annual_total_return=total,
      annual_passive_return=float(np.expm1(252*np.sum(np.log(1+y))/n)),
      total_sharpe_zero_rf=float(252*np.mean(x)/volatility) if volatility else np.nan,annual_total_vol=volatility,
      absolute_max_drawdown=dd,passive_max_drawdown=maximum_drawdown(1+y),relative_max_drawdown=rdd,
      total_calmar=total/abs(dd) if dd<0 else None,relative_calmar=relative/abs(rdd) if rdd<0 else None,
      strategy_fees_cny=float(np.sum(s.fees_cny.to_numpy(float))),passive_fees_cny=float(np.sum(p.fees_cny.to_numpy(float))),
      annual_strategy_cost_fraction=float(252*np.sum(s.cost_fraction.to_numpy(float))/n),
      annual_passive_cost_fraction=float(252*np.sum(p.cost_fraction.to_numpy(float))/n),
      annual_oneway_turnover=float(252*np.sum(s.turnover_one_way.to_numpy(float))/n),
      passive_annual_oneway_turnover=float(252*np.sum(p.turnover_one_way.to_numpy(float))/n),
      top5_log_relative_neutralized_geometric_net_active=float(np.expm1(252*np.sum(stressed)/n)),
      top5_log_relative_contribution=float(np.sum(logs[top])),top5_days=[str(s.trade_date.iat[i]) for i in top],
      start_nav_cny=float(s.nav.iat[0]/(1+x[0])),end_nav_cny=float(s.nav.iat[-1]),
      passive_start_nav_cny=float(p.nav.iat[0]/(1+y[0])),passive_end_nav_cny=float(p.nav.iat[-1]))


def rolling_te(active,span):
    x=np.asarray(active,float);out=np.full(len(x),np.nan)
    if len(x)>=span:
        view=np.lib.stride_tricks.sliding_window_view(x,span)
        out[span-1:]=np.sqrt(np.sum((view-view.mean(axis=1)[:,None])**2,axis=1)/(span-1)*252)
    return out


def paired_statistics(returns,block,candidates,references,families,draws=2000,seed=852):
    n=len(returns);rng=np.random.default_rng(seed);blocks=(n+block-1)//block
    starts=rng.integers(0,n,size=(draws,blocks))
    # One common date index matrix is used for every account, not independent samples.
    indices=np.empty((draws,n),dtype=np.int64)
    for d in range(draws):indices[d]=np.mod(np.add.outer(starts[d],np.arange(block)),n).reshape(-1)[:n]
    p=returns[PASSIVE].to_numpy(float);actual={};boot={}
    for name in returns.columns:
        x=returns[name].to_numpy(float);active=x-p;logrel=np.log1p(x)-np.log1p(p)
        actual[name]=(float(annual_ir(active)),float(np.sum(logrel)/n))
        sample=active[indices];boot_ir=annual_ir(sample)
        boot_log=np.sum(logrel[indices],axis=1)/n
        boot[name]=(boot_ir,boot_log)
    result=[]
    for c in candidates:
        for ref in references:
            di=actual[c][0]-actual[ref][0];dl=actual[c][1]-actual[ref][1]
            bi=boot[c][0]-boot[ref][0];bl=boot[c][1]-boot[ref][1]
            lo,hi=np.percentile(bi,[2.5,97.5]);ll,lh=np.percentile(bl,[2.5,97.5])
            result.append(dict(candidate=c,reference=ref,block_sessions=block,draws=draws,seed=seed,
              delta_active_ir=di,delta_ir_ci_low=float(lo),delta_ir_ci_high=float(hi),
              delta_ir_centered_one_sided_p=(1+int(np.sum((bi-di)>=di)))/(draws+1),
              geometric_net_increment=float(np.expm1(252*dl)),net_increment_ci_low=float(np.expm1(252*ll)),net_increment_ci_high=float(np.expm1(252*lh)),
              net_centered_one_sided_p=(1+int(np.sum((bl-dl)>=dl)))/(draws+1)))
    for size,names in families.items():
        selected=[r for r in result if r['candidate'] in names];assert len(selected)==size
        for metric in ['delta_ir','net']:
            corrected=step_down([r[metric+'_centered_one_sided_p'] for r in selected])
            for r,value in zip(selected,corrected):r[f'holm{size}_{metric}']=value
    return result


def gate_record(candidate,metrics,risk,decisions,paired,family,style):
    m=metrics[candidate,'full'];selected=decisions.loc[decisions.strategy.eq(candidate)];assert len(selected)==257
    counts={c:int(selected[c].sum()) for c in FLAGS}
    peak=float(np.nanmax(risk[candidate,252]));annual=all(metrics[candidate,str(y)]['geometric_net_active']>0 for y in range(2020,2025))
    values=dict(ir_at_least2=bool(m['active_ir']>=2),positive_net=bool(m['geometric_net_active']>0),
      actual_te_within008=bool(m['realized_annual_te']<=.008),max252_within008=bool(peak<=.008),no_outer_flags=not any(counts.values()))
    if style=='complete':values['all_years_positive']=annual
    matches=[r for r in paired if r['candidate']==candidate and r['reference']==OLD]
    robust=all(r['net_increment_ci_low']>0 and r[f'holm{family}_net']<.05 and (style!='first' or r['geometric_net_increment']>0) for r in matches)
    result=dict(candidate=candidate,numeric_target_met=all(values.values()),**values,max252=peak,outer_counts=counts,
      robust_net_increment_to_old_mean=robust,independent_holdout_validated=False)
    if style=='first':
        for old,new in [('positive_net','net_active_positive'),('actual_te_within008','actual_te_at_most008'),('max252_within008','max252_te_at_most008'),('no_outer_flags','no_postfill_outer_flags'),('max252','max252_te'),('outer_counts','postfill_flag_counts')]:result[new]=result.pop(old)
    return result


def scalar_check(actual,expected,label):
    if isinstance(expected,(dict,list)):
        if isinstance(actual,str):actual=ast.literal_eval(actual)
        assert actual==expected,label;return 0.
    if isinstance(expected,str):assert actual==expected,label;return 0.
    if isinstance(expected,(bool,int,np.integer)) or label.rsplit(':',1)[-1] in ['draws','seed','block_sessions','days']:
        assert actual==expected,label;return 0.
    a=np.nan if actual is None else float(actual);b=np.nan if expected is None else float(expected)
    if np.isnan(a) and np.isnan(b):return 0.
    if 'one_sided_p' in label or 'holm' in label:assert a==b,label;return 0.
    money='cny' in label
    np.testing.assert_allclose(a,b,rtol=1e-13 if money else 1e-11,atol=1e-5 if money else 1e-11,equal_nan=True,err_msg=label)
    return abs(a-b) if np.isfinite(a) and np.isfinite(b) else 0.


def check_rows(path,expected,keys):
    actual=pd.read_csv(path,float_precision='round_trip');target=pd.DataFrame(expected)
    assert set(actual.columns)==set(target.columns),(path.name,'columns',set(actual.columns)^set(target.columns))
    assert len(actual)==len(target) and not actual.duplicated(keys).any()
    a=actual.set_index(keys);b=target.set_index(keys);assert set(a.index)==set(b.index)
    error=0.
    for key,row in b.iterrows():
        for col,value in row.items():error=max(error,scalar_check(a.loc[key,col],value,f'{path.name}:{col}'))
    return dict(file=path.parent.name+'/'+path.name,rows=len(target),columns=len(target.columns),maximum_absolute_error=error)


def package(name,require_passed=True):
    path=ROOT/'analysis'/name;m=read(path/'manifest.json')
    if require_passed:assert m['passed'] is True
    for f,h in m['files_sha256'].items():assert digest(path/f)==h,(name,f)
    return path,m


def prepare():
    if OUT.exists():raise FileExistsError('New audit directory required')
    sources={str(ROOT/'scripts'/n):h for n,h in PINNED_CODE.items()}
    for p,h in sources.items():assert digest(p)==h,p
    sources.update({str(Path(__file__)):digest(Path(__file__)),str(ROOT/'tests/test_audit_research_v2_statistics.py'):digest(ROOT/'tests/test_audit_research_v2_statistics.py')})
    repair=ROOT/'analysis/csi1000-research-v2-statistics-audit-source-repair-20261211-v1/receipt.json'
    sources[str(repair)]=digest(repair)
    OUT.mkdir(parents=True)
    put(OUT/'protocol.json',dict(source_pins=sources,scope='2020-2024 public complete packet and original nested evaluations only',post2024_access=False,
      financial_audit_gates=dict(zip(STUDIES,AUDITS)),independent_core=True,blocks=[20,60],draws=2000,seed=852,
      IR='IR(candidate-passive)-IR(reference-passive), not IR(candidate-reference)',
      inference='Paired circular blocks, centered one-sided approximate null, percentile intervals; Holm separately for IR/net and each block, nested28/26/20/16 plus matched1.',
      tolerance='Discrete counts, p values, Holm, dates, strings, flags exact; numeric ratios/IR atol=rtol=1e-11; CNY atol1e-5 and rtol1e-13. Not a new acceptance budget.'))


def run():
    protocol=read(OUT/'protocol.json')
    for p,h in protocol['source_pins'].items():assert digest(p)==h,p
    assert sorted(p.name for p in OUT.iterdir())==['protocol.json']
    finance={};study_paths={}
    for study,audit in zip(STUDIES,AUDITS):
        path,m=package(study);ap,am=package(audit)
        assert am['study_manifest_sha256']==digest(path/'manifest.json')
        finance[audit]=digest(ap/'manifest.json');study_paths[study]=path
    evaluations={}
    for k,v in EVALS.items():
        path,m=package(v,require_passed=k!='first')
        code={'first':'summarize_research_v2.py','prior':'summarize_combined_research_v2.py','complete':'summarize_complete_research_v2.py'}[k]
        assert m['producer_sha256' if k=='first' else 'source_sha256']==PINNED_CODE[code]
        if k!='first':assert m['statistics_core_sha256']==PINNED_CODE['research_v2_statistics_core.py']
        evaluations[k]=path
    main=evaluations['complete'];daily=pd.read_csv(main/'daily.csv',float_precision='round_trip')
    assert not daily.duplicated(['strategy','trade_date']).any()
    returns=daily.pivot(index='trade_date',columns='strategy',values='net_return').sort_index()
    assert len(returns)==1212 and set(returns)==set([PASSIVE,OLD,*ALL]) and not returns.isna().any(axis=None)
    assert (returns.index[0],returns.index[-1])==('2020-01-02','2024-12-31')
    groups={c:g.sort_values('trade_date').reset_index(drop=True) for c,g in daily.groupby('strategy')}
    for study,path in study_paths.items():
        original=pd.read_csv(path/'daily.csv',float_precision='round_trip')
        for c,g in original.groupby('strategy'):
            a=groups[c];b=g.sort_values('trade_date').reset_index(drop=True)
            pd.testing.assert_frame_equal(a[b.columns],b,check_exact=True)
    records={};risk={};passive=groups[PASSIVE]
    for c in [OLD,*ALL]:
        s=groups[c];assert s.trade_date.equals(passive.trade_date)
        for w in ['full']+[str(y) for y in range(2020,2025)]:
            mask=np.ones(len(s),bool) if w=='full' else s.trade_date.str.startswith(w).to_numpy()
            records[c,w]=measure(s.loc[mask].reset_index(drop=True),passive.loc[mask].reset_index(drop=True))
        for span in [20,252]:risk[c,span]=rolling_te(s.net_return.to_numpy()-passive.net_return.to_numpy(),span)
    paired=[];matched=[]
    for block in [20,60]:
        paired.extend(paired_statistics(returns,block,ALL,[OLD,PASSIVE],{28:ALL,26:PRIOR,20:FIRST,16:ORIGINAL}))
        matched.extend(paired_statistics(returns,block,['N1_ownrisk20'],['N1'],{1:['N1_ownrisk20']}))
    decisions=pd.concat([pd.read_csv(study_paths[s]/'decisions.csv').loc[lambda x:x.strategy.isin(names)]
      for s,names in zip(STUDIES,[FIRST,['N9','N10','N11'],['N1_ownrisk20']])],ignore_index=True)
    results=[];gates_checked=0
    for label,names,families in [('first',FIRST,[20,16]),('prior',PRIOR,[26,20,16]),('complete',ALL,[28,26,20,16])]:
        path=evaluations[label]
        metricrows=[dict(candidate=c,window=w,**records[c,w]) for c in [OLD,*names] for w in ['full']+[str(y) for y in range(2020,2025)]]
        results.append(check_rows(path/'metrics.csv',metricrows,['candidate','window']))
        prows=[]
        for r in paired:
            if r['candidate'] not in names:continue
            row={k:v for k,v in r.items() if not k.startswith('holm') or any(k.startswith(f'holm{f}_') for f in families)}
            if label=='first':row={('original_'+k if k.startswith('holm16_') else k):v for k,v in row.items()}
            prows.append(row)
        results.append(check_rows(path/'paired.csv',prows,['candidate','reference','block_sessions']))
        published_risk=pd.read_csv(path/'realized_risk.csv',float_precision='round_trip')
        assert len(published_risk)==len(names+[OLD])*1212*2
        max_risk_error=0.
        for (c,span),g in published_risk.groupby(['candidate','window']):
            g=g.sort_values('trade_date');assert g.trade_date.tolist()==returns.index.tolist()
            max_risk_error=max(max_risk_error,float(np.nanmax(np.abs(g.realized_te.to_numpy()-risk[c,int(span)]))))
            np.testing.assert_allclose(g.realized_te,risk[c,int(span)],rtol=1e-10,atol=1e-12,equal_nan=True)
        results.append(dict(file=path.name+'/realized_risk.csv',rows=len(published_risk),columns=len(published_risk.columns),maximum_absolute_error=max_risk_error))
        summary=read(path/'summary.json');expected_gates=[gate_record(c,records,risk,decisions,paired,2*len(names),label) for c in names]
        actual={r['candidate']:r for r in summary['gates']};assert set(actual)==set(names)
        for r in expected_gates:
            assert set(actual[r['candidate']])==set(r)
            for k,v in r.items():scalar_check(actual[r['candidate']][k],v,'gate '+k)
        gates_checked+=len(expected_gates)
        if label=='first':assert summary['source_manifest_sha256']==digest(study_paths[STUDIES[0]]/'manifest.json')
        else:
            for s in STUDIES[:2 if label=='prior' else 3]:assert summary['source_manifest_sha256'][s]==digest(study_paths[s]/'manifest.json')
        if label!='first':
            sub=pd.read_csv(path/'daily.csv',float_precision='round_trip')
            target=daily.loc[daily.strategy.isin([PASSIVE,OLD,*names])].sort_values(['trade_date','strategy']).reset_index(drop=True)
            pd.testing.assert_frame_equal(sub.sort_values(['trade_date','strategy']).reset_index(drop=True),target[sub.columns],check_exact=True)
        assert summary['formal_trading_admission'] is False and summary['pristine_sample_claim'] is False
    results.append(check_rows(main/'matched_risk.csv',matched,['candidate','reference','block_sessions']))
    pd.DataFrame(results).to_csv(OUT/'checks.csv',index=False)
    # Diagnostic maxima are reconstructed from complete 252-session windows, not annual slices.
    pd.DataFrame([dict(candidate=c,maximum_complete252_te=float(np.nanmax(risk[c,252])),
      peak252_date=str(returns.index[int(np.nanargmax(risk[c,252]))]),complete252_windows=int(np.isfinite(risk[c,252]).sum()),
      positive_years=sum(records[c,str(y)]['geometric_net_active']>0 for y in range(2020,2025))) for c in [OLD,*ALL]]).to_csv(OUT/'risk_year_checks.csv',index=False)
    sources={v:digest(ROOT/'analysis'/v/'manifest.json') for v in EVALS.values()}
    put(OUT/'receipt.json',dict(passed=True,source_sha256=digest(Path(__file__)),evaluation_manifests_sha256=sources,
      financial_audit_manifests_sha256=finance,source_days=1212,accounts=16,metric_rows_verified=240,paired_rows_verified=150,
      gates_verified=gates_checked,paired_columns_fully_verified=True,pvalues_and_Holm_exact=True,draws=2000,seed=852,blocks=[20,60],
      nested_families=[28,26,20,16],matched_risk_family=1,post2024_accessed=False,models_fitted=0,economic_replays=0,
      limitation='Checks the frozen descriptive statistics. Paired bootstrap assumes the fixed return path; it does not resample training, reference feedback or execution, undo research selection, or create independent holdout evidence.'))
    put(OUT/'manifest.json',dict(passed=True,source_sha256=digest(Path(__file__)),evaluation_manifests_sha256=sources,
      financial_audit_manifests_sha256=finance,files_sha256={p.name:digest(p) for p in OUT.iterdir()}))
    print('PASS independent research-v2 statistics audit')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','run','check']:g.add_argument('--'+mode,action='store_true')
    a=p.parse_args()
    if a.prepare:prepare()
    elif a.check:
        m=read(OUT/'manifest.json');assert m['passed'] and m['source_sha256']==digest(Path(__file__))
        for f,h in m['files_sha256'].items():assert digest(OUT/f)==h
        for name,h in {**m['evaluation_manifests_sha256'],**m['financial_audit_manifests_sha256']}.items():assert digest(ROOT/'analysis'/name/'manifest.json')==h
        print('PASS statistics audit receipts')
    else:
        try:run()
        except BaseException:
            import traceback
            if OUT.exists():
                with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
