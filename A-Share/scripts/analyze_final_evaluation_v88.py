"""Evaluate two locked accounts; the secondary clock cannot replace the primary."""
import json
from pathlib import Path
import numpy as np,pandas as pd,yaml
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.performance_attribution_v82 import align_total_return,hac_regression
from quant_research.account_audit_v77 import metrics
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_final_evaluation_v88'


def model_diagnostics(label,keys,labels):
    p=np.load(B/f'predictions/{label}.npy',mmap_mode='r')
    f=keys[['security_id','trade_date']].merge(labels[['security_id','trade_date',label]],on=['security_id','trade_date'],how='left',validate='one_to_one')
    rows=[]
    for d,g in f.assign(prediction=np.asarray(p,float)).groupby('trade_date'):
        ok=np.isfinite(g[label]);v=g.loc[ok]
        ic=float(np.corrcoef(rankdata(v.prediction),rankdata(v[label]))[0,1]) if len(v)>=30 and v.prediction.nunique()>1 and v[label].nunique()>1 else np.nan
        rows.append(dict(trade_date=d,ic=ic,rows=len(g),valid=int(ok.sum())))
    out=pd.DataFrame(rows);out.to_csv(B/f'{label}_daily_ic.csv',index=False);a=out.ic.dropna()
    return dict(rank_ic_mean=float(a.mean()),rank_ic_sd=float(a.std(ddof=1)),rank_ic_ir=float(a.mean()/a.std(ddof=1)),
        valid_ic_days=len(a),label_coverage=float(out.valid.sum()/out.rows.sum()),predicted_rows=len(f))


def main():
    cfg=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text())
    a=json.loads((B/'accounts_acceptance.json').read_text());require(a['status']=='PASS' and a['checked']==2,'Incomplete test accounts')
    freeze_plan(B/'analysis_plan.json',dict(source_sha256=sha256(__file__),protocol_sha256=sha256(ROOT/'config/final_evaluation_v88.yaml'),
        accounts_sha256=sha256(B/'accounts_acceptance.json'),economic_acceptance=cfg['economic_acceptance'],primary='close5d',secondary='open5d',selection_enabled=False))
    payload=json.loads((B/'benchmark/official_H00300.json').read_text());bm=pd.DataFrame(payload['data'])
    require(bm.indexCode.eq('H00300').all() and bm.indexNameCnAll.str.contains('全收益').all(),'Wrong benchmark')
    bm['trade_date']=pd.to_datetime(bm.tradeDate,format='%Y%m%d');bm['close']=pd.to_numeric(bm.close)
    require(bm.trade_date.min()>=pd.Timestamp('2024-12-01') and bm.trade_date.max()<=pd.Timestamp('2026-11-25'),'Unbounded benchmark source')
    cal=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet');days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    benchmark=align_total_return(bm.set_index('trade_date').close,days,start='2025-01-01',end_exclusive='2026-11-26')
    require(len(benchmark)==459,'Incomplete benchmark interval');benchmark.to_parquet(B/'benchmark/csi300_total_return.parquet',index=False)
    bm.loc[~bm.trade_date.isin(days)].to_parquet(B/'benchmark/official_nontrading_rows.parquet',index=False)
    save(B/'benchmark/acceptance.json',dict(status='PASS',source_sha256=sha256(B/'benchmark/official_H00300.json'),
        output_sha256=sha256(B/'benchmark/csi300_total_return.parquet'),rows=459,levels_aligned_before_returns=True,
        used_for_features_or_selection=False,request=json.loads((B/'benchmark/request.json').read_text())))
    keys=pd.read_parquet(B/'inputs/keys.parquet');labels=pd.read_parquet(B/'labels.parquet');rows=[];annual=[];curves=[];uncertainty=[]
    rng=np.random.default_rng(88);block=20;draws=2000;n=len(benchmark)
    ix=np.empty((draws,n),int)
    for i in range(draws):ix[i]=((rng.integers(0,n,int(np.ceil(n/block)))[:,None]+np.arange(block))%n).ravel()[:n]
    for label in ['close5d','open5d']:
        item=next(r for r in a['rows'] if r['label']==label);folder=B/'physical/accounts'/item['id']
        require(sha256(folder/'receipt.json')==item['receipt_sha256'],'Audited account changed')
        f=pd.read_parquet(folder/'nav.parquet');require(pd.DatetimeIndex(f.trade_date).as_unit('ns').equals(pd.DatetimeIndex(benchmark.trade_date).as_unit('ns')),'Return calendars differ')
        market=benchmark.total_return.to_numpy();ret=f['return'].to_numpy();reg=hac_regression(ret,market,20)
        stat=metrics(f.nav,f.trade_date);diag=model_diagnostics(label,keys,labels)
        rows.append(dict(label=label,role='primary' if label=='close5d' else 'secondary',**stat,**diag,
            alpha_annual=reg['alpha_annual_arithmetic'],alpha_hac_t=reg['alpha_t_hac'],market_beta=reg['beta'][0],
            mean_gross=float(f.gross_exposure.iloc[20:].mean()),mean_cash=float((f.cash/f.nav).iloc[20:].mean()),
            annual_turnover=float(f.turnover.mean()*252),fees=float(f.fees.sum()),slippage=float(f.slippage.sum()),
            total_return=float(f.nav.iloc[-1]/1e8-1)))
        for year,g in f.groupby(pd.to_datetime(f.trade_date).dt.year):
            first=int(g.index.min());opening=1e8 if first==0 else f.nav.iloc[first-1]
            annual.append(dict(label=label,year=int(year),end=str(g.trade_date.iloc[-1]),total_return=float(g.nav.iloc[-1]/opening-1),
                maximum_drawdown=metrics(g.nav,g.trade_date,initial=opening)['max_drawdown']))
        boot=ret[ix];m=boot.mean(1);sd=boot.std(1,ddof=1);sharpes=np.divide(m,sd,out=np.zeros_like(m),where=sd>0)*np.sqrt(252)
        market_boot=market[ix];z=boot-m[:,None];mz=market_boot-market_boot.mean(1)[:,None]
        beta=np.sum(z*mz,axis=1)/np.sum(mz*mz,axis=1);alphas=252*(m-beta*market_boot.mean(1))
        uncertainty.append(dict(label=label,net_sharpe_low=float(np.quantile(sharpes,.025)),net_sharpe_high=float(np.quantile(sharpes,.975)),
            alpha_annual_low=float(np.quantile(alphas,.025)),alpha_annual_high=float(np.quantile(alphas,.975)),
            block_sessions=20,draws=2000,seed=88,interpretation='Descriptive circular-block interval; does not correct legacy selection or prove independent alpha.'))
        for r in f.itertuples():curves.append(dict(trade_date=r.trade_date,label=label,nav=r.nav/1e8,cash=r.cash/r.nav))
    out=pd.DataFrame(rows);out.to_csv(B/'metrics.csv',index=False);pd.DataFrame(annual).to_csv(B/'annual_results.csv',index=False)
    pd.DataFrame(curves).to_parquet(B/'comparison_curves.parquet',index=False);pd.DataFrame(uncertainty).to_csv(B/'uncertainty.csv',index=False)
    bmnav=1e8*np.cumprod(1+benchmark.total_return.to_numpy());bs=metrics(bmnav,benchmark.trade_date)
    save(B/'benchmark_metrics.json',dict(**bs,total_return=float(bmnav[-1]/1e8-1),costs_included=False,tradable_portfolio=False))
    p=out.loc[out.label.eq('close5d')].iloc[0];g=cfg['economic_acceptance']
    checks=dict(accounting_passed=True,net_sharpe=p.sharpe>=g['net_sharpe_min'],positive_cagr=p.cagr>0,
        drawdown=p.max_drawdown<=g['max_drawdown_max'],positive_market_adjusted_alpha=p.alpha_annual>0,
        invested=p.mean_gross>=g['mean_gross_min'])
    save(B/'decision.json',dict(economic_gate_passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
        primary_label='close5d',secondary_label='open5d',secondary_used_for_selection=False,strategy_changed_after_test=False,
        final_status='ECONOMIC_RESEARCH_CRITERIA_MET' if all(checks.values()) else 'ECONOMIC_RESEARCH_CRITERIA_NOT_MET',
        pristine_independent_validation=False,production_approved=False,model_selection_enabled=False,
        project_can_be_presented_as_completed_research=True,protocol_sha256=sha256(ROOT/'config/final_evaluation_v88.yaml')))
    save(B/'analysis_acceptance.json',dict(status='PASS',accounts=2,source_sha256=sha256(__file__),holdout_accessed=True,
        economic_gate_passed=bool(all(checks.values())),no_outcome_driven_strategy_changes=True))
    print('Locked primary acceptance',checks,flush=True)


if __name__=='__main__':main()
