"""Prepare only pre-2025 OOF calibration and causal return matrix; no new fits."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import sha256,require
from quant_research.research_review import freeze_plan
from quant_research.strategy_iteration_v83 import symmetric
from quant_research.close1d_baselines import daily_slices
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_development_v89';P=ROOT/'data/processed/a_share_research_v81'
F=ROOT/'data/processed/a_share_research_v82';S=ROOT/'data/processed/a_share_final_evaluation_v88'
QUALITY=['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']
RISK=['volatility_60d','downside_volatility_60d','market_residual_vol_60d']


def design(model,rank,names):
    col=lambda n:rank[:,names.index(n)]
    return np.column_stack([symmetric(np.asarray(model,float)),np.mean([col(n) for n in QUALITY],axis=0),
        np.mean([col(n) for n in RISK],axis=0),col('market_beta_60d')]).astype(float)


def main():
    B.mkdir(parents=True,exist_ok=True)
    require(sha256(S/'delivery_release.json')=='66b3b0f0823062250bc7dcc03c667dd15d306a2d4982b2733d7470c576156e39','Frozen result changed')
    inputs=[P/'inputs/keys.parquet',F/'inputs/rank.npy',F/'inputs/manifest.json',S/'history.parquet',
        ROOT/'data/processed/a_share_research_v84/eligible.npy',ROOT/'data/a_share_full/benchmark_indices.parquet']
    for label in ['close5d','open5d']:
        inputs.append(P/f'inputs/{label}.npy')
        for year in range(2020,2025):
            d=F/f'fits/{label}__{year}__full__catboost__rank__median__tree'
            inputs.extend([d/'receipt.json',d/'prediction.npy'])
    freeze_plan(B/'preparation_plan.json',dict(inputs={str(p.relative_to(ROOT)):sha256(p) for p in inputs},
        source_sha256=sha256(__file__),protocol_sha256=sha256(ROOT/'config/development_v89.yaml'),post2025_calibration=False))
    keys=pd.read_parquet(P/'inputs/keys.parquet');dates=keys.trade_date.to_numpy('datetime64[ns]');known=keys.known5.to_numpy('datetime64[ns]')
    rank=np.load(F/'inputs/rank.npy',mmap_mode='r');names=json.loads((F/'inputs/manifest.json').read_text())['factor_columns']
    eligible=np.load(ROOT/'data/processed/a_share_research_v84/eligible.npy',mmap_mode='r')
    calibration={};records=[]
    for label in ['close5d','open5d']:
        y=np.load(P/f'inputs/{label}.npy',mmap_mode='r')[:,1];daily=[]
        for year in range(2020,2025):
            d=F/f'fits/{label}__{year}__full__catboost__rank__median__tree';receipt=json.loads((d/'receipt.json').read_text())
            require(pd.Timestamp(receipt['last_known'])<pd.Timestamp(f'{year}-01-01'),'OOF label leakage')
            pred=np.load(d/'prediction.npy',mmap_mode='r');first=receipt['first']
            for sl in daily_slices(dates):
                day=pd.Timestamp(dates[sl.start])
                if day.year!=year:continue
                require(first<=sl.start<sl.stop<=receipt['last'],'Forecast extent differs')
                x=design(pred[sl.start-first:sl.stop-first],rank[sl],names)
                daily.append((day,sl,x))
        for cutoff in range(2021,2026):
            cutoffdate=np.datetime64(f'{cutoff}-01-01');xx=np.zeros((5,5));xy=np.zeros(5);count=0;days=0;last_known=None
            for day,sl,x in daily:
                if day>=pd.Timestamp(cutoffdate):continue
                ok=eligible[sl]&np.isfinite(y[sl])&(known[sl]<cutoffdate)
                if not ok.any():continue
                a=np.column_stack([np.ones(ok.sum()),x[ok]]);z=y[sl][ok]
                xx+=a.T@a/len(a);xy+=a.T@z/len(a);count+=len(a);days+=1
                k=known[sl][ok].max();last_known=k if last_known is None else max(last_known,k)
            require(days>0 and last_known<cutoffdate,'Calibration maturity failed')
            xx/=days;xy/=days
            penalty=np.diag([0,.01,.01,.01,.01]);coef=np.linalg.solve(xx+penalty,xy)
            model_indices=[0,1];theta=np.zeros(5);theta[model_indices]=np.linalg.solve((xx+penalty)[np.ix_(model_indices,model_indices)],xy[model_indices])
            calibration[f'{label}__{cutoff}']=dict(blend=coef.tolist(),model=theta.tolist(),days=days,rows=count,last_known=str(last_known),
                cutoff_exclusive=str(cutoffdate),features=['intercept','model_rank','quality','risk','beta'],out_of_fold=True)
            records.append(dict(label=label,cutoff=cutoff,days=days,rows=count,**{n:float(v) for n,v in zip(['intercept','model','quality','risk','beta'],coef)}))
        del daily
    save(B/'calibration.json',calibration);pd.DataFrame(records).to_csv(B/'calibration.csv',index=False)
    print('OOF calibrators complete',flush=True)
    h=pd.read_parquet(S/'history.parquet',columns=['trade_date','security_id','qfq_return_1d','qfq_status','observed_trade'])
    h['trade_date']=pd.to_datetime(h.trade_date);h.loc[~h.qfq_status.eq('linked')|~h.observed_trade,'qfq_return_1d']=np.nan
    calendar=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet');cal=pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.astype(str).eq('1'),'cal_date']))
    cal=cal[(cal>=h.trade_date.min())&(cal<=h.trade_date.max())]
    returns=h.pivot(index='trade_date',columns='security_id',values='qfq_return_1d').reindex(cal).astype('float32')
    np.save(B/'returns.npy',returns.to_numpy());save(B/'return_index.json',dict(dates=[str(d.date()) for d in returns.index],ids=list(returns.columns)))
    bm=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',filters=[('instrument_id','=','sh.000300')]);bm['trade_date']=pd.to_datetime(bm.trade_date)
    mr=(bm.set_index('trade_date').close/bm.set_index('trade_date').pre_close-1).reindex(cal)
    np.save(B/'market_returns.npy',mr.to_numpy(float))
    save(B/'preparation_acceptance.json',dict(status='PASS',calibrators=len(calibration),return_shape=returns.shape,
        source_sha256=sha256(__file__),files={p.name:sha256(p) for p in [B/'returns.npy',B/'market_returns.npy',B/'return_index.json',B/'calibration.json',B/'calibration.csv']}))
    print('Prepared causal risk matrix',returns.shape,flush=True)


if __name__=='__main__':main()
