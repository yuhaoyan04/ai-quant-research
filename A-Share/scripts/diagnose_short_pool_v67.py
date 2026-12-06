"""Retrospective ranking diagnostics in the actual, lagged-loan candidate pool."""
from pathlib import Path
from datetime import date
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
from quant_research.ingest import ROOT
from quant_research.intraday_backtest import child_size
from quant_research.listing_status import read_listing_notices,restrictions_at
from quant_research.research_review import digest,freeze_plan
from fit_rich_factor_study import write_json
from build_entitlement_registry_v56 import load_registry

P=ROOT/'data/processed/a_share_posthoc_attribution_v67'
F=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    source=Path(json.loads((F/'active_snapshot.json').read_text())['path'])
    freeze_plan(P/'score_plan.json',dict(source_sha256=digest(__file__),bins=10,post_hoc=True,
        no_fitting_or_replays=True,prior_loan_fraction=.05,liquid_pool=1000,minimum_prior_adv=5e7,
        label_timeline='signal t; entry t+1; exit t+6; raw gross proxy labels, not executable net returns',
        holdings_rank='Actual EOD positions measured against latest prior-session signal; not the original order-intent rank',
        parent_snapshot_sha256=digest(source/'snapshot.json')))
    keys=pd.read_parquet(F/'final_evaluation/inputs/keys.parquet');keys.trade_date=pd.to_datetime(keys.trade_date).dt.date
    market=pd.read_parquet(F/'final_evaluation/market.parquet',columns=['trade_date','security_id','instrument_id','clock','adv','decision_quote','prefix_zero','is_st'])
    market.trade_date=pd.to_datetime(market.trade_date).dt.date
    markets={(clock,d):g.set_index('security_id') for (clock,d),g in market.groupby(['clock','trade_date'])}
    sessions=sorted(market.trade_date.unique());nxt=dict(zip(sessions[:-1],sessions[1:]))
    lending=pd.read_parquet(F/'borrow_market/stock_days.parquet',columns=['trade_date','instrument_id','borrow_shares'])
    lending.trade_date=pd.to_datetime(lending.trade_date).dt.date
    loans={d:dict(zip(g.instrument_id,g.borrow_shares)) for d,g in lending.groupby('trade_date')}
    loan_days=sorted(loans);prior=dict(zip(loan_days[1:],loan_days[:-1]))
    bonus={}
    for e in load_registry(source/'inputs/distributions_working.parquet'):
        if e.stock_per_share:bonus[e.ex_date,e.security_id]=bonus.get((e.ex_date,e.security_id),0)+e.stock_per_share
    notices=read_listing_notices(F/'sources/notices/listing_notices.csv',sessions[-1])
    daily=[];bins=[];hold=[]
    for label in ['close5d','open5d']:
        clock='close' if label=='close5d' else 'open'
        pred=np.load(F/f'final_evaluation/predictions/{label}__forest_rank.npy',mmap_mode='r')
        positions={direction:{d:g for d,g in pd.read_parquet(source/f'accounts/{direction}_{label}/positions.parquet').groupby('trade_date')}
                   for direction in ['long','long_short']}
        for signal,g in keys.groupby('trade_date',sort=True):
            execution=nxt.get(signal)
            if execution is None:continue
            ids=g.security_id.to_numpy();ix=g.index.to_numpy();scores=pred[ix];y=g[label].to_numpy(float)
            a=markets[clock,execution].reindex(ids);adv=a.adv.to_numpy(float);quote=a.decision_quote.to_numpy(float)
            blocked=restrictions_at(notices,execution).no_buy
            eligible=~np.isin(ids,list(blocked))&a.is_st.eq(0).to_numpy()&np.isfinite(quote)&(quote>0)&~a.prefix_zero.fillna(False).to_numpy(bool)
            liquid=sorted(np.flatnonzero(eligible&np.isfinite(adv)&(adv>=5e7)),key=lambda i:(-adv[i],ids[i]))[:1000]
            m=loans[prior[execution]];code=a.instrument_id.fillna('').to_numpy()
            approved=[]
            from decimal import Decimal,ROUND_FLOOR
            for i in liquid:
                scale=1+bonus.get((execution,ids[i]),0)
                cap=int((Decimal(int(m.get(code[i],0)))*Decimal('.05')*Decimal(str(scale))).to_integral_value(rounding=ROUND_FLOOR))
                if child_size(code[i],'buy',cap,0,parent=True)>0:approved.append(i)
            allrank=(rankdata(scores,method='average')-1)/max(1,len(scores)-1)
            loanrank=np.full(len(scores),np.nan)
            if approved:loanrank[approved]=(rankdata(scores[approved],method='average')-1)/max(1,len(approved)-1)
            for pool,indices in [('all_signal',np.arange(len(g))),('loan_candidate',np.asarray(approved,int))]:
                good=indices[np.isfinite(y[indices])]
                if len(good)<20:continue
                s=scores[good];ret=y[good];r=(rankdata(s)-1)/max(1,len(s)-1)
                decile=np.minimum(9,np.floor(r*10).astype(int))
                daily.append(dict(label=label,signal_date=signal,pool=pool,rows=len(good),rank_ic=float(spearmanr(s,ret).statistic),
                    mean_5d=float(ret.mean()),bottom_5d=float(ret[decile==0].mean()),top_5d=float(ret[decile==9].mean())))
                for dec in range(10):
                    if (decile==dec).any():bins.append(dict(label=label,signal_date=signal,pool=pool,decile=dec+1,mean_5d=float(ret[decile==dec].mean()),rows=int((decile==dec).sum())))
            lookup=pd.DataFrame(dict(security_id=ids,all_rank=allrank,loan_rank=loanrank)).set_index('security_id')
            for direction in ['long','long_short']:
                p=positions[direction].get(execution)
                if p is None:continue
                for side,chosen in [('long',p.value.gt(0)),('short',p.value.lt(0))]:
                    z=p.loc[chosen].set_index('security_id').join(lookup)
                    if z.empty:continue
                    value=z.value.abs();valid=z.all_rank.notna();loan=z.loan_rank.notna()
                    hold.append(dict(label=label,signal_date=signal,execution_date=execution,direction=direction,side=side,
                        all_rank=float(np.average(z.loc[valid,'all_rank'],weights=value[valid])) if valid.any() else np.nan,
                        loan_rank=float(np.average(z.loc[loan,'loan_rank'],weights=value[loan])) if loan.any() else np.nan,
                        rank_coverage=float(value[valid].sum()/value.sum()),loan_rank_coverage=float(value[loan].sum()/value.sum())))
    pd.DataFrame(daily).to_csv(P/'score_pool_daily.csv',index=False);pd.DataFrame(bins).to_csv(P/'score_bins_daily.csv',index=False)
    pd.DataFrame(hold).to_csv(P/'holdings_latest_rank.csv',index=False)
    pd.DataFrame(daily).groupby(['label','pool']).agg(rank_ic=('rank_ic','mean'),rows=('rows','mean'),mean_5d=('mean_5d','mean'),bottom_5d=('bottom_5d','mean'),top_5d=('top_5d','mean')).to_csv(P/'score_pool_summary.csv')
    pd.DataFrame(bins).groupby(['label','pool','decile']).mean(numeric_only=True).to_csv(P/'score_bins_summary.csv')
    write_json(P/'score_acceptance.json',dict(source_sha256=digest(__file__),no_strategy_change=True,no_replays=True,
        files={n:digest(P/n) for n in ['score_pool_daily.csv','score_bins_daily.csv','holdings_latest_rank.csv','score_pool_summary.csv','score_bins_summary.csv']}))
    print(pd.read_csv(P/'score_pool_summary.csv').to_string(index=False),flush=True)


if __name__=='__main__':main()
