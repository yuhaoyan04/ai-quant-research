"""Prefetch a conservative candidate union using scores/liquidity, never Y or NAV."""
from datetime import date
import json
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.listing_status import read_listing_notices,restrictions_at
from quant_research.intraday_backtest import child_size
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    keys=pd.read_parquet(P/'final_evaluation/inputs/keys.parquet',columns=['security_id','instrument_id','trade_date'])
    manifest=json.loads((P/'final_evaluation/inputs/manifest.json').read_text());names=manifest['factor_columns']
    rank=np.load(P/'final_evaluation/inputs/rank.npy',mmap_mode='r')
    market=pd.read_parquet(P/'final_evaluation/market.parquet',filters=[('clock','=','close')],
        columns=['security_id','instrument_id','trade_date','decision_quote','prefix_zero','is_st','adv'])
    market.trade_date=pd.to_datetime(market.trade_date).dt.date
    markets={d:g.set_index('security_id') for d,g in market.groupby('trade_date')};days=sorted(markets)
    notices=read_listing_notices(P/'sources/notices/listing_notices.csv',days[-1])
    borrow=pd.read_parquet(P/'borrow_market/stock_days.parquet',columns=['trade_date','instrument_id','borrow_shares'])
    loans={pd.Timestamp(d).date():dict(zip(g.instrument_id,g.borrow_shares)) for d,g in borrow.groupby('trade_date')}
    all_days=sorted(loans);prior={d:all_days[i-1] for i,d in enumerate(all_days) if i}
    predictions={label:np.load(P/f'final_evaluation/predictions/{label}__forest_rank.npy',mmap_mode='r') for label in ['close5d','open5d']}
    quality=[names.index(n) for n in ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']]
    risk=[names.index(n) for n in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']]
    codes=set();daily=[]
    for signal,g in keys.groupby('trade_date',sort=True):
        signal=pd.Timestamp(signal).date()
        if signal==days[-1]:continue
        execution=days[days.index(signal)+1];m=markets[execution];blocked=restrictions_at(notices,execution).no_buy
        ix=g.index.to_numpy();f=np.asarray(rank[ix],float);sids=g.security_id.to_numpy()
        v=.25*f[:,quality].mean(axis=1)-.25*f[:,risk].mean(axis=1)-.30*f[:,names.index('market_beta_60d')]
        a=m.reindex(sids);adv=a.adv.to_numpy(float);quotes=a.decision_quote.to_numpy(float)
        code_array=a.instrument_id.fillna('').to_numpy();st=a.is_st.to_numpy();zero=a.prefix_zero.fillna(False).to_numpy(bool)
        good=np.flatnonzero(~np.isin(sids,list(blocked))&(st==0)&np.isfinite(quotes)&(quotes>0)&~zero).tolist()
        liquid=sorted([i for i in good if np.isfinite(adv[i]) and adv[i]>=5e7],key=lambda i:(-adv[i],sids[i]))[:1000]
        l=set(liquid);q=loans[prior[execution]]
        eligible={i for i in liquid if child_size(code_array[i],'buy',int(q.get(code_array[i],0)*.05),0,parent=True)>0}
        selected=set()
        for label,p in predictions.items():
            defensive=.2*p[ix]+v
            order=sorted(good,key=lambda i:(-defensive[i],sids[i]))
            selected.update(order[:150])
            selected.update([i for i in order if np.isfinite(adv[i]) and adv[i]>=5e7][:400])
            selected.update(sorted(eligible,key=lambda i:(p[ix[i]],sids[i]))[:200])
        today={str(g.instrument_id.iloc[i]) for i in selected};codes|=today
        daily.append(dict(signal_date=str(signal),execution_date=str(execution),candidate_issuers=len(today)))
    codes|={'sh.601211','sh.600150'}
    out=P/'sources/final_candidate_calendars';out.mkdir(exist_ok=True)
    missing=sorted(c for c in codes if c.startswith(('sh.','sz.')) and not (P/'sources/calendars/cninfo'/f'{c}.json').exists())
    (out/'cninfo_missing.txt').write_text('\n'.join(missing)+'\n')
    (out/'candidate_codes.txt').write_text('\n'.join(sorted(codes))+'\n')
    pd.DataFrame(daily).to_csv(out/'daily_union.csv',index=False)
    write_json(out/'plan.json',dict(issuers=len(codes),missing_cninfo=len(missing),labels_used=False,nav_computed=False,
        definition='Top400 liquid defensive long; top150 defensive LS long; bottom200 eligible liquid forest short, each label; buffers and expansion overapprox',
        source_sha256=digest(__file__),forecast_manifest_sha256=digest(P/'final_evaluation/predictions/manifest.json')))
    print('Conservative metadata candidates',len(codes),'CNINFO missing',len(missing),flush=True)


if __name__=='__main__':main()
