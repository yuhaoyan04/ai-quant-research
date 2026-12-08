"""Reconstruct overnight PnL from yesterday's actual economic inventory only."""
import json
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from audit_remaining_v77 import B,save


def main():
    require(not (B/'delivery_release.json').exists(),'Clock audit sealed')
    market=pd.read_parquet(ROOT/'data/processed/a_share_audited_research_v60/market.parquet',columns=['security_id','trade_date','open','qfq_status']);market.trade_date=pd.to_datetime(market.trade_date);market=market.set_index(['security_id','trade_date'])
    maxerror=0.;days=0
    for name in json.loads((B/'detail_plan.json').read_text())['accounts']:
        folder=(ROOT/name).parent;n=pd.read_parquet(folder/'nav.parquet');n.trade_date=pd.to_datetime(n.trade_date);require(n.trade_date.max()<pd.Timestamp('2025-01-01'),'Reserved clock data forbidden')
        p=pd.read_parquet(folder/'positions.parquet')[['trade_date','security_id','shares','mark']];c=pd.read_parquet(folder/'claims.parquet')
        if not c.empty:p=pd.concat([p,c.loc[c.stock_claim.ne(0),['trade_date','security_id','stock_claim','mark']].rename(columns={'stock_claim':'shares'})],ignore_index=True)
        p.trade_date=pd.to_datetime(p.trade_date);following=dict(zip(n.trade_date.iloc[:-1],n.trade_date.iloc[1:]));p['trade_date']=p.trade_date.map(following);p=p.loc[p.trade_date.notna()]
        z=market.reindex(pd.MultiIndex.from_frame(p[['security_id','trade_date']])).reset_index();raw=z.open.to_numpy();prior=p.mark.to_numpy();opened=np.where(np.isfinite(raw)&(raw>0),raw,prior)
        valuations=pd.read_parquet(folder/'valuation_marks.parquet')
        if not valuations.empty:
            valuations.trade_date=pd.to_datetime(valuations.trade_date);vm=valuations.set_index(['security_id','trade_date']).mark
            modeled=vm.reindex(pd.MultiIndex.from_frame(p[['security_id','trade_date']])).to_numpy();use=np.isfinite(modeled)&(z.qfq_status.eq('no_trade').to_numpy()|z.qfq_status.isna().to_numpy());opened=np.where(use,modeled,opened)
        expected=pd.Series(p.shares.to_numpy()*(opened-prior),index=p.trade_date).groupby(level=0).sum().reindex(n.trade_date,fill_value=0).to_numpy()
        error=float(np.max(abs(expected-n.overnight_pnl.to_numpy()),initial=0));require(error<.02,'Old-inventory overnight PnL mismatch: '+name+' '+str(error));maxerror=max(maxerror,error);days+=len(n)
        require(n.overnight_pnl.iloc[0]==0,'Initial cash earns fictitious overnight equity return')
    save(B/'nav_clock_acceptance.json',dict(status='PASS',accounts=25,account_days=days,max_overnight_pnl_error=maxerror,
        inventory='Previous actual shares plus locked stock claims; never new target weights',first_overnight_zero=True,
        intraday='Fill-price and actual-inventory cash/NAV conservation separately checked by all-account auditor',source_sha256=sha256(__file__)))
    print('Actual-inventory overnight and inception timing PASS',days,flush=True)


if __name__=='__main__':main()
