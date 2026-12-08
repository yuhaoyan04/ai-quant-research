"""Join actual fills to frozen raw-price windows and known stock restrictions."""
import json
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from audit_remaining_v77 import B,P,save


def main():
    require(not (B/'delivery_release.json').exists(),'Fill source audit sealed')
    cols=['security_id','trade_date','open','pre_close','is_st','first_trade_date','shares','amount','low','high','trades_valid']
    market=pd.read_parquet(ROOT/'data/processed/a_share_audited_research_v60/market.parquet',columns=cols);market.trade_date=pd.to_datetime(market.trade_date);market.first_trade_date=pd.to_datetime(market.first_trade_date)
    require(market.trade_date.max()<pd.Timestamp('2025-01-01'),'Reserved data forbidden')
    opened=pd.read_parquet(P/'open_windows/windows.parquet',columns=['security_id','trade_date','shares','low','high','trades_valid']);opened.trade_date=pd.to_datetime(opened.trade_date)
    opened=opened.merge(market[['security_id','trade_date','open','pre_close','is_st','first_trade_date']],on=['security_id','trade_date'],validate='one_to_one')
    notice=pd.read_csv(ROOT/'data/a_share_full/delisting_notices_research_v2/listing_notices.csv');pub=pd.to_datetime(notice.published_on).groupby(notice.security_id).min()
    sources={'close5d':market.set_index(['security_id','trade_date']),'open5d':opened.set_index(['security_id','trade_date'])};checked=buys=0;maxbase=0.
    for name in json.loads((B/'detail_plan.json').read_text())['accounts']:
        r=json.loads((ROOT/name).read_text());label=r['spec']['label'];f=pd.read_parquet((ROOT/name).parent/'fills.parquet');f.trade_date=pd.to_datetime(f.trade_date)
        index=pd.MultiIndex.from_frame(f[['security_id','trade_date']]);z=sources[label].reindex(index).reset_index()
        require(z.open.notna().all() and z.shares.gt(0).all() and z.trades_valid.eq(True).all(),'Fill without actual window trading')
        expected=z.open.to_numpy() if label=='open5d' else (z.amount/z.shares).to_numpy();err=float(np.max(abs(expected-f.base_price.to_numpy()),initial=0));require(err<1e-8,'Wrong raw official-open/tail-VWAP base');maxbase=max(maxbase,err)
        require(np.array_equal(z.shares.to_numpy(),f.window_volume.to_numpy()),'Wrong execution window quantity')
        new=f.kind.isin(['long_buy','short_open']).to_numpy();age=(z.trade_date-z.first_trade_date).dt.days.to_numpy()
        require((z.is_st.to_numpy()[new]==0).all() and (age[new]>=30).all(),'ST/new IPO entered new holding')
        published=z.security_id.map(pub);require((published.isna()|(published>=z.trade_date))[new].all(),'Announced delisting new entry')
        code=f.instrument_id.astype(str);rate=np.where(code.str.startswith(('sh.688','sh.689')), .2,np.where(code.str.startswith(('sz.300','sz.301'))&(f.trade_date>=pd.Timestamp('2020-08-24')),.2,np.where(z.is_st.to_numpy()==1,.05,.1)))
        posted=np.floor(z.pre_close.to_numpy()*100+.5+1e-8)/100;lo=np.maximum(.01,np.minimum(np.floor(posted*(1-rate)*100+.5+1e-8)/100,posted-.01));hi=np.maximum(np.floor(posted*(1+rate)*100+.5+1e-8)/100,posted+.01)
        require((f.fill_price.to_numpy()>=lo-1e-9).all() and (f.fill_price.to_numpy()<=hi+1e-9).all(),'Fill beyond statutory price band')
        isbuy=f.side.eq('buy').to_numpy()
        if label=='open5d':blocked=np.where(isbuy,z.open.to_numpy()>=hi,z.open.to_numpy()<=lo)
        else:blocked=np.where(isbuy,z.low.to_numpy()>=hi,z.high.to_numpy()<=lo)
        require(not blocked.any(),'Fill through a locked limit')
        checked+=len(f);buys+=int(new.sum())
    save(B/'fill_source_acceptance.json',dict(status='PASS',fills=checked,new_entries=buys,max_base_error=maxbase,raw_price_base_checked=True,volume_units_checked=True,st_ipo_delisting_checked=True,price_limits_checked=True,
        auction_capacity_is_proxy=True,order_queue_observed=False,source_sha256=sha256(__file__)))
    print('Raw window, trading status and price-band audit PASS',checked,flush=True)


if __name__=='__main__':main()
