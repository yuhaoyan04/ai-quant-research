"""Freeze historical EXCHANGE balances; do not relabel them broker inventory."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan

P=ROOT/'data/processed/a_share_final_holdout_v66/borrow_market'


def main():
    manifest=json.loads((P/'manifest.json').read_text());rows=manifest['results']
    assert len(rows)==manifest['planned']==920 and manifest['holdout_accessed']
    assert all(r['status']=='saved' for r in rows)
    assert len({(r['market'],r['day']) for r in rows})==920
    def read(r):
        folder=P/r['market'];raw=folder/(r['day']+'.response');parquet=folder/(r['day']+'.parquet')
        assert digest(raw)==r['raw_sha256'] and digest(parquet)==r['table_sha256']
        f=pd.read_parquet(parquet)
        assert len(f)==r['rows'] and pd.to_datetime(f.trade_date).eq(pd.Timestamp(r['day'])).all()
        assert np.isfinite(f[['borrow_shares','sold_shares','financing_value']]).all().all()
        assert f.borrow_shares.ge(0).all() and not f.instrument_id.duplicated().any()
        return f
    with ThreadPoolExecutor(max_workers=12) as pool:frames=list(pool.map(read,rows))
    f=pd.concat(frames,ignore_index=True);f.trade_date=pd.to_datetime(f.trade_date)
    assert f.trade_date.min()==pd.Timestamp('2024-12-31') and f.trade_date.max()==pd.Timestamp('2026-11-25')
    assert not f.duplicated(['trade_date','instrument_id']).any()
    for market in ('sse','szse'):
        hashes=[r['raw_sha256'] for r in rows if r['market']==market]
        assert len(set(hashes))==460,'An endpoint may have ignored its historical date'
    daily=[]
    for year in range(2024,2027):
        d=pd.read_parquet(ROOT/f'data/processed/a_share_final_holdout_v66/daily/year={year}/data.parquet',
            columns=['trade_date','instrument_id','close','observed_trade'])
        daily.append(d.loc[d.observed_trade,['trade_date','instrument_id','close']])
    d=pd.concat(daily,ignore_index=True);d.trade_date=pd.to_datetime(d.trade_date)
    assert not d.duplicated(['trade_date','instrument_id']).any()
    aligned=f.merge(d,on=['trade_date','instrument_id'],how='left',validate='one_to_one')
    checked=aligned.loc[aligned.borrow_shares.gt(0)&aligned.borrow_value.gt(0)&aligned.close.gt(0)].copy()
    checked['implied_price']=checked.borrow_value/checked.borrow_shares
    checked['price_error']=checked.implied_price-checked.close
    checked['price_ratio']=checked.implied_price/checked.close
    dimensional=checked.loc[~checked.price_ratio.between(.1,10)].copy()
    dimensional.to_csv(P/'quantity_dimension_conflicts.csv',index=False)
    if len(dimensional):raise ValueError('Material borrow quantity/value unit conflicts need primary source review')
    residual=checked.loc[checked.price_error.abs().gt(.015)].copy()
    residual.to_csv(P/'reported_value_price_residuals.csv',index=False)
    f['quantity_available']=True
    f.sort_values(['trade_date','instrument_id']).to_parquet(P/'stock_days.parquet',index=False)
    files={str((P/'manifest.json').relative_to(ROOT)):digest(P/'manifest.json'),
        str((P/'stock_days.parquet').relative_to(ROOT)):digest(P/'stock_days.parquet'),
        'scripts/collect_borrow_market_v66.py':digest(ROOT/'scripts/collect_borrow_market_v66.py'),
        'scripts/audit_borrow_market_v66.py':digest(__file__)}
    for r in rows:
        for suffix,key in (('.response','raw_sha256'),('.parquet','table_sha256')):
            files[str((P/r['market']/(r['day']+suffix)).relative_to(ROOT))]=r[key]
    freeze_plan(P/'release.json',dict(status='HISTORICAL_EXCHANGE_BALANCES_QTY_CHECKED_NOT_BROKER_LOCATES',
        stock_days=len(f),exchange_days=920,sessions=460,positive_quantity_rows=int(f.borrow_shares.gt(0).sum()),
        raw_price_comparisons=len(checked),price_errors_within_1_5_cents=int(checked.price_error.abs().le(.015).sum()),
        residual_value_price_rows=len(residual),reported_value_missing_rows=int(f.borrow_value.isna().sum()),
        missing_reported_value_is_not_zero_borrow=True,quantity_units='actual shares',
        historical_broker_rates_observed=False,historical_broker_inventory_observed=False,
        intended_use='Prior-session market borrowing existence/cap sensitivity; no claim of available new broker inventory',
        holdout_accessed=True,files=files))
    print('Historical exchange-balance release',len(f),'stock-days;',len(checked),'unit comparisons;',len(residual),'small-source price residuals',flush=True)


if __name__=='__main__':main()
