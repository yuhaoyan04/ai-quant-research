"""Inventory reserved-period corporate-action connections, without strategy returns.

A vendor's dated adjustment entry is metadata, not a certificate of shareholder
cash, shares or payment dates. All unverified connections remain explicit.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.sources import digest
from index_paths import WORKSPACE
from collect_full_history_evidence import write


def run(candidate,boundary,authorization,output):
    if output.exists():raise ValueError('Use a fresh isolated action inventory')
    permission=json.loads(authorization.read_text());manifest=json.loads((candidate/'manifest.json').read_text())
    cols=['security_id','instrument_id','trade_date','close','pre_close','observed_trade']
    # A stock can resume after more than one calendar year. Its last real quote
    # must come from the complete approved history, not just the preceding year.
    h=pd.read_parquet(boundary/'history.parquet',columns=cols)
    h=h.loc[h.observed_trade].sort_values('trade_date').groupby('security_id',sort=False).tail(1)
    parts=[]
    for year in manifest['years']:
        path=candidate/f'year={year["year"]}/data.parquet'
        if digest(path)!=year['candidate_sha256']:raise ValueError('Changed isolated candidate')
        f=pd.read_parquet(path,columns=cols);parts.append(f.loc[f.observed_trade])
    f=pd.concat([h,*parts],ignore_index=True).sort_values(['security_id','trade_date'])
    start=str(pd.concat(parts).trade_date.min().date());end=str(pd.concat(parts).trade_date.max().date())
    authorized_quality_historical_rows('{"rows":[]}',['rows'],start,end,permission)
    f['previous_actual_close']=f.groupby('security_id').close.shift();f['previous_actual_date']=f.groupby('security_id').trade_date.shift()
    selected=f.trade_date.ge(start);initial=selected&f.previous_actual_close.isna()
    breaks=f.loc[selected&f.previous_actual_close.notna()&f.pre_close.sub(f.previous_actual_close).abs().gt(1e-8)].copy()
    output.mkdir(parents=True);receipts=[];matches=[]
    for code,g in breaks.groupby('instrument_id'):
        exchange,symbol=code.split('.');name=('CN_SSE_' if exchange=='sh' else 'CN_SZSE_' if exchange=='sz' else 'CN_BSE_')+symbol+'.parquet'
        path=WORKSPACE/'A-Share/data/a_share_full/adj_factors'/name
        if path.is_file():
            # Decode dates only: forward-normalized adjustment levels are not used.
            events=pd.read_parquet(path,columns=['code','dividOperateDate'],filters=[('dividOperateDate','>=',start),('dividOperateDate','<=',end)])
            dates=set(pd.to_datetime(events.dividOperateDate).dt.strftime('%Y-%m-%d'));sha=digest(path)
        else:dates=set();sha=None
        receipts.append(dict(instrument_id=code,source_file=name,source_sha256=sha,dated_events=len(dates),source_exists=path.is_file()))
        for r in g.itertuples():matches.append(dict(security_id=r.security_id,instrument_id=code,trade_date=str(r.trade_date.date()),previous_actual_date=str(r.previous_actual_date.date()),previous_actual_close=r.previous_actual_close,quoted_pre_close=r.pre_close,
            vendor_adjustment_date_present=str(r.trade_date.date()) in dates,
            source_adjustment_dates_sha256=sha,actual_holder_entitlements_certified=False,reference_override_admitted=False))
    ledger=pd.DataFrame(matches);ledger.to_csv(output/'unverified_action_connections.csv',index=False)
    pd.DataFrame(receipts).to_csv(output/'vendor_date_receipts.csv',index=False)
    f.loc[initial,cols].to_csv(output/'initial_observations.csv',index=False)
    write(output/'summary.json',dict(scope='authorized_reserved_market_corporate_action_inventory_only',first=start,last=end,
        observed_security_days=int(selected.sum()),initial_observations=int(initial.sum()),nonidentity_reference_connections=len(ledger),
        resumed_connections_with_pre2024_last_quote=int((breaks.previous_actual_date<pd.Timestamp('2024-01-01')).sum()),
        dated_vendor_adjustment_matches=int(ledger.vendor_adjustment_date_present.sum()) if len(ledger) else 0,
        physical_entitlements_certified=False,market_action_chain_certified=False,price_connections_overridden=0,
        factor_or_label_columns_decoded=0,new_fits=0,new_backtests=0,strategy_outcomes_evaluated=0,strategy_test_state='SEALED',
        authorization_sha256=digest(authorization),candidate_manifest_sha256=digest(candidate/'manifest.json'),source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Isolated corporate-action connections inventoried',len(ledger),'no entitlement or strategy admission',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['candidate','boundary','authorization','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.boundary,a.authorization,a.output)
