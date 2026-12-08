"""Bind unresolved historical actions to their last real quote, without returns."""
import argparse
import json
from pathlib import Path
import pandas as pd
from collect_full_history_evidence import write
from index_build.sources import digest


def run(candidate,remaining,output):
    if output.exists():raise ValueError('Use a fresh pre-2025 action inventory')
    gaps=pd.read_csv(remaining/'remaining_unproved_connections.csv',float_precision='round_trip')
    if gaps.empty or gaps.trade_date.ge('2025-01-01').any() or gaps.duplicated(['security_id','trade_date']).any():raise ValueError('Unexpected historical gap cohort')
    proof=json.loads((remaining/'summary.json').read_text())
    history=candidate/'history.parquet';history_sha=digest(history)
    if history_sha!=proof['candidate_history_sha256']:raise ValueError('Canonical proof belongs to another history')
    h=pd.read_parquet(history,columns=['security_id','instrument_id','trade_date','close','observed_trade'],
        filters=[('security_id','in',gaps.security_id.unique().tolist())])
    if h.trade_date.ge(pd.Timestamp('2025-01-01')).any():raise ValueError('Reserved market rows in historical candidate')
    h=h.loc[h.observed_trade].sort_values(['security_id','trade_date'])
    h['previous_actual_date']=h.groupby('security_id').trade_date.shift().dt.strftime('%Y-%m-%d')
    h['previous_actual_close']=h.groupby('security_id').close.shift()
    h.trade_date=h.trade_date.dt.strftime('%Y-%m-%d')
    bound=gaps[['security_id','instrument_id','trade_date','pre_close']].merge(
        h[['security_id','instrument_id','trade_date','previous_actual_date','previous_actual_close']],
        on=['security_id','instrument_id','trade_date'],validate='one_to_one',how='left')
    if bound[['previous_actual_date','previous_actual_close']].isna().any().any() or not bound.previous_actual_date.lt(bound.trade_date).all():raise ValueError('Missing real predecessor; do not substitute a calendar halt quote')
    bound=bound.rename(columns={'pre_close':'quoted_pre_close'})
    output.mkdir(parents=True);bound.to_csv(output/'unverified_action_connections.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_unresolved_actual_action_source_inventory_only',connections=len(bound),
        first=bound.trade_date.min(),last=bound.trade_date.max(),candidate_history_sha256=history_sha,
        candidate_manifest_sha256=digest(candidate/'manifest.json'),remaining_manifest_sha256=digest(remaining/'manifest.json'),
        stock_or_portfolio_returns_computed=0,new_fits=0,new_backtests=0,strategy_test_state='SEALED',
        source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Historical actual-action inventory',len(bound),'connections',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['candidate','remaining','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.remaining,a.output)
