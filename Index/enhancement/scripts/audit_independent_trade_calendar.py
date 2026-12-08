"""Compare independently dated traded bars with every native no-trade flag."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.history_market import quote_frame,unit_certificate,unscaled_trade_conflicts
from index_build.sources import digest
from collect_full_history_evidence import SOURCE,write
from audit_full_history import validate_files


def run(source,output,provisional,candidate=None):
    if output.exists():raise ValueError('Use a fresh trade-calendar audit directory')
    if not provisional:validate_files(source)
    output.mkdir(parents=True)
    columns=['security_id','instrument_id','trade_date','session_id','open','high','low','close','pre_close','pct_chg',
             'volume','amount','observed_trade','trade_status','is_st']
    if candidate:
        meta=json.loads((candidate/'manifest.json').read_text());plan=json.loads((source/'plan.json').read_text())
        if plan['scope']!='authorized_isolated_market_nontrade_crosscheck' or plan['source_release_sha256']!=digest(candidate/'manifest.json'):raise ValueError('Isolated QA source plan mismatch')
        f=pd.concat([pd.read_parquet(candidate/f'year={r["year"]}/data.parquet',columns=[n for n in columns if n!='session_id']) for r in meta['years']],ignore_index=True)
    else:
        f=pd.read_parquet(SOURCE/'history.parquet',columns=columns)
        if f.trade_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Reserved observations forbidden')
    f['year']=f.trade_date.dt.year;groups=f.groupby(['instrument_id','year'],sort=False).indices
    patches=[];coverage=[];conflicts=[];unscaled=[]
    receipts=sorted((source/'receipts').glob('*.json'))
    for i,path in enumerate(receipts):
        meta=json.loads(path.read_text());code=meta['instrument_id'];year=meta['year']
        raw=source/'responses'/f'{code}_{year}.bin';selected=source/'selected'/f'{code}_{year}.json'
        if digest(raw)!=meta['raw_sha256'] or digest(selected)!=meta['selected_sha256']:raise ValueError('Independent source cache changed')
        if (not candidate and meta['decoded_reserved_market_rows']!=0) or meta['unselected_metadata_decoded']:raise ValueError('Historical branch isolation changed')
        rows=json.loads(selected.read_text());native=f.iloc[groups[(code,year)]].copy();native.trade_date=native.trade_date.dt.strftime('%Y-%m-%d')
        if not rows:
            coverage.append(dict(instrument_id=code,year=year,status='NO_INDEPENDENT_BAR_IN_REQUESTED_YEAR',new_traded_rows=0));continue
        try:
            q=quote_frame(rows).sort_values('trade_date');q['previous_independent_close']=q.close.shift()
            certificate=unit_certificate(native,q)
            # OHLC and a positive trade do not depend on choosing shares versus
            # lots. Unit uncertainty must not hide a false halt or a bad close.
            diagnostic=native.merge(q,on='trade_date',suffixes=('_native',''),validate='one_to_one')
            active=diagnostic.loc[diagnostic.observed_trade]
            for name in ['open','high','low','close']:
                for row in active.loc[active[name].sub(active[name+'_native']).abs().gt(1e-8)].itertuples(index=False):
                    conflicts.append(dict(instrument_id=code,trade_date=row.trade_date,column=name,
                        native_value=getattr(row,name+'_native'),independent_value=getattr(row,name),status='ACTIVE_QUOTE_DISCREPANCY_NOT_AUTOMATICALLY_OVERRIDDEN'))
            if not certificate['unit_proved']:
                found=unscaled_trade_conflicts(native,q)
                for row in found.itertuples(index=False):
                    unscaled.append(dict(instrument_id=code,trade_date=row.trade_date,provider_volume=row.provider_volume,provider_amount=row.provider_amount,
                        source_selected_sha256=meta['selected_sha256'],unit_still_unproved=True,automatic_bar_override=False))
                coverage.append(dict(instrument_id=code,year=year,status='UNPROVED_VOLUME_OR_AMOUNT_UNIT',new_traded_rows=len(found),certificate=json.dumps(certificate)));continue
            q['volume']=q.provider_volume*certificate['volume_multiplier'];q['amount']=q.provider_amount*certificate['amount_multiplier']
            paired=native.merge(q,on='trade_date',suffixes=('_native',''),validate='one_to_one')
            newly_traded=paired.loc[~paired.observed_trade & paired.volume.gt(0) & paired.amount.gt(0)]
            for row in newly_traded.itertuples(index=False):
                patch=dict(security_id=row.security_id,instrument_id=code,trade_date=row.trade_date,year=year,
                    old_observed_trade=False,new_observed_trade=True,old_trade_status=row.trade_status,new_trade_status=1,
                    old_pre_close=row.pre_close,old_pct_chg=row.pct_chg,previous_independent_close=row.previous_independent_close,
                    provider_event_metadata_json=json.dumps(row.provider_event,ensure_ascii=False),
                    independent_selected_sha256=meta['selected_sha256'],independent_raw_sha256=meta['raw_sha256'],
                    volume_multiplier=certificate['volume_multiplier'],amount_multiplier=certificate['amount_multiplier'],
                    ohlc_matched_control_dates=certificate['ohlc_matched_control_dates'],
                    reference_admission_status='PENDING_ACTION_AND_REFERENCE_CHECK',execution_intraday_evidence_created=False)
                for name in ['open','high','low','close','volume','amount']:
                    patch['old_'+name]=getattr(row,name+'_native');patch['new_'+name]=getattr(row,name)
                patches.append(patch)
            coverage.append(dict(instrument_id=code,year=year,status='UNITS_VERIFIED_AND_COMPARED',new_traded_rows=len(newly_traded),
                certificate=json.dumps(certificate),matched_control_dates=certificate['ohlc_matched_control_dates']))
        except Exception as e:
            coverage.append(dict(instrument_id=code,year=year,status='INDEPENDENT_SCHEMA_REJECTED',error=type(e).__name__+': '+str(e)[:180],new_traded_rows=0))
        if i%2000==0:print('Independent trade-calendar audit',i+1,'/',len(receipts),'new traded rows',len(patches),flush=True)
    patch=pd.DataFrame(patches);patch.to_parquet(output/'proposed_bar_repairs.parquet',index=False);patch.to_csv(output/'proposed_bar_repairs.csv',index=False)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False);pd.DataFrame(conflicts).to_csv(output/'active_quote_discrepancies.csv',index=False)
    pd.DataFrame(unscaled).to_csv(output/'positive_trades_with_unproved_units.csv',index=False)
    write(output/'summary.json',dict(scope='independent_native_nontrade_crosscheck',provisional=provisional,
        source_years_checked=len(receipts),proposed_bar_repairs=len(patches),active_price_discrepancies=len(conflicts),
        source_units_unproved=sum(r['status']=='UNPROVED_VOLUME_OR_AMOUNT_UNIT' for r in coverage),
        positive_trade_conflicts_with_unproved_units=len(unscaled),all_source_dates_compared_even_if_units_unproved=True,
        candidate_promoted=False,new_fits=0,new_backtests=0,factor_or_label_columns_decoded=0,strategy_outcomes_evaluated=0,
        decoded_reserved_market_rows=len(f) if candidate else 0,
        reference_and_action_checks_still_required=True,source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Proposed corrected traded rows',len(patches),'active price disagreements',len(conflicts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['source','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--provisional',action='store_true');p.add_argument('--candidate',type=Path)
    a=p.parse_args();run(a.source,a.output,a.provisional,a.candidate)
