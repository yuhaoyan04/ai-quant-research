"""Independently verify isolated original preservation and market/status repairs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_reserved_market_quality import read_quality_columns
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest
from index_paths import WORKSPACE


def run(candidate,status,halts,output):
    if output.exists():raise ValueError('Use a fresh independent reserved-market audit')
    for p in [status,halts]:validate_files(p)
    output.mkdir(parents=True);manifest=json.loads((candidate/'manifest.json').read_text())
    if manifest['factor_or_label_columns_decoded']!=0 or manifest['strategy_outcomes_evaluated']!=0:raise ValueError('Isolated QA access scope changed')
    ledger=pd.read_csv(halts/'verified_halt_days.csv');ledger.trade_date=pd.to_datetime(ledger.trade_date)
    events=pd.read_csv(status/'effective_status_events.csv');rows=[]
    for record in manifest['years']:
        year=record['year'];path=candidate/f'year={year}/data.parquet';raw=WORKSPACE/f'A-Share/data/a_share_full/daily/year={year}/data.parquet'
        if digest(path)!=record['candidate_sha256'] or digest(raw)!=record['original_source_sha256']:raise ValueError('Candidate or original source changed')
        original=read_quality_columns(raw);cols=original.columns.tolist();original.trade_date=pd.to_datetime(original.trade_date,format='mixed')
        if 'available_date' in original:original.available_date=pd.to_datetime(original.available_date,format='mixed')
        # This candidate contains a market-only allowlist, never factors/labels.
        fields=cols+['source_original_row','reported_security_id','reported_is_st','observed_trade','listing_state']
        f=pd.read_parquet(path,columns=fields);restored=f.loc[f.source_original_row,cols].copy()
        restored.security_id=f.loc[f.source_original_row,'reported_security_id'].to_numpy();restored.is_st=f.loc[f.source_original_row,'reported_is_st'].to_numpy()
        archived=pd.read_parquet(candidate/f'provider_obsolete_identity_rows_{year}.parquet',columns=cols+['reported_security_id','reported_is_st'])
        if len(archived):
            archived.security_id=archived.reported_security_id;archived.is_st=archived.reported_is_st
        restored=pd.concat([restored,archived[cols]],ignore_index=True)
        keys=['instrument_id','security_id','trade_date'];restored=restored.sort_values(keys).reset_index(drop=True);original=original.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(restored[cols],original[cols],check_dtype=False,check_exact=True)
        added=f.loc[~f.source_original_row];expected=ledger.loc[ledger.trade_date.dt.year.eq(year)]
        actual_keys=pd.MultiIndex.from_frame(added[['security_id','trade_date']]);expected_keys=pd.MultiIndex.from_frame(expected[['security_id','trade_date']])
        if len(actual_keys)!=len(expected_keys) or not actual_keys.isin(expected_keys).all():raise ValueError('Unproved missing-day insertion')
        price_fields=['open','high','low','close','pre_close','pct_chg','volume','amount']
        if not added[price_fields].isna().all().all() or added.observed_trade.any() or not added.trade_status.eq(0).all():raise ValueError('Calendar-only halt contains fake tradable quotes')
        if f.duplicated(['security_id','trade_date']).any() or f.is_st.isna().any() or not f.is_st.isin([0,1]).all():raise ValueError('Invalid identities or missing statuses')
        activity=f.trade_status.eq(1)&f.volume.gt(0)&f.amount.gt(0)
        if not activity.eq(f.observed_trade).all():raise ValueError('Invalid observed-trade derivation')
        prices=f[['open','high','low','close']];geometry=np.isfinite(prices).all(axis=1)&prices.gt(0).all(axis=1)&f.high.ge(prices.max(axis=1))&f.low.le(prices.min(axis=1))
        if (activity&~geometry).any():raise ValueError('Active price geometry invalid')
        implied=100*(f.close/f.pre_close-1)
        if (activity&(~np.isfinite(implied)|f.pre_close.le(0)|implied.sub(f.pct_chg).abs().gt(.05))).any():raise ValueError('Active quoted reference inconsistent')
        # Independently derive BSE states by as-of joins, including added halt days.
        risk_rows=0
        for code,g in f.loc[f.instrument_id.str.startswith('bj.')].groupby('instrument_id'):
            schedule=events.loc[events.instrument_id.eq(code)].copy();g=g.sort_values('trade_date')
            if schedule.empty:expected_state=np.zeros(len(g),dtype=int)
            else:
                schedule=schedule.loc[schedule.notice_date.le(schedule.effective_date)].sort_values(['effective_date','notice_date','article_code']).drop_duplicates('effective_date',keep='last')
                schedule['effective_date']=pd.to_datetime(schedule.effective_date)
                merged=pd.merge_asof(g[['trade_date']],schedule[['effective_date','is_st']],left_on='trade_date',right_on='effective_date',direction='backward')
                expected_state=merged.is_st.fillna(0).to_numpy(int)
            if not np.array_equal(g.is_st.to_numpy(int),expected_state):raise ValueError('BSE state chronology differs from independent as-of construction')
            risk_rows+=int(expected_state.sum())
        rows.append(dict(year=year,original_rows_verified=len(original),candidate_rows=len(f),calendar_only_halt_rows=len(added),
            archived_obsolete_identity_rows=len(archived),bse_risk_rows=risk_rows,missing_st=0,uncertified_price_changes=0,
            original_core_fields_preserved_exactly=True,decoded_label_or_factor_columns=0,status='PASS'))
        write(output/f'year-{year}.json',rows[-1]);print('Independent isolated market audit',year,'PASS',flush=True)
    write(output/'summary.json',dict(scope='authorized_isolated_quote_status_calendar_repair_audit',years=rows,
        operational_quality_checks_passed=True,full_research_data_sealed=False,physical_entitlements_certified=False,
        new_fits=0,new_backtests=0,strategy_outcomes_evaluated=0,decoded_label_or_factor_columns=0,strategy_test_state='SEALED',
        candidate_manifest_sha256=digest(candidate/'manifest.json'),source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['candidate','status','halts','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.status,a.halts,a.output)
