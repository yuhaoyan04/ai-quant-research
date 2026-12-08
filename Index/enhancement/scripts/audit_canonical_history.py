"""Independently verify preserved originals, canonical identities and bar corrections."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from collect_full_history_evidence import SOURCE,write
from index_build.sources import digest
from audit_full_history import validate_files


def run(candidate,output):
    if output.exists():raise ValueError('Use a fresh canonical raw-history audit')
    output.mkdir(parents=True)
    meta=json.loads((candidate/'raw_manifest.json').read_text())
    if digest(candidate/'history.parquet')!=meta['history_sha256']:raise ValueError('Candidate history changed')
    fields=['open','high','low','close','volume','amount','pre_close','pct_chg','observed_trade','trade_status','is_st']
    keys=['security_id','instrument_id','trade_date'];columns=keys+fields
    source=pd.read_parquet(SOURCE/'history.parquet',columns=columns+['reported_trade_status']).sort_values(keys).reset_index(drop=True)
    h=pd.read_parquet(candidate/'history.parquet',columns=columns+['source_original_row','action_evidence','qfq_status',*['reported_'+n for n in fields]])
    original=h.loc[h.source_original_row,columns].copy()
    for n in fields:original[n]=h.loc[h.source_original_row,'reported_'+n].to_numpy()
    # The upstream release already distinguishes vendor reported_trade_status
    # from six previously proved repairs in its effective trade_status. Preserve
    # that existing provenance; reverse only this candidate's own keyed patches.
    original['reported_trade_status']=h.loc[h.source_original_row,'reported_trade_status'].to_numpy()
    original['trade_status']=h.loc[h.source_original_row,'trade_status'].to_numpy()
    baseline_bar=pd.read_csv(candidate/'applied_bar_repairs.csv',float_precision='round_trip')
    original_keys=pd.MultiIndex.from_frame(original[['security_id','trade_date']])
    bar_keys=pd.MultiIndex.from_arrays([baseline_bar.security_id,pd.to_datetime(baseline_bar.trade_date)])
    old_at=original_keys.get_indexer(bar_keys)
    if (old_at<0).any():raise ValueError('Missing original bar reversal key')
    original.iloc[old_at,original.columns.get_loc('trade_status')]=baseline_bar.old_trade_status.to_numpy()
    shadow=pd.read_parquet(candidate/'provider_alias_original_rows.parquet',columns=columns+['reported_trade_status'])
    recovered=pd.concat([original,shadow],ignore_index=True).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(recovered,source,check_exact=True,check_dtype=False)
    if h.duplicated(['security_id','trade_date']).any():raise ValueError('Canonical daily collision')
    bar=pd.read_csv(candidate/'applied_bar_repairs.csv',float_precision='round_trip');dates=pd.to_datetime(bar.trade_date)
    idx=pd.MultiIndex.from_frame(h[['security_id','trade_date']]);at=idx.get_indexer(pd.MultiIndex.from_arrays([bar.security_id,dates]))
    if (at<0).any():raise ValueError('Missing certified correction')
    for n in fields:
        if n=='is_st':continue
        a=h.iloc[at][n].to_numpy(dtype=float,na_value=np.nan);b=bar['new_'+n].to_numpy(dtype=float,na_value=np.nan)
        if not np.array_equal(a,b,equal_nan=True):raise ValueError('Candidate bar differs from certified '+n)
    allowed=pd.MultiIndex.from_arrays([bar.security_id,dates]);canon=h.loc[h.source_original_row].copy()
    changed=np.zeros(len(canon),bool)
    for n in ['open','high','low','close','volume','amount','observed_trade','trade_status']:
        baseline=original[n] if n=='trade_status' else canon['reported_'+n]
        changed|=~np.isclose(canon[n].to_numpy(dtype=float,na_value=np.nan),baseline.to_numpy(dtype=float,na_value=np.nan),atol=0,rtol=0,equal_nan=True)
    actual=pd.MultiIndex.from_frame(canon.loc[changed,['security_id','trade_date']])
    if len(actual)!=len(allowed) or not actual.isin(allowed).all():raise ValueError('Uncertified quote or activity change')
    for folder,field in [('bar_proofs','bar_proofs_manifest_sha256'),('identity_proofs','identity_proofs_manifest_sha256'),('status_proofs','status_proofs_manifest_sha256')]:
        validate_files(candidate/folder)
        if digest(candidate/folder/'manifest.json')!=meta[field]:raise ValueError('Proof manifest changed')
    status_count=0
    if meta.get('status_transition_proofs_manifest_sha256'):
        proof=candidate/'status_transition_proofs';validate_files(proof)
        if digest(proof/'manifest.json')!=meta['status_transition_proofs_manifest_sha256']:raise ValueError('Changed ST transition proofs')
        p=pd.read_csv(proof/'verified_status_corrections.csv')
        at=idx.get_indexer(pd.MultiIndex.from_arrays([p.instrument_id,pd.to_datetime(p.trade_date)]))
        # Canonical security_id equals instrument_id for this correction ledger.
        if (at<0).any():raise ValueError('Missing ST correction key')
        np.testing.assert_array_equal(h.iloc[at].reported_is_st.to_numpy(),p.old_is_st.to_numpy())
        np.testing.assert_array_equal(h.iloc[at].is_st.to_numpy(),p.new_is_st.to_numpy())
        normal=h.source_original_row & h.reported_is_st.notna()
        unexpected=normal & h.is_st.ne(h.reported_is_st)
        if set(h.index[unexpected])!=set(at):raise ValueError('Uncertified historical ST override')
        status_count=len(p)
    active=h.loc[h.observed_trade]
    unresolved=active.loc[active.qfq_status.eq('unconfirmed_action_break')]
    unresolved[keys+['close','pre_close','action_evidence']].to_csv(output/'remaining_unproved_connections.csv',index=False)
    write(output/'summary.json',dict(original_rows_preserved_exactly=len(recovered),canonical_rows=len(h),
        original_provider_alias_rows_archived=len(shadow),certified_changed_bars=len(bar),
        restored_traded_rows=int((~bar.old_observed_trade&bar.new_observed_trade).sum()),
        calendar_only_halt_rows=int((~h.source_original_row).sum()),remaining_unproved_connections=len(unresolved),
        all_original_core_fields_verified=True,verified_original_columns=columns+['reported_trade_status'],uncertified_bar_changes=0,global_history_sealed=False,
        independently_verified_st_correction_rows=status_count,
        candidate_history_sha256=meta['history_sha256'],source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Canonical history original-preservation check PASS; remaining reference links',len(unresolved),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['candidate','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.output)
