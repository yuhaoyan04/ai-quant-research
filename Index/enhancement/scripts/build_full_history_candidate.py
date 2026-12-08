"""Materialize proved reference repairs and rebuild every factor/label; never fit a model."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from index_build.history_repair import rebuild_reference_chain
from index_build.history_status import apply_historical_status
from index_build.sources import digest
from index_paths import WORKSPACE
from build_clean_features import SOURCE,checked_release,write
from audit_full_history import validate_files


AS=WORKSPACE/'A-Share'
sys.path[:0]=[str(AS/'src'),str(AS/'scripts')]


def calendar():
    c=pd.read_parquet(AS/'data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    return pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'),'cal_date'])).sort_values()


def history(audit,output,status_proofs=None,bar_proofs=None,identity_proofs=None,status_transition_proofs=None):
    if output.exists():raise ValueError('Use a new candidate output root')
    checked_release();validate_files(audit);output.mkdir(parents=True)
    patch=pd.read_parquet(audit/'validated_reference_repairs.parquet')
    f=pd.read_parquet(SOURCE/'history.parquet').sort_values(['security_id','session_id']).reset_index(drop=True)
    if identity_proofs:
        from shutil import copytree
        from index_build.history_keys import canonicalize_code_history
        validate_files(identity_proofs)
        links=pd.read_csv(identity_proofs/'verified_links.csv')
        f,shadow=canonicalize_code_history(f,links)
        shadow.to_parquet(output/'provider_alias_original_rows.parquet',index=False)
        copytree(identity_proofs,output/'identity_proofs')
    elif bar_proofs:raise ValueError('Bar repairs require audited provider-alias identity handling')
    f['reported_pre_close']=f.pre_close
    f['reported_pct_chg']=f.pct_chg
    if identity_proofs:
        keep=pd.MultiIndex.from_frame(patch[['security_id','trade_date']]).isin(pd.MultiIndex.from_arrays([f.security_id,f.trade_date.dt.strftime('%Y-%m-%d')]))
        skipped=patch.loc[~keep].copy();skipped.to_csv(output/'alias_reference_proofs_retained_for_trace.csv',index=False)
        patch=patch.loc[keep].copy()
    dates=f.trade_date.dt.strftime('%Y-%m-%d');keys=pd.MultiIndex.from_arrays([f.security_id,dates])
    positions=keys.get_indexer(pd.MultiIndex.from_frame(patch[['security_id','trade_date']]))
    if (positions<0).any() or len(np.unique(positions))!=len(positions):raise ValueError('Invalid repair keys')
    # Provider-alias shadows are preserved separately; apply their certified
    # references only to source records that remain in the canonical panel.
    if (positions<0).any():raise ValueError('Reference repair targets absent from canonical history')
    if not f.loc[positions,'qfq_status'].eq('unconfirmed_action_break').all():raise ValueError('Repairs must refer to explicitly unresolved rows')
    np.testing.assert_allclose(f.loc[positions,'pre_close'],patch.old_pre_close,equal_nan=True,atol=0,rtol=0)
    f.loc[positions,'pre_close']=patch.new_pre_close.to_numpy()
    f.loc[positions,'pct_chg']=patch.new_pct_chg.to_numpy()
    f.loc[positions,'action_evidence']=patch.kind.to_numpy()
    if bar_proofs:
        from shutil import copytree
        from index_build.history_bar_repair import apply_certified_bars,reconcile_ordinary_references
        validate_files(bar_proofs)
        f,bar_ledger=apply_certified_bars(f,pd.read_parquet(bar_proofs/'certified_bar_repairs.parquet'),links)
        bar_ledger.to_csv(output/'applied_bar_repairs.csv',index=False)
        f,connections=reconcile_ordinary_references(f)
        connections.to_csv(output/'rechecked_identity_references.csv',index=False)
        copytree(bar_proofs,output/'bar_proofs')
    if status_proofs:
        from shutil import copytree
        validate_files(status_proofs)
        halt_days=pd.read_csv(status_proofs/'verified_halt_days.csv')
        scope=json.loads((status_proofs/'normal_status_scope.json').read_text())
        f=apply_historical_status(f,calendar(),halt_days,scope)
        copytree(status_proofs,output/'status_proofs')
    if status_transition_proofs:
        from shutil import copytree
        validate_files(status_transition_proofs)
        proof_summary=json.loads((status_transition_proofs/'summary.json').read_text())
        if proof_summary['unproved_transitions']!=0:raise ValueError('ST transition proof review remains open')
        changes=pd.read_csv(status_transition_proofs/'verified_status_corrections.csv')
        index=pd.MultiIndex.from_frame(f[['instrument_id','trade_date']])
        at=index.get_indexer(pd.MultiIndex.from_arrays([changes.instrument_id,pd.to_datetime(changes.trade_date)]))
        if (at<0).any() or len(set(at))!=len(at):raise ValueError('Invalid ST correction keys')
        np.testing.assert_array_equal(f.iloc[at].is_st.to_numpy(),changes.old_is_st.to_numpy())
        f.loc[at,'is_st']=changes.new_is_st.to_numpy()
        f.loc[at,'status_provenance']='retrospective_issuer_date_correction'
        changes.to_csv(output/'applied_status_corrections.csv',index=False)
        copytree(status_transition_proofs,output/'status_transition_proofs')
    f=rebuild_reference_chain(f)
    if f.trade_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Reserved observations forbidden')
    f.to_parquet(output/'history.parquet',index=False)
    patch.to_parquet(output/'reference_repairs.parquet',index=False)
    write(output/'raw_manifest.json',dict(scope='all_native_history_with_validated_reference_repairs',rows=len(f),
        history_sha256=digest(output/'history.parquet'),parent_release_sha256=digest(SOURCE/'release.json'),
        repair_audit_sha256=digest(audit/'manifest.json'),repair_count=len(patch),
        bar_repair_count=len(bar_ledger) if bar_proofs else 0,
        bar_proofs_manifest_sha256=digest(bar_proofs/'manifest.json') if bar_proofs else None,
        identity_proofs_manifest_sha256=digest(identity_proofs/'manifest.json') if identity_proofs else None,
        provider_alias_rows_archived=len(shadow) if identity_proofs else 0,
        original_unknown_links_resolved_by_restored_preceding_quotes=int(connections.new_action_evidence.eq('dated_quote_identity_reference').sum()) if bar_proofs else 0,
        newly_exposed_unproved_links=int(connections.new_action_evidence.eq('unconfirmed_break').sum()) if bar_proofs else 0,
        status_proofs_manifest_sha256=digest(status_proofs/'manifest.json') if status_proofs else None,
        status_transition_proofs_manifest_sha256=digest(status_transition_proofs/'manifest.json') if status_transition_proofs else None,
        status_correction_count=len(changes) if status_transition_proofs else 0,
        calendar_only_rows=int((~f.source_original_row).sum()) if status_proofs else 0,
        reconstructed_status_rows=int(f.status_provenance.eq('retrospectively_reconstructed_normal').sum()) if status_proofs else 0,
        initial_seed_classification_corrected=True,originals_overwritten=False,holdout_accessed=False))
    write(output/'build_protocol.json',dict(source_sha256=digest(Path(__file__)),
        chain_sha256=digest(Path(__import__('index_build.history_repair',fromlist=['x']).__file__)),
        primary_quote_and_action_evidence_required=True,new_fits=0,new_backtests=0,holdout_accessed=False))
    print('Rebuilt full reference chain:',len(f),'rows;',len(patch),'proved repairs',flush=True)


def factors(output):
    from quant_research.factor_formula_audit import FACTORS,reconstruct
    from audit_research_factors import benchmark
    f=pd.read_parquet(output/'history.parquet');active=f.loc[f.observed_trade].copy().reset_index()
    days=calendar();market=benchmark(days.to_numpy(dtype='datetime64[D]'))
    print('Rebuilding 61 native factors on the repaired full history',flush=True)
    values=reconstruct(active,market);changes=[]
    for name in FACTORS:
        out=np.full(len(f),np.nan);out[active['index']]=values[name];f[name]=out
    for year in range(2010,2025):
        part=f.loc[f.trade_date.dt.year.eq(year)].sort_values(['trade_date','security_id'])
        old=pd.read_parquet(SOURCE/f'daily/year={year}/data.parquet',columns=['security_id','trade_date',*FACTORS])
        aligned=part[['security_id','trade_date']].merge(old,on=['security_id','trade_date'],how='left',validate='one_to_one')
        for name in FACTORS:
            changes.append(dict(year=year,factor=name,changed=int((~np.isclose(part[name],aligned[name],atol=1e-8,rtol=1e-6,equal_nan=True)).sum()),
                                missing=int(part[name].isna().sum()),infinite=int(np.isinf(part[name]).sum())))
        dest=output/f'daily/year={year}/data.parquet';dest.parent.mkdir(parents=True)
        part.to_parquet(dest,index=False);print('Native factors written',year,len(part),flush=True)
    pd.DataFrame(changes).to_csv(output/'factor_changes.csv',index=False)
    write(output/'factor_manifest.json',dict(factor_columns=list(FACTORS),source_sha256=digest(AS/'src/quant_research/factor_formula_audit.py'),
        history_sha256=digest(output/'history.parquet'),holdout_accessed=False,
        financial_fields_recomputed_arithmetically_but_not_pit_admitted=True))


def labels(output):
    from quant_research.execution_timeline import scheduled_returns
    from quant_research.factor_formula_audit import FACTORS
    meta=json.loads((SOURCE/'raw_windows_manifest.json').read_text())
    if digest(SOURCE/'raw_windows.parquet')!=meta['sha256']:raise ValueError('Raw transaction endpoints changed')
    windows=pd.read_parquet(SOURCE/'raw_windows.parquet')
    valid=windows.quote_valid&windows.trades_valid&windows.shares.gt(0)&windows.amount.gt(0)
    endpoints=windows[['security_id','trade_date']].copy()
    endpoints['vwap']=(windows.amount/windows.shares).where(valid);endpoints['near_close']=windows.close.where(valid)
    h=pd.read_parquet(output/'history.parquet',filters=[('trade_date','>=',pd.Timestamp('2010-01-01'))])
    p=h.merge(endpoints,on=['security_id','trade_date'],how='left',validate='one_to_one').sort_values(['trade_date','security_id'])
    p['official_close']=p.close*p.qfq_multiplier
    p['open']=p.open*p.qfq_multiplier;p['close']=p.near_close*p.qfq_multiplier;p['vwap']*=p.qfq_multiplier
    p['segment']=p.qfq_segment_start_session
    labels=scheduled_returns(p,calendar());parts={};coverage=[]
    for year in range(2010,2025):
        part=labels.loc[labels.trade_date.dt.year.eq(year)]
        path=output/f'daily/year={year}/data.parquet';source=pd.read_parquet(path)
        daily=source.merge(part,on=['security_id','trade_date'],validate='one_to_one')
        daily.to_parquet(path,index=False)
        parts[str(year)]=dict(path=str(path.relative_to(output)),rows=len(daily),sha256=digest(path))
        coverage.append(dict(year=year,rows=len(daily),**{n:int(daily[n].notna().sum()) for n in ['open1d','open5d','close1d','close5d','vwap1d','vwap5d']}))
    pd.DataFrame(coverage).to_csv(output/'label_coverage.csv',index=False)
    p[['security_id','instrument_id','trade_date','open','close','vwap','official_close','segment','observed_trade']].to_parquet(output/'adjusted_endpoints.parquet',index=False)
    write(output/'manifest.json',dict(protocol='full_native_history_reference_repair_candidate',rows=sum(x['rows'] for x in parts.values()),
        start_date='2010-01-04',end_date='2024-12-31',holdout_accessed=False,factor_columns=list(FACTORS),partitions=parts,
        accounting_basis='Verified reference-return proxy; not physical entitlement accounting',
        raw_manifest_sha256=digest(output/'raw_manifest.json'),raw_window_sha256=meta['sha256'],
        source_code_sha256=digest(Path(__file__)),timeline_sha256=digest(AS/'src/quant_research/execution_timeline.py')))
    print('All six calendar-lagged label columns rebuilt; no model fitting',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--status-proofs',type=Path);p.add_argument('--bar-proofs',type=Path);p.add_argument('--identity-proofs',type=Path)
    p.add_argument('--status-transition-proofs',type=Path)
    p.add_argument('--stage',choices=['history','factors','labels','all'],default='all');a=p.parse_args()
    for name in (['history','factors','labels'] if a.stage=='all' else [a.stage]):
        history(a.audit,a.output,a.status_proofs,a.bar_proofs,a.identity_proofs,a.status_transition_proofs) if name=='history' else globals()[name](a.output)
