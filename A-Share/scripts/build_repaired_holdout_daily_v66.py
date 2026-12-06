"""Extend Data60 causally with frozen raw rows and dated action evidence only."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.factor_formula_audit import reconstruct,FACTORS,RAW as FACTOR_RAW
from authorized_action_evidence_v66 import corroborate_connections
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66/daily_r2'
OLD=ROOT/'data/processed/a_share_audited_research_v60'
RAW=ROOT/'data/processed/daily_pit_amount_verified_v1'
ACTIONS=ROOT/'data/processed/a_share_final_holdout_v66/sources/actions'


def main():
    P.mkdir(parents=True,exist_ok=True)
    if (P/'manifest.json').exists():
        m=json.loads((P/'manifest.json').read_text())
        for name,sha in m['files'].items():assert digest(P/name)==sha
        return
    old=pd.read_parquet(OLD/'history.parquet');parts=[];sources={str((OLD/'release.json').relative_to(ROOT)):digest(OLD/'release.json')}
    columns=[c for c in old.columns if not c.startswith('qfq_') and c not in {'reported_trade_status','status_repaired','source_epoch','action_evidence'}]
    manifest=json.loads((RAW/'manifest.json').read_text())
    for year in (2025,2026):
        rel=f'daily/year={year}/data.parquet';src=RAW/rel;assert digest(src)==manifest['partitions'][rel]['sha256']
        f=pd.read_parquet(src,columns=columns);f=f.loc[f.canonical_security_day].copy()
        f['reported_trade_status']=f.trade_status;f['status_repaired']=False;parts.append(f)
        sources[str(src.relative_to(ROOT))]=digest(src)
    tail=pd.concat(parts,ignore_index=True);tail.trade_date=pd.to_datetime(tail.trade_date).astype('datetime64[ns]')
    assert tail.trade_date.min()==pd.Timestamp('2025-01-02') and tail.trade_date.max()==pd.Timestamp('2026-11-25')
    f=pd.concat([old,tail],ignore_index=True).sort_values(['security_id','session_id']).reset_index(drop=True)
    assert not f.duplicated(['security_id','trade_date']).any()
    f['available_date']=pd.to_datetime(f.available_date).astype('datetime64[ns]')
    f['trade_date']=pd.to_datetime(f.trade_date).astype('datetime64[ns]')
    same=f.security_id.eq(f.security_id.shift());continuous=same&f.session_id.sub(f.session_id.shift()).eq(1)
    epoch=(~continuous|(~f.observed_trade&f.trade_status.ne(0))).cumsum().to_numpy()
    active=f.loc[f.observed_trade].copy();active['_position']=np.flatnonzero(f.observed_trade);active['epoch']=epoch[active._position]
    active['previous_close']=active.groupby('security_id',sort=False).close.shift()
    active['previous_date']=active.groupby('security_id',sort=False).trade_date.shift()
    active['reference_ratio']=active.pre_close/active.previous_close
    new=active.trade_date.ge('2025-01-01');candidate=new&active.previous_close.notna()&active.reference_ratio.sub(1).abs().gt(1e-10)
    e=pd.read_parquet(ACTIONS/'implemented_actions.parquet')
    primary=pd.DataFrame(dict(instrument_id=e.instrument_id,trade_date=pd.to_datetime(e.EX_DIVIDEND_DATE).dt.normalize(),
        dividPlanDate=e.NOTICE_DATE.fillna(e.PLAN_NOTICE_DATE),
        dividCashPsBeforeTax=pd.to_numeric(e.PRETAX_BONUS_RMB,errors='coerce').fillna(0)/10,
        dividStocksPs=pd.to_numeric(e.BONUS_RATIO,errors='coerce').fillna(0)/10,
        dividReserveToStockPs=pd.to_numeric(e.IT_RATIO,errors='coerce').fillna(0)/10))
    supplemental=[];extra_sources={}
    for file in sorted((ROOT/'data/processed/a_share_final_holdout_v66/sources/calendars/cninfo').glob('*.json')):
        obj=json.loads(file.read_text());assert obj.get('ok');extra_sources[str(file.relative_to(ROOT))]=digest(file)
        for r in obj['records']:
            if not r.get('F006D') or not r.get('F020D'):continue
            supplemental.append(dict(instrument_id=obj['code'],effective_date=pd.Timestamp(r['F020D']),notice_date=pd.Timestamp(r['F006D']),
                source='cninfo_actual_dividend',cash=float(r.get('F012N') or 0)/10,bonus=float(r.get('F010N') or 0)/10,
                reserve=float(r.get('F011N') or 0)/10,rights=0.,rights_price=0.))
    rights_file=ROOT/'data/processed/a_share_final_holdout_v66/sources/rights_market.json'
    ro=json.loads(rights_file.read_text())['result'];assert ro['count']==len(ro['data']) and ro['pages']==1
    extra_sources[str(rights_file.relative_to(ROOT))]=digest(rights_file)
    for r in ro['data']:
        code=r['SECURITY_CODE'];code=('sh.' if code.startswith('6') else 'sz.')+code
        supplemental.append(dict(instrument_id=code,effective_date=pd.Timestamp(r['EX_DIVIDEND_DATE']),notice_date=pd.Timestamp(r['FIRST_NOTICE_DATE']),
            source='actual_paid_rights_issuance_reference',cash=0.,bonus=0.,reserve=0.,rights=float(r['ISSUE_NUM'])/float(r['TOTAL_SHARES_BEFORE']),rights_price=float(r['ISSUE_PRICE'])))
    pdf_file=ROOT/'data/processed/a_share_final_holdout_v66/sources/actual_notices/differential_actions.parquet'
    patches=pd.read_parquet(pdf_file)
    extra_sources[str(pdf_file.relative_to(ROOT))]=digest(pdf_file)
    extra_sources[str((pdf_file.parent/'parse_manifest.json').relative_to(ROOT))]=digest(pdf_file.parent/'parse_manifest.json')
    for r in patches.itertuples():
        supplemental.append(dict(instrument_id=r.instrument_id,effective_date=pd.Timestamp(r.effective_date),notice_date=pd.Timestamp(r.notice_date),
            source='primary_issuer_reference_formula',cash=r.cash,bonus=r.bonus,reserve=r.reserve,rights=r.rights,rights_price=r.rights_price))
    supplemental=pd.DataFrame(supplemental)
    accepted,proof=corroborate_connections(active.loc[candidate].reset_index(drop=True),primary,
        supplemental,
        .010001+2e-6*active.loc[candidate,'previous_close'].abs().to_numpy(),return_proof=True)
    supported=pd.Series(False,index=active.index);supported.loc[candidate]=accepted
    ordinary=active.reference_ratio.sub(1).abs().le(1e-10)
    ret=active.close/active.pre_close-1
    valid=np.isfinite(ret)&active.pre_close.gt(0)&((ret*100-active.pct_chg).abs()<=.05)
    linked_new=(active.epoch.eq(active.epoch.shift())&(ordinary|supported)&valid)
    linked=np.where(new,linked_new,active.qfq_status.eq('linked'))
    reset=~linked;start=np.maximum.accumulate(np.where(reset,np.arange(len(active)),0))
    steps=np.where(linked,active.pre_close/active.previous_close,1.)
    logs=pd.Series(-np.log(steps)).groupby(start,sort=False).cumsum().to_numpy()
    np.testing.assert_allclose(logs[~new],active.loc[~new,'qfq_log_scale'],atol=1e-8,rtol=1e-10)
    old_segments=active.loc[~new,'qfq_segment_start_session'].to_numpy();segments=active.session_id.to_numpy()[start]
    np.testing.assert_array_equal(segments[~new],old_segments)
    active['qfq_log_scale']=logs;active['qfq_segment_start_session']=segments
    active.loc[new,'qfq_history_multiplier']=np.where(linked_new[new],steps[new],np.nan)
    active.loc[new,'qfq_status']=np.where(linked_new[new],'linked',np.where(~ordinary[new]&active.loc[new,'previous_close'].notna(),'unconfirmed_action_break','segment_start'))
    active.loc[new,'action_evidence']=np.where(ordinary[new],'ordinary',np.where(supported[new],'dated_implementation','unconfirmed_break'))
    active.loc[new,'qfq_return_1d']=ret[new].where(linked_new[new]);active.loc[new,'return_1d']=ret[new]
    active.loc[new,'return_reference_consistent']=valid[new]
    for col in ['qfq_log_scale','qfq_segment_start_session','qfq_history_multiplier','qfq_status','action_evidence','qfq_return_1d','return_1d','return_reference_consistent']:
        f.loc[active._position,col]=active[col].to_numpy()
    f.qfq_status=f.qfq_status.fillna('no_trade')
    f.to_parquet(P/'history.parquet',index=False)
    proof.to_parquet(P/'dated_action_proofs.parquet',index=False)
    active.loc[candidate,['security_id','instrument_id','trade_date','pre_close','previous_close','reference_ratio','qfq_status','action_evidence']].to_parquet(P/'action_audit.parquet',index=False)
    print('Raw suffix verified',len(tail),'new nonidentity',int(candidate.sum()),'corroborated',int(supported.sum()),flush=True)
    # Same factor implementation and CSI300 benchmark, now causally extended.
    cal=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    bench=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','close','pre_close','pct_chg'],
        filters=[('instrument_id','=','sh.000300'),('trade_date','<=','2026-11-25')])
    implied=bench.close/bench.pre_close.where(bench.pre_close.gt(0))-1
    returns=pd.Series(implied.where(implied.gt(-1)&(implied*100-bench.pct_chg).abs().le(.05)).to_numpy(),index=pd.to_datetime(bench.trade_date)).reindex(days).to_numpy()
    print('Rebuilding61 causal factors',len(active),flush=True)
    active=active.drop(columns=['_position']).reset_index(drop=True)
    values=reconstruct(active,returns)
    for name in FACTORS:active[name]=values[name]
    # A complete preholdout year must reproduce its frozen values exactly.
    check=active.loc[active.trade_date.dt.year.eq(2024),['security_id','trade_date',*FACTORS]]
    prior=pd.read_parquet(OLD/'daily/year=2024/data.parquet',columns=['security_id','trade_date','observed_trade',*FACTORS])
    prior=prior.loc[prior.observed_trade].drop(columns='observed_trade')
    check=check.merge(prior,on=['security_id','trade_date'],suffixes=('_new','_old'),validate='one_to_one')
    for name in FACTORS:np.testing.assert_allclose(check[name+'_new'],check[name+'_old'],atol=1e-8,rtol=1e-6,equal_nan=True,err_msg=name)
    extras=active.loc[active.trade_date.ge('2024-01-01'),['security_id','trade_date',*FACTORS]]
    # Keep missing factors on inactive rows; no target or price filling.
    result=f.loc[f.trade_date.ge('2024-01-01')].merge(extras,on=['security_id','trade_date'],how='left',validate='one_to_one')
    files={}
    for year in (2024,2025,2026):
        dest=P/f'year={year}/data.parquet';dest.parent.mkdir(exist_ok=True)
        result.loc[result.trade_date.dt.year.eq(year)].to_parquet(dest,index=False);files[str(dest.relative_to(P))]=digest(dest)
    files.update({n:digest(P/n) for n in ['history.parquet','dated_action_proofs.parquet','action_audit.parquet']})
    freeze_plan(P/'manifest.json',dict(files=files,sources=sources,first='2025-01-02',last='2026-11-25',
        historical_2024_all61_reproduced=True,price_gaps_used_as_actions=False,source_sha256=digest(__file__),
        factor_implementation_sha256=digest(ROOT/'src/quant_research/factor_formula_audit.py'),
        implementation_terms_sha256=digest(ACTIONS/'manifest.json'),holdout_accessed=True,
        new_unconfirmed_links=int((active.trade_date.ge('2025-01-01')&active.qfq_status.eq('unconfirmed_action_break')).sum()),
        additional_dated_sources=extra_sources,authorized_evidence_code_sha256=digest(ROOT/'scripts/authorized_action_evidence_v66.py')))
    print('Final61 suffix factors accepted',flush=True)


if __name__=='__main__':main()
