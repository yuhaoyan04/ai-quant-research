"""Apply13 independently printed equations; recompute affected histories causally."""
import json
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.factor_formula_audit import reconstruct,FACTORS
P=ROOT/'data/processed/a_share_final_holdout_v66'
D=P/'daily_final'


def main():
    D.mkdir(exist_ok=True)
    if (D/'manifest.json').exists():
        for name,sha in json.loads((D/'manifest.json').read_text())['files'].items():assert digest(D/name)==sha
        return
    base=P/'daily_r2';source=json.loads((base/'manifest.json').read_text())
    for name,sha in source['files'].items():assert digest(base/name)==sha
    proof_file=P/'sources/reviewed_reference_clauses.json';certificates=json.loads(proof_file.read_text())['records']
    ids={r['security_id'] for r in certificates};assert len(ids)==13
    f=pd.read_parquet(base/'history.parquet');take=f.security_id.isin(ids);part=f.loc[take].copy();part['_position']=part.index
    active=part.loc[part.observed_trade].copy().reset_index(drop=True)
    previous=active.groupby('security_id',sort=False).close.shift();previous_date=active.groupby('security_id',sort=False).trade_date.shift()
    keys=pd.MultiIndex.from_arrays([active.security_id,active.trade_date]);fixes={(r['security_id'],pd.Timestamp(r['effective_date'])):r for r in certificates}
    corrected=keys.isin(fixes);assert int(corrected.sum())==13
    assert active.loc[corrected,'qfq_status'].eq('unconfirmed_action_break').all()
    old_log=active.qfq_log_scale.to_numpy().copy();old_segment=active.qfq_segment_start_session.to_numpy().copy()
    valid=np.isfinite(active.close/active.pre_close)&active.pre_close.gt(0)&((active.close/active.pre_close-1)*100-active.pct_chg).abs().le(.05)
    assert valid[corrected].all()
    linked=active.qfq_status.eq('linked').to_numpy()|corrected
    start=np.maximum.accumulate(np.where(~linked,np.arange(len(active)),0));steps=np.where(linked,active.pre_close/previous,1.)
    active['qfq_log_scale']=pd.Series(-np.log(steps)).groupby(start,sort=False).cumsum().to_numpy()
    active['qfq_segment_start_session']=active.session_id.to_numpy()[start]
    historical=active.trade_date.lt('2025-01-01')
    np.testing.assert_allclose(active.loc[historical,'qfq_log_scale'],old_log[historical],atol=1e-8,rtol=1e-10)
    np.testing.assert_array_equal(active.loc[historical,'qfq_segment_start_session'],old_segment[historical])
    active.loc[corrected,'qfq_history_multiplier']=(active.pre_close/previous)[corrected]
    active.loc[corrected,'qfq_status']='linked';active.loc[corrected,'action_evidence']='dated_primary_equation_and_calendar'
    active.loc[corrected,'qfq_return_1d']=(active.close/active.pre_close-1)[corrected]
    fields=['qfq_log_scale','qfq_segment_start_session','qfq_history_multiplier','qfq_status','action_evidence','qfq_return_1d']
    for col in fields:f.loc[active._position,col]=active[col].to_numpy()
    f.to_parquet(D/'history.parquet',index=False)
    proofs=pd.read_parquet(base/'dated_action_proofs.parquet');extra=[]
    for i in np.flatnonzero(corrected):
        a=active.iloc[i];r=fixes[a.security_id,a.trade_date]
        extra.append(dict(instrument_id=a.instrument_id,trade_date=a.trade_date,previous_date=previous_date.iloc[i],
            source='primary_explicit_equation_calendar_review',effective_dates=str(a.trade_date.date()),
            expected_reference=r['expected_reference'],published_reference=a.pre_close,difference=r['expected_reference']-a.pre_close))
    proofs=pd.concat([proofs,pd.DataFrame(extra)],ignore_index=True)
    for col in ['trade_date','previous_date']:proofs[col]=pd.to_datetime(proofs[col]).astype('datetime64[ns]')
    proofs.to_parquet(D/'dated_action_proofs.parquet',index=False)
    audit=pd.read_parquet(base/'action_audit.parquet');ix=pd.MultiIndex.from_arrays([audit.security_id,audit.trade_date]);patch=ix.isin(fixes)
    audit.loc[patch,'qfq_status']='linked';audit.loc[patch,'action_evidence']='dated_primary_equation_and_calendar'
    audit.to_parquet(D/'action_audit.parquet',index=False)
    cal=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet',columns=['cal_date','is_open'])
    days=pd.DatetimeIndex(pd.to_datetime(cal.loc[cal.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    bench=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','close','pre_close','pct_chg'],
        filters=[('instrument_id','=','sh.000300'),('trade_date','<=','2026-11-25')])
    r=bench.close/bench.pre_close.where(bench.pre_close.gt(0))-1
    returns=pd.Series(r.where(r.gt(-1)&(r*100-bench.pct_chg).abs().le(.05)).to_numpy(),index=pd.to_datetime(bench.trade_date)).reindex(days).to_numpy()
    values=reconstruct(active.drop(columns='_position'),returns)
    factors=pd.DataFrame({n:values[n] for n in FACTORS},index=pd.MultiIndex.from_frame(active[['security_id','trade_date']]))
    updated=f.loc[take].set_index(['security_id','trade_date'])
    files={}
    for year in [2024,2025,2026]:
        old=pd.read_parquet(base/f'year={year}/data.parquet').set_index(['security_id','trade_date']);g=old.copy()
        selection=g.index.get_level_values('security_id').isin(ids);indices=g.index[selection]
        g.loc[indices,fields]=updated.reindex(indices)[fields].to_numpy()
        act=indices.isin(factors.index);g.loc[indices[act],list(FACTORS)]=factors.reindex(indices[act])[list(FACTORS)].to_numpy()
        if year==2024:
            np.testing.assert_allclose(g[list(FACTORS)],old[list(FACTORS)],equal_nan=True,atol=1e-8,rtol=1e-6)
        dest=D/f'year={year}/data.parquet';dest.parent.mkdir(exist_ok=True);g.reset_index().to_parquet(dest,index=False)
        files[str(dest.relative_to(D))]=digest(dest)
    for name in ['history.parquet','dated_action_proofs.parquet','action_audit.parquet']:files[name]=digest(D/name)
    freeze_plan(D/'manifest.json',dict(files=files,parent_manifest_sha256=digest(base/'manifest.json'),
        primary_review_sha256=digest(proof_file),source_sha256=digest(__file__),source_rows=len(f),
        historical_2024_all61_reproduced=True,holdout_accessed=True,price_gaps_used_as_actions=False,
        additional_published_equations=13,affected_histories_recomputed=13,
        new_unconfirmed_links=int(audit.qfq_status.eq('unconfirmed_action_break').sum()),
        unknown_links_break_segments=True,training_prefix_changed=False))
    print('Final repaired suffix accepted;13 complete histories rebuilt; training prefix identical',flush=True)


if __name__=='__main__':main()
