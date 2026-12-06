"""Reference certificates independently reveal events absent from dividend feeds."""
import json
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.historical_identifiers import intervals_from_history,resolve_at
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'


def actual_key(identities,code,ex):
    return resolve_at(identities,code,ex),ex


def main():
    proof=pd.read_parquet(P/'daily_final/dated_action_proofs.parquet')
    ordinary=pd.read_parquet(P/'entitlements_working/distributions_working.parquet')
    zero=pd.read_parquet(P/'entitlements_working/restructuring_reviews.parquet')
    rights=pd.read_parquet(P/'rights/rights_working.parquet')
    complete=set(zip(ordinary.security_id,ordinary.ex_date))|set(zip(zero.security_id,zero.ex_date))|set(zip(rights.security_id,rights.ex_date))
    candidates=set((P/'sources/final_candidate_calendars/candidate_codes.txt').read_text().split());rows=[]
    identities=intervals_from_history(pd.read_parquet(P/'daily_final/history.parquet',columns=['security_id','instrument_id','trade_date']))
    for t in proof.itertuples():
        if t.instrument_id.startswith('bj.'):continue
        for ex in t.effective_dates.split(','):
            try:key=actual_key(identities,t.instrument_id,ex)
            except ValueError:key=(None,ex)
            rows.append(dict(code=t.instrument_id,security_id=key[0],ex_date=ex,complete=key in complete,candidate=t.instrument_id in candidates))
    f=pd.DataFrame(rows).drop_duplicates();f.to_csv(P/'entitlements_working/reference_inventory.csv',index=False)
    missing=f.loc[~f.complete];assert not missing.candidate.any(),missing.loc[missing.candidate].to_dict('records')
    queue=pd.read_csv(P/'entitlements_working/calendar_review_queue.csv')
    assert not queue.code.isin(candidates).any()
    write_json(P/'entitlements_working/inventory_acceptance.json',dict(reference_events=len(f),unproved_unheld_events=len(missing),
        candidate_unproved_events=0,candidate_pending_record_dates=0,source_sha256=digest(__file__),holdout_accessed=True,
        actual_registry_sha256=digest(P/'entitlements_working/distributions_working.parquet')))
    # Legal closure excludes share exchanges; the complete notice list still
    # controls trading eligibility in the matching engine.
    notices=pd.read_csv(P/'sources/notices/listing_notices.csv')
    sources={r['source_id'] for r in json.loads((P/'share_exchanges.json').read_text())['events']}
    notices.loc[notices.closed_on.notna()&~notices.security_id.isin(sources)].to_csv(P/'sources/notices/financial_closure_notices.csv',index=False)
    print('Candidate reference-to-actual calendar inventory accepted',len(f),'events',flush=True)


if __name__=='__main__':main()
