"""Close native ST transition review with explicit corrected and terminal states."""
import argparse
import json
from pathlib import Path
import pandas as pd
from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def run(audit,reviewed,terminal,output):
    if output.exists():raise ValueError('Use a fresh combined status proof version')
    for root in [audit,reviewed,terminal]:validate_files(root)
    f=pd.read_csv(audit/'transition_decisions.csv');r=pd.read_csv(reviewed/'reviewed_status_certificates.csv')
    t=pd.read_csv(terminal/'terminal_status_certificates.csv')
    if r.duplicated(['instrument_id','trade_date']).any() or t.duplicated(['instrument_id','trade_date']).any():raise ValueError('Duplicate status certificates')
    decisions=[];corrections=[]
    for row in f.itertuples(index=False):
        base=dict(instrument_id=row.instrument_id,native_transition_date=row.trade_date,native_is_st=row.native_is_st)
        review=r.loc[r.instrument_id.eq(row.instrument_id)&r.trade_date.eq(row.trade_date)]
        end=t.loc[t.instrument_id.eq(row.instrument_id)&t.trade_date.eq(row.trade_date)]
        if len(review):
            p=review.iloc[0]
            if p.is_st!=row.native_is_st:raise ValueError('Reviewed state conflicts with native target')
            state=p.evidence_grade;effective=p.verified_effective_date;listing='LISTED'
            if effective!=row.trade_date:
                if effective>row.trade_date:raise ValueError('Later status changes require interval review')
                corrections.append(dict(instrument_id=row.instrument_id,trade_date=effective,
                    old_is_st=1-row.native_is_st,new_is_st=row.native_is_st,
                    source='reviewed_status_certificates.csv',evidence_grade=state,original_pit_receipt_proved=False))
        elif len(end):state='official_exchange_terminal_register_retrospective';effective=row.trade_date;listing='DELISTED'
        elif row.status=='CONTEMPORANEOUSLY_CORROBORATED':state='contemporaneous_issuer_original';effective=row.trade_date;listing='LISTED'
        else:state='UNPROVED';effective=None;listing=None
        decisions.append(dict(**base,verified_effective_date=effective,listing_state=listing,evidence_grade=state))
    output.mkdir(parents=True);d=pd.DataFrame(decisions);d.to_csv(output/'transition_certificates.csv',index=False)
    pd.DataFrame(corrections,columns=['instrument_id','trade_date','old_is_st','new_is_st','source','evidence_grade','original_pit_receipt_proved']).to_csv(output/'verified_status_corrections.csv',index=False)
    write(output/'summary.json',dict(native_transitions=len(d),unproved_transitions=int(d.evidence_grade.eq('UNPROVED').sum()),
        evidence_grades=d.evidence_grade.value_counts().to_dict(),status_correction_rows=len(corrections),
        st_zero_does_not_imply_normal_tradable=True,original_pit_receipt_proved=False,new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(source_manifests={str(p):digest(p/'manifest.json') for p in [audit,reviewed,terminal]},
        source_code_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Combined historical ST proof:',len(d),'transitions;',int(d.evidence_grade.eq('UNPROVED').sum()),'unproved',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['audit','reviewed','terminal','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.audit,a.reviewed,a.terminal,a.output)
