"""Cross-check preceding active bars behind still-unproved reference connections."""
import argparse
import json
from pathlib import Path
from shutil import copy2
import pandas as pd
from index_build.history_market import quote_frame
from index_build.history_quality import parse_bounded_sohu
from index_build.sources import digest
from collect_full_history_evidence import write,decode_json
from audit_full_history import validate_files


def run(candidate,remaining,controls,dated,output):
    if output.exists():raise ValueError('Use a new exact-date price-anchor audit')
    for p in [remaining,controls,dated]:validate_files(p)
    output.mkdir(parents=True);(output/'third').mkdir();(output/'third/quotes').mkdir();(output/'audit').mkdir()
    u=pd.read_csv(remaining/'remaining_unproved_connections.csv')
    f=pd.read_parquet(candidate/'history.parquet',columns=['security_id','instrument_id','trade_date','open','high','low','close','pre_close','observed_trade'])
    if f.trade_date.max()>=pd.Timestamp('2025-01-01'):raise ValueError('Pre2025 anchor audit only')
    f.trade_date=f.trade_date.dt.strftime('%Y-%m-%d');f=f.set_index(['instrument_id','trade_date']);conflicts=[];corroboration=[]
    for r in u.itertuples(index=False):
        path=controls/'selected'/f'{r.instrument_id}_{r.trade_date}_raw.json'
        if not path.exists():continue
        raw=json.loads(path.read_text());frame=quote_frame(raw).sort_values('trade_date');q=frame.loc[frame.trade_date.lt(r.trade_date)]
        if q.empty:continue
        q=q.iloc[-1];day=q.trade_date;key=(r.instrument_id,day)
        if key not in f.index:continue
        original=f.loc[key]
        if isinstance(original,pd.DataFrame):raise ValueError('Ambiguous native anchor identity')
        if not original.observed_trade:continue
        differences=[n for n in ['open','high','low','close'] if abs(original[n]-q[n])>1e-8]
        if not differences:continue
        third=dated/'quotes'/f'{r.instrument_id}_{day}.json'
        if not third.exists():continue
        try:
            s=parse_bounded_sohu(decode_json(third.read_bytes()),'2006-01-01',day);s=s.loc[s.trade_date.eq(day)]
            if len(s)!=1 or not s.reference_consistent.item():continue
        except (ValueError,TypeError,KeyError):continue
        copy2(third,output/'third/quotes'/third.name)
        for n in differences:
            conflicts.append(dict(instrument_id=r.instrument_id,trade_date=day,column=n,native_value=original[n],independent_value=q[n],
                independent_selected_sha256=digest(path),source_kind='bounded_independent_raw_quote',trigger_connection_date=r.trade_date))
            corroboration.append(dict(instrument_id=r.instrument_id,trade_date=day,column=n,native_value=original[n],independent_value=q[n],third_value=s[n].item(),third_sha256=digest(third)))
    c=pd.DataFrame(conflicts).drop_duplicates(['instrument_id','trade_date','column']);c.to_csv(output/'audit/active_quote_discrepancies.csv',index=False)
    pd.DataFrame(columns=['instrument_id','trade_date']).to_csv(output/'audit/proposed_bar_repairs.csv',index=False)
    pd.DataFrame(corroboration).to_csv(output/'corroboration.csv',index=False)
    for folder in ['audit','third']:
        root=output/folder
        write(root/'manifest.json',dict(scope='additional_pre2025_price_anchors',parent_source_manifests={str(p):digest(p/'manifest.json') for p in [remaining,controls,dated]},
            candidate_history_sha256=digest(candidate/'history.parquet'),files={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()}))
    write(output/'summary.json',dict(discrepant_fields=len(c),discrepant_bars=len(c.drop_duplicates(['instrument_id','trade_date'])),automatic_corrections=0,new_fits=0,new_backtests=0,source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Additional preceding active price anchors',len(c),'fields on',len(c.drop_duplicates(['instrument_id','trade_date'])),'bars',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['candidate','remaining','controls','dated','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.candidate,a.remaining,a.controls,a.dated,a.output)
