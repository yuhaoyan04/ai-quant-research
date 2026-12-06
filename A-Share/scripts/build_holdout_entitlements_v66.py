"""Exact actual terms; unresolved payment/listing calendars stay in a review queue."""
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.historical_identifiers import intervals_from_history,resolve_at
from build_entitlement_registry_v56 import reconcile,num
from quant_research.physical_entitlements import Distribution
from datetime import date
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    dest=P/'entitlements_working';dest.mkdir(exist_ok=True)
    e=pd.read_parquet(P/'sources/actions/implemented_actions.parquet');nominal=defaultdict(list);candidates=defaultdict(list);files={}
    for r in e.to_dict('records'):nominal[r['instrument_id'],r['EX_DIVIDEND_DATE'][:10]].append(r)
    base=P/'sources/calendars'
    for kind in ['cninfo','sina_calendar']:
        for file in (base/kind).glob('*.json'):
            obj=json.loads(file.read_text());assert obj.get('ok')
            files[str(file.relative_to(ROOT))]=digest(file)
            for r in obj['records']:
                if kind=='cninfo':
                    row=dict(code=obj['code'],dividOperateDate=r['F020D'],dividRegistDate=r.get('F018D'),dividPayDate=r.get('F023D'),
                        stock_credit_date=r.get('F025D'),dividCashPsBeforeTax=str(num(r.get('F012N'))/10),
                        dividStocksPs=str(num(r.get('F010N'))/10),dividReserveToStockPs=str(num(r.get('F011N'))/10),
                        leg_type=r.get('F044V'),leg_id=str((r.get('F044V'),r.get('F001V'),r.get('F006D'))))
                else:
                    row=dict(code=obj['code'],dividOperateDate=r['ex_date'],dividRegistDate=r.get('record_date'),
                        dividStockMarketDate=r.get('stock_listing_date'),dividCashPsBeforeTax=str(num(r.get('cash_per_ten'))/10),
                        dividStocksPs=str(num(r.get('bonus_per_ten'))/10),dividReserveToStockPs=str(num(r.get('reserve_per_ten'))/10))
                row.update(source_kind=kind,source_path=str(file.relative_to(ROOT)))
                assert '2025-01-01'<=row['dividOperateDate'][:10]<='2026-11-25'
                candidates[obj['code'],row['dividOperateDate'][:10]].append(row)
    for file in (base/'baostock').glob('*.json'):
        if file.name=='collection_status.json':continue
        obj=json.loads(file.read_text());assert obj['error_code']=='0'
        files[str(file.relative_to(ROOT))]=digest(file)
        for values in obj['rows']:
            row=dict(zip(obj['fields'],values))
            row.update(source_kind='baostock',source_path=str(file.relative_to(ROOT)))
            candidates[obj['code'],row['dividOperateDate'][:10]].append(row)
    # Build identities from the fixed historical source, never today's name list.
    ids=pd.read_parquet(P/'daily/history.parquet',columns=['instrument_id','security_id','trade_date'])
    identities=intervals_from_history(ids)
    overrides={};overridden=[]
    for reviewed in sorted((P/'sources').glob('actual_distribution_reviews*.json')):
        files[str(reviewed.relative_to(ROOT))]=digest(reviewed)
        for r in json.loads(reviewed.read_text())['records']:
            assert digest(ROOT/r['pdf_path'])==r['pdf_sha256'] and digest(ROOT/r['text_path'])==r['text_sha256']
            assert (r['code'],r['ex_date']) not in overrides
            overrides[r['code'],r['ex_date']]=dict(r,review_file=str(reviewed.relative_to(ROOT)))
    good=[];pending=[]
    for code,ex in sorted(set(nominal)|set(candidates)):
        rows=candidates[code,ex]
        records=sorted({str(r.get('dividRegistDate') or '')[:10] for r in rows}|{str(r.get('EQUITY_RECORD_DATE') or '')[:10] for r in nominal[code,ex]})
        records=[r for r in records if len(r)==10]
        try:
            if not rows and (code,ex) not in overrides:raise ValueError('payment_calendar_not_downloaded')
            sid=resolve_at(identities,code,records[0] if records else ex)
            proof=overrides.get((code,ex))
            if proof:
                assert num(proof['stock_per_share'])>0 or all(num(r.get('dividStocksPs'))+num(r.get('dividReserveToStockPs'))==0 for r in rows)
                ev=Distribution(event_id=f'{sid}:{ex}:distribution',security_id=sid,record_date=date.fromisoformat(proof['record_date']),
                    ex_date=date.fromisoformat(ex),pay_date=date.fromisoformat(proof['pay_date']),cash_per_share=proof['cash_per_share'],
                    stock_per_share=proof['stock_per_share'],evidence=proof['review_file']+';'+proof['pdf_path'],
                    stock_listing_date=date.fromisoformat(proof['stock_listing_date']) if proof.get('stock_listing_date') else None,
                    stock_credit_date=date.fromisoformat(proof['stock_credit_date']) if proof.get('stock_credit_date') else None)
                overridden.append(dict(code=code,ex_date=ex,vendor_rows=rows,nominal_rows=nominal[code,ex]))
            else:ev=reconcile(rows,nominal[code,ex],sid)
            good.append(dict(ev.__dict__))
        except Exception as err:
            pending.append(dict(code=code,ex_date=ex,record_dates=','.join(records),reason=str(err),
                cash_component_present=bool(any(num(r.get('dividCashPsBeforeTax'))>0 for r in rows) or
                    any(num(r.get('PRETAX_BONUS_RMB'))>0 for r in nominal[code,ex]))))
    # Persist Decimal terms as strings, with original dates as ISO.
    for r in good:
        for k,v in list(r.items()):
            if isinstance(v,Decimal):r[k]=str(v)
            elif hasattr(v,'isoformat'):r[k]=v.isoformat()
    fields=['event_id','security_id','record_date','ex_date','cash_per_share','stock_per_share','pay_date','stock_listing_date','stock_credit_date','evidence','terms_basis']
    pd.DataFrame(good,columns=fields).to_parquet(dest/'distributions_working.parquet',index=False)
    pd.DataFrame(pending,columns=['code','ex_date','record_dates','reason','cash_component_present']).to_csv(dest/'calendar_review_queue.csv',index=False)
    write_json(dest/'primary_overrides.json',dict(records=overridden,original_vendor_terms_preserved=True))
    write_json(dest/'manifest.json',dict(good=len(good),pending=len(pending),source_files=files,
        table_sha256=digest(dest/'distributions_working.parquet'),pending_sha256=digest(dest/'calendar_review_queue.csv'),
        source_sha256=digest(__file__),holdout_accessed=True,missing_dates_never_inferred=True))
    print('Actual distribution terms',len(good),'unresolved',len(pending),flush=True)


if __name__=='__main__':main()
