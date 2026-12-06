"""No new shares to original holders is a legal allocation fact, not gap smoothing."""
import json,re
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from quant_research.historical_identifiers import intervals_from_history,resolve_at
from review_actual_cash_v56 import contains_date
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'
CASES=[('sh.600165','2025-12-11'),('sz.002647','2025-03-13'),('sz.002742','2025-12-10'),
       ('sz.300091','2026-02-12'),('sz.300093','2025-11-20'),('sz.300159','2025-12-24'),('sz.000793','2026-06-22')]


def main():
    ids=intervals_from_history(pd.read_parquet(P/'daily_final/history.parquet',columns=['security_id','instrument_id','trade_date']))
    source=P/'sources/actual_notices';rows=[];pending=[]
    for code,ex in CASES:
        q=json.loads((source/'queries'/f'{code[3:]}_{ex}.json').read_text());matches=[]
        for n in q['notices']:
            t=source/'text'/f"{n['article_code']}.txt"
            if not t.exists() or not n['notice_date']<ex:continue
            raw=t.read_text();s=re.sub(r'\s+','',raw)
            clause=re.search(r'不(?:再)?向.{0,12}(?:原股东|原出资人).{0,8}分配',s)
            if not clause or not contains_date(raw,ex):continue
            pdf=source/'pdf'/f"{n['article_code']}.pdf";meta=json.loads(pdf.with_suffix('.json').read_text())
            assert meta['ok'] and digest(pdf)==meta['sha256'] and code[3:] in s
            matches.append(dict(security_id=resolve_at(ids,code,ex),instrument_id=code,ex_date=ex,
                clause=clause.group(),pdf_path=str(pdf.relative_to(ROOT)),pdf_sha256=digest(pdf),text_sha256=digest(t),
                classification='restructuring_no_credit_to_original_shareholder',cash_for_this_leg='0',stock_per_original_share='0'))
        if matches:rows.append(matches[0])
        else:pending.append(dict(code=code,ex_date=ex,reason='explicit zero allocation/date not certified'))
    merger=json.loads((P/'merger_target_zero_allocations.json').read_text())
    for r in merger['records']:
        rows.append(dict(security_id=resolve_at(ids,r['instrument_id'],r['date']),instrument_id=r['instrument_id'],ex_date=r['date'],
            clause=merger['basis'],classification='no_additional_target_free_allocation',cash_for_this_leg='0',stock_per_original_share='0',
            source_registry_sha256=digest(P/'share_exchanges.json')))
    out=P/'entitlements_working';pd.DataFrame(rows).to_parquet(out/'restructuring_reviews.parquet',index=False)
    write_json(out/'zero_allocation_review.json',dict(records=rows,pending=pending,source_sha256=digest(__file__),
        never_waive_separate_positive_distribution=True,holdout_accessed=True))
    print('Documented zero additional allocations',len(rows),'unresolved',len(pending),flush=True)


if __name__=='__main__':main()
