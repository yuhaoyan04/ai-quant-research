"""Additional complete issuer terms discovered by independent calendar comparison."""
import json,re
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from review_actual_cash_v56 import contains_date
P=ROOT/'data/processed/a_share_final_holdout_v66'
CASES=[
 ('sz.003001','2025-07-04','2025-07-07','.2816137','.3994521','AN202506291699769993','每10股派2.816137元','每10股转增3.994521股'),
 ('sz.301039','2026-07-03','2026-07-06','.35','0','AN202606261824771860','每10股合并派发现金红利人民币3.5元',None),
 ('sz.301308','2026-06-01','2026-06-02','.9907442','0','AN202605261822886210','每10股派9.907442元人民币现金',None),
]


def main():
    folder=P/'sources/actual_notices';rows=[]
    for code,record,ex,cash,stock,article,clause,stock_clause in CASES:
        query=json.loads((folder/'queries'/f'{code[3:]}_{ex}.json').read_text());n=next(r for r in query['notices'] if r['article_code']==article)
        pdf=folder/'pdf'/f'{article}.pdf';text=folder/'text'/f'{article}.txt';meta=json.loads(pdf.with_suffix('.json').read_text())
        assert meta['ok'] and digest(pdf)==meta['sha256'] and n['notice_date']<record<ex
        raw=text.read_text();s=re.sub(r'\s+','',raw);assert clause in s and contains_date(raw,record) and contains_date(raw,ex)
        extra={}
        if stock_clause:
            assert stock_clause in s and '本次所转的无限售条件流通股的起始交易日为2025年7月7日' in s
            assert '本次所转股于2025年7月7日直接记入股东证券账户' in s
            extra=dict(stock_listing_date=ex,stock_credit_date=ex)
        rows.append(dict(code=code,record_date=record,ex_date=ex,pay_date=ex,cash_per_share=cash,stock_per_share=stock,
            notice_date=n['notice_date'],pdf_path=str(pdf.relative_to(ROOT)),pdf_sha256=digest(pdf),text_path=str(text.relative_to(ROOT)),
            text_sha256=digest(text),actual_clause=clause,stock_clause=stock_clause,**extra))
    freeze_plan(P/'sources/actual_distribution_reviews_extra.json',dict(records=rows,source_sha256=digest(__file__),holdout_accessed=True))
    print('Three additional actual cash/share schedules verified',flush=True)


if __name__=='__main__':main()
