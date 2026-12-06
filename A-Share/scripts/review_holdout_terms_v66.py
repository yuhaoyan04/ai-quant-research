"""Five primary implementation clauses resolve vendor component conflicts."""
import json,re
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from review_actual_cash_v56 import contains_date
P=ROOT/'data/processed/a_share_final_holdout_v66'
CASES=[
    ('sh.600803','2025-07-21','2025-07-22','1.03','AN202507151709372546','A股每股现金红利1.03元'),
    ('sh.600989','2025-05-12','2025-05-13','.4598','AN202505061668387199','中小股东每股派发现金红利0.4598元'),
    ('sh.601966','2025-07-09','2025-07-10','.084','AN202507021701638472','A股每股现金红利0.084元'),
    ('sh.603259','2025-05-20','2025-05-21','1.33169','AN202505141672758204','A股每股现金红利1.33169元'),
    ('sz.002709','2026-04-28','2026-04-29','.3','AN202604211821389221','向全体股东每10股派3.000000元人民币现金'),
]


def main():
    source=P/'sources/actual_notices';rows=[]
    for code,record,ex,cash,article,clause in CASES:
        query=json.loads((source/'queries'/f'{code[3:]}_{ex}.json').read_text())
        notice=next(r for r in query['notices'] if r['article_code']==article)
        assert notice['notice_date']<record<ex and any(c.get('stock_code')==code[3:] for c in notice['codes'])
        pdf=source/'pdf'/f'{article}.pdf';text=source/'text'/f'{article}.txt'
        receipt=json.loads(pdf.with_suffix('.json').read_text());assert receipt['ok'] and digest(pdf)==receipt['sha256']
        raw=text.read_text();compact=re.sub(r'\s+','',raw)
        assert clause in compact and contains_date(raw,record) and contains_date(raw,ex)
        rows.append(dict(code=code,record_date=record,ex_date=ex,pay_date=ex,cash_per_share=cash,stock_per_share='0',
            notice_date=notice['notice_date'],pdf_path=str(pdf.relative_to(ROOT)),text_path=str(text.relative_to(ROOT)),
            pdf_sha256=digest(pdf),text_sha256=digest(text),actual_clause=clause,
            authority='actual ordinary public shareholder cash; not virtual reference dividend'))
    freeze_plan(P/'sources/actual_distribution_reviews.json',dict(records=rows,source_sha256=digest(__file__),holdout_accessed=True))
    print('Five actual distribution conflicts resolved from issuer implementation PDFs',flush=True)


if __name__=='__main__':main()
