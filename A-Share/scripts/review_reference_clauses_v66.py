"""Explicit published equations, with dated independent calendars for PDF layouts."""
import json,re
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.differential_actions import compact
from review_actual_cash_v56 import contains_date
P=ROOT/'data/processed/a_share_final_holdout_v66'
# Values below are printed in issuer equations, never solved from price gaps.
CASES=[
 ('sh.689009','2025-06-13','AN202506061685954977',1.116,0,'前收盘价格-1.116'),
 ('sz.000333','2026-06-29','AN202606221823745067',3.7221885,0,'股权登记日收盘价-3.7221885'),
 ('sz.002352','2026-09-17','AN202609081829136568',.4736483,0,'股权登记日收盘价-人民币0.4736483'),
 ('sz.002947','2026-04-29','AN202604221821456343',.4828778,0,'股权登记日收盘价-0.4828778'),
 ('sz.300695','2025-06-06','AN202505281680710260',.2061090,.4416623,'股权登记日收盘价-0.2061090元/股）/(1+0.4416623'),
 ('sz.300970','2026-06-09','AN202606011823132966',.4904305,.2942583,'收盘价-0.4904305）/（1+0.2942583'),
 ('sz.300980','2026-09-30','AN202609221829760120',0,.3901769,'股权登记日收盘价/（1+0.3901769'),
 ('sz.300996','2025-05-16','AN202505071669062938',.1485927,.3962473,'收盘价‒0.1485927元）÷（1+0.3962473'),
 ('sz.301012','2025-05-23','AN202505151673368767',.1402018,.3949347,'股票收盘价-0.1402018）÷（1+0.3949347'),
 ('sz.301039','2026-07-06','AN202606261824771860',.35,0,'每10股合并派发现金红利人民币3.5元'),
 ('sz.301099','2025-08-12','AN202508051722009500',.2847580,.2847579,'股权登记日收盘价-0.2847580元/股）（保留七位小数不四舍五入）÷（1+0.2847579'),
 ('sz.301109','2026-05-11','AN202604291821756612',.6373686,0,'股权登记日收盘价-0.6373686元/股'),
 ('sz.301308','2026-06-02','AN202605261822886210',.9907442,0,'每10股派9.907442元人民币现金'),
]


def main():
    source=P/'sources/actual_notices';audit=pd.read_parquet(P/'daily_r1/action_audit.parquet');rows=[]
    nominal=pd.read_parquet(P/'sources/actions/implemented_actions.parquet')
    for code,ex,article,cash,stock,clause in CASES:
        q=json.loads((source/'queries'/f'{code[3:]}_{ex}.json').read_text())
        notice=next(r for r in q['notices'] if r['article_code']==article)
        pdf=source/'pdf'/f'{article}.pdf';text=source/'text'/f'{article}.txt';meta=json.loads(pdf.with_suffix('.json').read_text())
        assert meta['ok'] and digest(pdf)==meta['sha256'] and notice['notice_date']<ex
        raw=text.read_text();s=compact(raw);assert clause in s,(code,'equation missing',clause)
        cn=P/'sources/calendars/cninfo'/f'{code}.json';co=json.loads(cn.read_text())
        c=[r for r in co['records'] if r.get('F020D')==ex];assert c
        records={r['F018D'] for r in c};assert len(records)==1
        record=records.pop();assert notice['notice_date']<record<ex and contains_date(raw,record)
        ne=nominal.loc[nominal.instrument_id.eq(code)&nominal.EX_DIVIDEND_DATE.str.startswith(ex)]
        assert len(ne)>0 and all(str(r)[:10]==record for r in ne.EQUITY_RECORD_DATE)
        a=audit.loc[audit.instrument_id.eq(code)&audit.trade_date.eq(ex)];assert len(a)==1
        ref=(a.previous_close.iloc[0]-cash)/(1+stock)
        assert abs(ref-a.pre_close.iloc[0])<=.010001+2e-6*abs(a.previous_close.iloc[0]),(code,'reference equation mismatch')
        rows.append(dict(instrument_id=code,security_id=a.security_id.iloc[0],effective_date=ex,notice_date=notice['notice_date'],
            cash=cash,bonus=stock,reserve=0.,rights=0.,rights_price=0.,snippet=clause,expected_reference=float(ref),
            pdf_path=str(pdf.relative_to(ROOT)),pdf_sha256=digest(pdf),text_path=str(text.relative_to(ROOT)),text_sha256=digest(text),
            calendar_source=str(cn.relative_to(ROOT)),calendar_sha256=digest(cn),record_date=record,
            date_basis='issuer notice plus matching dated CNINFO and Eastmoney calendars; printed record date confirmed',
            availability='strictly before record and EX; no future price input'))
    freeze_plan(P/'sources/reviewed_reference_clauses.json',dict(records=rows,source_sha256=digest(__file__),holdout_accessed=True))
    print('Thirteen explicit equation/calendar certificates accepted',flush=True)


if __name__=='__main__':main()
