"""Free whole-market rights universe plus exact issuer/Sina schedule checks."""
import hashlib,json,subprocess
from pathlib import Path
import requests,pandas as pd
from akshare.stock.stock_dividend_cninfo import _get_file_content_ths
from py_mini_racer import MiniRacer
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.rights_subscriptions import RightsIssue
from decimal import Decimal
from datetime import date
from fit_rich_factor_study import write_json
from io import StringIO
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    dest=P/'rights';dest.mkdir(exist_ok=True)
    universe=json.loads((P/'sources/rights_market.json').read_text())['result']
    assert universe['pages']==1 and len(universe['data'])==universe['count']
    js=MiniRacer();js.eval(_get_file_content_ths('cninfo.js'));rows=[];sources={}
    for r in universe['data']:
        code=r['SECURITY_CODE'];sid=('sh.' if code.startswith('6') else 'sz.')+code
        cn=dest/f'{sid}_cninfo.json';sina=dest/f'{sid}_sina.json'
        if not cn.exists():
            url='https://webapi.cninfo.com.cn/api/stock/p_stock2232'
            x=requests.post(url,params=dict(scode=code,sdate='2025-01-01',edate='2026-11-25'),
                headers={'Accept-Enckey':js.call('getResCode1'),'Referer':'https://webapi.cninfo.com.cn/'},timeout=30)
            x.raise_for_status();o=x.json();assert o.get('resultcode')==200;write_json(cn,o)
        obj=json.loads(cn.read_text());raw=[v for v in obj['records'] if str(v.get('F011D',''))[:10]==r['EQUITY_RECORD_DATE'][:10]]
        assert len(raw)==1
        v=raw[0];q=Decimal(str(v['F004N']))/10;price=Decimal(str(v['F005N']))
        assert q==Decimal(str(r['PLACING_RATIO']))/10 and price==Decimal(str(r['ISSUE_PRICE']))
        if not sina.exists():
            u=f'https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/{code}.phtml'
            x=requests.get(u,timeout=30);x.raise_for_status();x.encoding='gb18030'
            tables=pd.read_html(StringIO(x.text),attrs={'id':'sharebonus_2'});matches=[]
            for values in tables[0].itertuples(index=False,name=None):
                if len(values)>=9 and str(values[5])[:10]==r['EQUITY_RECORD_DATE'][:10]:matches.append(list(map(str,values[:9])))
            assert len(matches)==1;write_json(sina,dict(url=u,response_sha256=hashlib.sha256(x.content).hexdigest(),record=matches[0]))
        sr=json.loads(sina.read_text())['record'];ds=lambda x:str(x)[:10]
        assert [ds(sr[i]) for i in [4,5,6,7,8]]==[r[k][:10] for k in ['EX_DIVIDEND_DATE','EQUITY_RECORD_DATE','PAY_START_DATE','PAY_END_DATE','LISTING_DATE']]
        assert Decimal(sr[1])/10==q and Decimal(sr[2])==price
        # Stock registration/issuer fund-arrival is not inferred; shares remain
        # locked through the explicit listing date in the existing ledger.
        row=dict(event_id=f"{sid}:{r['EQUITY_RECORD_DATE'][:10]}:rights",security_id=sid,code=sid,
            record_date=r['EQUITY_RECORD_DATE'][:10],payment_session=r['PAY_END_DATE'][:10],payment_deadline=r['PAY_END_DATE'][:10],
            payment_start=r['PAY_START_DATE'][:10],ex_date=r['EX_DIVIDEND_DATE'][:10],listing_date=r['LISTING_DATE'][:10],
            notice_date=r['FIRST_NOTICE_DATE'][:10],actual_quota_per_share=str(q),subscription_price=str(price),subscription_unit=1,
            evidence=str(cn.relative_to(ROOT))+';'+str(sina.relative_to(ROOT)))
        RightsIssue(row['event_id'],sid,date.fromisoformat(row['record_date']),date.fromisoformat(row['payment_session']),
            date.fromisoformat(row['payment_deadline']),date.fromisoformat(row['ex_date']),date.fromisoformat(row['listing_date']),q,price,row['evidence'])
        rows.append(row);sources[str(cn.relative_to(ROOT))]=digest(cn);sources[str(sina.relative_to(ROOT))]=digest(sina)
    pd.DataFrame(rows).to_parquet(dest/'rights_working.parquet',index=False)
    freeze_plan(dest/'manifest.json',dict(rows=len(rows),table_sha256=digest(dest/'rights_working.parquet'),source_files=sources,
        source_sha256=digest(__file__),universe_sha256=digest(P/'sources/rights_market.json'),holdout_accessed=True,
        issuer_fund_arrival_not_share_credit=True,actual_offered_quota_not_aggregate_issue_ratio=True))
    print('Actual offered rights and dates checked',len(rows),flush=True)


if __name__=='__main__':main()
