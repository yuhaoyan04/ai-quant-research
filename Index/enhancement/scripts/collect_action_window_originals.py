"""Capture company-action originals in explicit event windows, including year ends."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from urllib.request import Request,urlopen
import pandas as pd
from collect_full_history_evidence import capture,write
from index_build.bounded_json import authorized_quality_historical_rows, bounded_historical_rows
from index_build.sources import digest


def run(cases,authorization,output,include_distributions=False,followup_until=None,include_corrections=False,include_reforms=False):
    if output.exists():raise ValueError('Use fresh bounded company-action archive')
    f=pd.read_csv(cases);permission=json.loads(authorization.read_text())
    if f.duplicated(['instrument_id','trade_date']).any():raise ValueError('Duplicate event query keys')
    start=(pd.to_datetime(f.trade_date).min()-pd.Timedelta(days=35)).strftime('%Y-%m-%d');end=followup_until or f.trade_date.max()
    if end<f.trade_date.max():raise ValueError('Follow-up end precedes an event')
    if start<'2025-01-01':
        bounded_historical_rows('{"rows":[]}',['rows'],start,min(end,'2024-12-31'))
    if end>='2025-01-01':
        authorized_quality_historical_rows('{"rows":[]}',['rows'],max(start,'2025-01-01'),end,permission)
    output.mkdir(parents=True)
    for name in ['queries','pdf','text']:(output/name).mkdir()
    write(output/'plan.json',dict(cases=f[['instrument_id','trade_date']].to_dict('records'),
        lookback_calendar_days=35,authorization_sha256=digest(authorization),case_inventory_sha256=digest(cases),
        include_distributions=include_distributions,followup_until=followup_until,include_corrections=include_corrections,
        include_reform_implementation=include_reforms,
        source_code_sha256=digest(Path(__file__)),company_action_metadata_only=True,strategy_test_state='SEALED'))
    notices=[];queries=[]
    for target in f.itertuples(index=False):
        code=target.instrument_id[3:];start=(pd.Timestamp(target.trade_date)-pd.Timedelta(days=35)).strftime('%Y-%m-%d')
        query_end=followup_until or target.trade_date
        records=[];seen=set();total=None
        try:
            for page in range(1,26):
                params=dict(sr=-1,page_size=100,page_index=page,ann_type='A',client_source='web',stock_list=code,begin_time=start,end_time=query_end)
                data,receipt=capture(output/'queries'/f'{code}_{target.trade_date}_{page}.json','https://np-anotice-stock.eastmoney.com/api/security/ann',params)
                if data.get('success') not in [True,1]:raise ValueError('Issuer query failed')
                result=data.get('data',{});items=result.get('list',[]);count=int(result.get('total_hits',0))
                if total is not None and total!=count:raise ValueError('Unstable query total')
                total=count
                for n in items:
                    if n['art_code'] in seen:raise ValueError('Duplicate source article')
                    seen.add(n['art_code']);day=n['notice_date'][:10]
                    if not start<=day<=query_end:raise ValueError('Out-of-window company notice')
                    terms=['重整','转增','复牌','资本公积','配股','新增股份上市']
                    if include_distributions:terms+=['权益分派实施','权益分配实施','利润分配实施','分红派息实施','特别分红实施','分红派息公告','股息公告']
                    if include_corrections:terms+=['更正公告']
                    reform=include_reforms and '股权分置改革' in n['title'] and '实施' in n['title']
                    if not reform and not any(k in n['title'] for k in terms):continue
                    if code not in {str(c['stock_code']) for c in n.get('codes',[])}:raise ValueError('Issuer identity mismatch')
                    records.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,article_code=n['art_code'],title=n['title'],notice_date=day,
                        post_event_factual_followup=day>target.trade_date,query_end=query_end,query_sha256=receipt['sha256']))
                if len(seen)>=total:break
                if not items:raise ValueError('Truncated bounded query')
            if len(seen)!=total:raise ValueError('Source pagination incomplete')
            notices.extend(records);queries.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,status='CAPTURED',total_announcements=total,selected=len(records)))
        except Exception as e:queries.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,status='FAILED',error=type(e).__name__+': '+str(e)[:250]))
    n=pd.DataFrame(notices);n.to_csv(output/'notices.csv',index=False);pd.DataFrame(queries).to_csv(output/'query_receipts.csv',index=False)
    def one(article):
        url=f'https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf'
        try:
            body=urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=30).read()
            if not body.startswith(b'%PDF'):raise ValueError('Attachment is not PDF')
            pdf=output/'pdf'/f'{article}.pdf';text=output/'text'/f'{article}.txt';pdf.write_bytes(body)
            subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True,capture_output=True)
            return dict(article_code=article,status='CAPTURED',document_url=url,document_sha256=digest(pdf),text_sha256=digest(text))
        except Exception as e:return dict(article_code=article,status='FAILED',error=type(e).__name__+': '+str(e)[:200])
    with ThreadPoolExecutor(max_workers=3) as pool:docs=list(pool.map(one,n.article_code.unique() if len(n) else []))
    pd.DataFrame(docs).to_csv(output/'document_receipts.csv',index=False)
    write(output/'summary.json',dict(scope='authorized_bounded_company_action_originals_only',query_statuses=pd.Series([q['status'] for q in queries],dtype=str).value_counts().to_dict(),
        documents=len(docs),document_statuses=pd.Series([d['status'] for d in docs],dtype=str).value_counts().to_dict(),
        factor_or_label_columns_decoded=0,stock_or_portfolio_returns_computed=0,new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Bounded corporate-action windows',len(queries),'queries;',len(docs),'originals',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['cases','authorization','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--include-distributions',action='store_true');p.add_argument('--followup-until')
    p.add_argument('--include-corrections',action='store_true')
    p.add_argument('--include-reforms',action='store_true')
    a=p.parse_args();run(a.cases,a.authorization,a.output,a.include_distributions,a.followup_until,a.include_corrections,a.include_reforms)
