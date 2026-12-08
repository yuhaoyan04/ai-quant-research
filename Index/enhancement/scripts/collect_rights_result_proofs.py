"""Retrieve same-day allocation result notices, usable for next-session data validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from urllib.request import Request,build_opener,ProxyHandler

import pandas as pd

from index_build.sources import digest
from index_build.history_terms import documented_share_base
from index_paths import WORKSPACE
from collect_full_history_evidence import capture,write,SOURCE


def collect(evidence,audit,output,lookback_days=2):
    if output.exists():raise ValueError('Use a new immutable issuer evidence directory')
    output.mkdir(parents=True)
    for name in ['queries','pdf','text']:(output/name).mkdir()
    cases=pd.read_csv(audit/'rights_formula_and_primary_proof.csv')
    cases=cases.loc[~cases.primary_confirmed]
    rights=pd.read_parquet(evidence/'rights_actual.parquet');rights['trade_date']=rights.EX_DIVIDEND_DATE.str[:10]
    rights['instrument_id']=rights.SECUCODE.str[-2:].str.lower()+'.'+rights.SECURITY_CODE
    cases=cases.merge(rights,on=['instrument_id','trade_date'],validate='one_to_one',suffixes=('','_raw'))
    parent=pd.read_csv(SOURCE/'action_audit.csv');frames=[];receipts=[]
    def one(row):
        code=row.instrument_id[3:];day=row.trade_date
        start=str((pd.Timestamp(day)-pd.Timedelta(days=lookback_days)).date())
        params=dict(sr=-1,page_size=100,page_index=1,ann_type='A',client_source='web',stock_list=code,begin_time=start,end_time=day)
        try:
            obj,_=capture(output/'queries'/f'{code}_{day}.json','https://np-anotice-stock.eastmoney.com/api/security/ann',params)
            if obj.get('success') not in [True,1]:raise ValueError('Notice query unsuccessful')
            notices=obj.get('data',{}).get('list',[])
            if obj.get('data',{}).get('total_hits',0)>100:raise ValueError('Notice query needs pagination')
            documents=[]
            for notice in notices:
                title=notice['title'];date=notice['notice_date'][:10]
                if not start<=date<=day or not any(x in title for x in ['配股','配售']):continue
                if not any(x in title for x in ['结果','股份变动','上市','说明书摘要','发行公告']):continue
                if '取消' in title:continue
                article=notice['art_code'];url=f'https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf'
                body=build_opener(ProxyHandler({})).open(Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=20).read()
                if not body.startswith(b'%PDF'):raise ValueError('Issuer source is not a PDF')
                pdf=output/'pdf'/f'{article}.pdf';pdf.write_bytes(body)
                text=output/'text'/f'{article}.txt'
                subprocess.run(['pdftotext','-layout',str(pdf),str(text)],check=True,capture_output=True)
                raw=text.read_text();compact=re.sub(r'[\s,，]','',raw)
                if code not in compact:continue
                documents.append((notice,raw,compact,pdf,text,url))
            for notice,raw,compact,pdf,text,url in documents:
                if not any(x in notice['title'] for x in ['结果','股份变动','上市']):continue
                date=notice['notice_date'][:10];article=notice['art_code']
                numbers=[code,str(int(row.ISSUE_NUM)),f'{row.ISSUE_PRICE:g}']
                base_proof=documented_share_base(raw,row.TOTAL_SHARES_BEFORE)
                base_document=None
                if not base_proof:
                    for bn,br,bc,bp,bt,bu in documents:
                        if str(int(row.TOTAL_SHARES_BEFORE)) not in bc:continue
                        base_proof='published_total_in_separate_issuer_notice'
                        base_document=dict(article_code=bn['art_code'],notice_date=bn['notice_date'][:10],pdf_url=bu,
                            pdf_sha256=digest(bp),text_sha256=digest(bt),expected_share_base=int(row.TOTAL_SHARES_BEFORE))
                        break
                if not base_proof or not all(value in compact for value in numbers):continue
                target=parent.loc[parent.instrument_id.eq(row.instrument_id)&parent.trade_date.eq(day)].iloc[0]
                proof=dict(security_id=target.security_id,instrument_id=row.instrument_id,trade_date=day,
                    previous_close=target.previous_close,old_pre_close=target.pre_close,new_pre_close=target.pre_close,
                    old_pct_chg=None,new_pct_chg=None,kind='actual_rights_primary_document',rights_actual_ratio=row.actual_ratio,
                    rights_nominal_entitlement=row.nominal_entitlement,rights_price=row.ISSUE_PRICE,
                    expected_reference=row.expected_reference,notice_date=date,pdf_url=url,pdf_sha256=digest(pdf),
                    article_code=article,text_sha256=digest(text),terms_found=';'.join(numbers)+';'+base_proof,
                    share_base_support_json=json.dumps(base_document,ensure_ascii=False) if base_document else None,
                    validation_availability='same-date notice allowed for next-session feature availability; no pre-open entitlement claim')
                # pct_chg stays native. It is supplied from the bounded history, not inferred from the event.
                rawpct=pd.read_parquet(SOURCE/'history.parquet',columns=['pct_chg'],filters=[
                    ('instrument_id','=',row.instrument_id),('trade_date','=',pd.Timestamp(day)),('canonical_security_day','=',True)])
                if len(rawpct)!=1:raise ValueError('Ambiguous native event key')
                proof['old_pct_chg']=proof['new_pct_chg']=rawpct.pct_chg.item()
                return proof,dict(instrument_id=row.instrument_id,trade_date=day,status='PRIMARY_PROVED',article_code=article)
            return None,dict(instrument_id=row.instrument_id,trade_date=day,status='UNPROVED_NO_MATCHING_TEXT')
        except Exception as exc:return None,dict(instrument_id=row.instrument_id,trade_date=day,status='FAILED',error=type(exc).__name__+': '+str(exc)[:200])
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(proof,receipt) in enumerate(pool.map(one,cases.itertuples(index=False))):
            receipts.append(receipt)
            if proof:frames.append(proof)
            if i%10==0:print('Same-day rights result check',i+1,'/',len(cases),flush=True)
    pd.DataFrame(receipts).to_csv(output/'receipts.csv',index=False)
    if frames:
        pd.DataFrame(frames).to_parquet(output/'additional_reference_repairs.parquet',index=False)
        pd.DataFrame(frames).to_csv(output/'additional_reference_repairs.csv',index=False)
    write(output/'manifest.json',dict(scope='same_day_primary_rights_result_proofs',planned=len(cases),proved=len(frames),
        holdout_accessed=False,new_fits=0,new_backtests=0,lookback_days=lookback_days,source_code_sha256=digest(Path(__file__)),
        files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Additional primary-proved rights events:',len(frames),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['evidence','audit','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--lookback-days',type=int,default=2)
    a=p.parse_args();collect(a.evidence,a.audit,a.output,a.lookback_days)
