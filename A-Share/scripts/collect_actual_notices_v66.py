"""Free primary implementation PDFs for all self-consistent unconfirmed links.

Only announcements strictly preceding the historical event are retained. No
prices, models, or held-out outcomes are requested from the announcement API.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import threading
import time
import numpy as np
import pandas as pd
import requests
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

DATA=ROOT/"data/processed/a_share_audited_research_v49"
P=ROOT/"data/processed/a_share_final_holdout_v66/sources/actual_notices"
API="https://np-anotice-stock.eastmoney.com/api/security/ann"
LOCK=threading.Lock()
LAST=[0.]
LOCAL=threading.local()


def frozen_corpus():
    release=P/'release.json'
    if not release.exists():
        return False
    for name,sha in json.loads(release.read_text())['files'].items():
        assert digest(ROOT/name)==sha,name
    print('Frozen primary-document corpus verified; choose a new version to collect or change evidence',flush=True)
    return True


def get(url,**kwargs):
    error=None
    for attempt in range(5):
        try:
            with LOCK:
                pause=max(0,LAST[0]+.20-time.monotonic())
                time.sleep(pause)
                LAST[0]=time.monotonic()
            if not hasattr(LOCAL,"session"):
                LOCAL.session=requests.Session()
                LOCAL.session.trust_env=False
            r=LOCAL.session.get(url,timeout=30,**kwargs)
            r.raise_for_status()
            return r
        except Exception as exc:
            error=repr(exc)
            time.sleep(min(6,attempt+1))
    raise RuntimeError(error)


def query(task):
    sid,code,day=task
    path=P/"queries"/f"{code}_{day}.json"
    if path.exists():
        old=json.loads(path.read_text())
        if old.get("ok") and old.get("filter_revision")==2:
            return old
    try:
        date=pd.Timestamp(day)
        params=dict(sr=-1,page_size=100,page_index=1,ann_type="A",client_source="web",f_node=0,s_node=0,stock_list=code,begin_time=str((date-pd.Timedelta(days=60)).date()),end_time=str((date-pd.Timedelta(days=1)).date()))
        result=[]
        all_notices=[]
        for page in range(1,6):
            params["page_index"]=page
            obj=get(API,params=params).json()
            assert obj.get("success")==1 or obj.get("success") is True,obj
            rows=obj.get("data",{}).get("list",[])
            for r in rows:
                notice=str(r["notice_date"])[:10]
                if not params["begin_time"]<=notice<day or notice>="2026-11-26":
                    continue
                title=r["title"]
                info=dict(article_code=r["art_code"],title=title,notice_date=notice,codes=r.get("codes",[]))
                all_notices.append(info)
                ordinary=("实施" in title and any(t in title for t in ["权益分派","权益分配","利润分配","分红","派息","转增","送股"])) or "权益分派公告" in title
                rights="配股" in title and any(t in title for t in ["发行","股份变动","上市","除权"])
                reform="股权分置改革" in title and any(t in title for t in ["实施","方案"])
                reorganization=any(t in title for t in ["重整","出资人"]) and any(t in title for t in ["转增","除权","资本公积","股价"])
                if ordinary or rights or reform or reorganization or "差异化" in title or "差异分红" in title:
                    result.append(info)
            if len(rows)<100:
                break
        out=dict(ok=True,security_id=sid,code=code,trade_date=day,api=API,params=params,notices=result,all_announcements=all_notices,filter_revision=2)
    except Exception as exc:
        out=dict(ok=False,security_id=sid,code=code,trade_date=day,error=repr(exc),notices=[])
    write_json(path,out)
    return out


def download(task):
    article,notice=task
    path=P/"pdf"/f"{article}.pdf"
    receipt=path.with_suffix(".json")
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old.get("ok") and path.exists() and digest(path)==old["sha256"]:
            return old
    url=f"https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf"
    try:
        r=get(url)
        assert r.content.startswith(b"%PDF"),"Not a PDF"
        path.write_bytes(r.content)
        textpath=P/"text"/f"{article}.txt"
        subprocess.run(["pdftotext","-layout",str(path),str(textpath)],check=True,capture_output=True)
        assert len(textpath.read_text().strip())>50,"PDF text unavailable; retain for OCR fallback"
        out=dict(ok=True,article_code=article,url=url,sha256=digest(path),text_sha256=digest(textpath),notice_date=notice)
    except Exception as exc:
        out=dict(ok=False,article_code=article,url=url,error=repr(exc))
    write_json(receipt,out)
    return out


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--tasks');a=p.parse_args()
    q=pd.read_csv(a.tasks or ROOT/'data/processed/a_share_final_holdout_v66/entitlements_working/calendar_review_queue.csv')
    if not a.tasks:q=q.loc[q.reason.str.contains('restructur|conflict|multi_leg|payment date')]
    if 'code' not in q:q=q.rename(columns={'instrument_id':'code','trade_date':'ex_date'})
    tasks=sorted({(r.code,r.code[3:],r.ex_date) for r in q.itertuples()})
    for sub in ['queries','pdf','text']:(P/sub).mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        queries=list(pool.map(query,tasks))
    notices={r['article_code']:r['notice_date'] for q in queries for r in q.get('notices',[])
        if any(c.get('stock_code')==q['code'] for c in r.get('codes',[]))}
    with ThreadPoolExecutor(max_workers=4) as pool:downloads=list(pool.map(download,sorted(notices.items())))
    write_json(P/'collection.json',dict(queries=len(queries),successful=sum(q.get('ok',False) for q in queries),
        documents=len(notices),downloaded=sum(r.get('ok',False) for r in downloads),source_sha256=digest(__file__),holdout_accessed=True))
    print('Primary actual notices',len(queries),len(notices),flush=True)

if __name__=='__main__':main()
