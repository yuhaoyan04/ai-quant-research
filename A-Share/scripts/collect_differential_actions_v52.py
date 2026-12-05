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
P=ROOT/"data/processed/a_share_actions_v52"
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
                if not params["begin_time"]<=notice<day or notice>="2025-01-01":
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


def run():
    if frozen_corpus():
        return
    for folder in ["queries","pdf","text"]:
        (P/folder).mkdir(parents=True,exist_ok=True)
    flags=pd.read_parquet(DATA/"history.parquet",columns=["security_id","trade_date","return_reference_consistent"])
    audit=pd.read_csv(DATA/"action_audit.csv")
    audit.trade_date=pd.to_datetime(audit.trade_date)
    # A security's first observed record has no prior close and is not an
    # unexplained corporate-action connection. Do not query IPO dates as actions.
    audit=audit.loc[audit.action_evidence.eq("unconfirmed_break")&audit.reference_ratio.notna()]
    f=audit.merge(flags,on=["security_id","trade_date"],validate="one_to_one")
    f=f.loc[f.return_reference_consistent.fillna(False).astype(bool)].copy()
    assert len(f)==842
    f.to_parquet(P/"targets.parquet",index=False)
    tasks=[(r.security_id,r.instrument_id.split(".")[1],str(r.trade_date.date())) for r in f.itertuples(index=False)]
    queries=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,out in enumerate(pool.map(query,tasks)):
            queries.append(out)
            if i%50==0:
                print("Primary action query",i,len(tasks),flush=True)
    notices={r["article_code"]:r["notice_date"] for q in queries for r in q["notices"]}
    pdf=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,out in enumerate(pool.map(download,sorted(notices.items()))):
            pdf.append(out)
            if i%50==0:
                print("Primary action PDF",i,len(notices),flush=True)
    write_json(P/"collection.json",dict(targets=len(tasks),query_success=sum(q["ok"] for q in queries),notices=len(notices),pdf_success=sum(q["ok"] for q in pdf),holdout_accessed=False,source_sha256=digest(__file__),query_files={str(x.relative_to(P)):digest(x) for x in (P/"queries").glob("*.json")}))
    print("Primary action collection finished",len(notices),sum(q["ok"] for q in pdf),flush=True)


if __name__=="__main__":
    run()
