"""Separate displayed announcement dates from the public feed's entry time.

Some rights results bear Monday's nominal date but entered the public feed on
Sunday evening. Preserve both fields; never infer availability from article IDs.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import pandas as pd
from collect_differential_actions_v52 import P,API,get,download,frozen_corpus
from fit_rich_factor_study import write_json
from quant_research.research_review import digest


def is_action(title):
    return (
        "实施" in title and any(s in title for s in ["权益分派","利润分配","分红","派息","转增","送股"])
        or "配股" in title and any(s in title for s in ["发行","股份变动","上市","除权"])
        or "股权分置改革" in title and any(s in title for s in ["实施","方案"])
        or any(s in title for s in ["重整","出资人"]) and any(s in title for s in ["转增","除权","资本公积","股价"])
        or "差异化" in title or "差异分红" in title
    )


def one(path):
    original=json.loads(path.read_text())
    day=original["trade_date"]
    cache=P/"event_day"/path.name
    if cache.exists() and json.loads(cache.read_text()).get("ok"):
        return json.loads(cache.read_text())
    params=dict(sr=-1,page_size=100,page_index=1,ann_type="A",client_source="web",f_node=0,s_node=0,stock_list=original["code"],begin_time=day,end_time=day)
    try:
        response=get(API,params=params).json()
        assert response.get("success") is True or response.get("success")==1
        notices=[]
        late=[]
        for r in (response.get("data") or {}).get("list",[]):
            if str(r["notice_date"])[:10]!=day or not is_action(r["title"]):
                continue
            entry=str(r.get("eiTime") or r.get("display_time") or "")
            timestamp=pd.to_datetime(entry[:19],errors="coerce")
            info=dict(article_code=r["art_code"],title=r["title"],nominal_notice_date=day,published_at=entry,availability_basis="Public feed eiTime; preserved as an explicit availability proxy",codes=r.get("codes",[]))
            if pd.notna(timestamp) and timestamp<pd.Timestamp(day)+pd.Timedelta(hours=9,minutes=15) and timestamp.strftime("%H:%M:%S")!="00:00:00":
                info["notice_date"]=str(timestamp.date())
                notices.append(info)
            else:
                late.append(info)
        out=dict(ok=True,code=original["code"],trade_date=day,params=params,notices=notices,verification_only=late)
        by_id={r["article_code"]:r for r in original["notices"]}
        by_id.update({r["article_code"]:r for r in notices})
        original["notices"]=list(by_id.values())
        original["event_day_checked"]=True
        write_json(path,original)
    except Exception as exc:
        out=dict(ok=False,code=original["code"],trade_date=day,error=repr(exc),notices=[])
    write_json(cache,out)
    return out


def run():
    if frozen_corpus():
        return
    (P/"event_day").mkdir(exist_ok=True)
    paths=sorted((P/"queries").glob("*.json"))
    results=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,out in enumerate(pool.map(one,paths)):
            results.append(out)
            if i%100==0:
                print("Event-day entry-time checks",i,len(paths),flush=True)
    needed={r["article_code"]:r["notice_date"] for out in results for r in out["notices"]}
    with ThreadPoolExecutor(max_workers=6) as pool:
        documents=list(pool.map(download,sorted(needed.items())))
    write_json(P/"event_day_manifest.json",dict(queries=len(paths),success=sum(r["ok"] for r in results),preopen_documents=len(needed),download_success=sum(r["ok"] for r in documents),holdout_accessed=False,source_sha256=digest(__file__)))
    print("Prior-night/preopen documents added",len(needed),flush=True)


if __name__=="__main__":
    run()
