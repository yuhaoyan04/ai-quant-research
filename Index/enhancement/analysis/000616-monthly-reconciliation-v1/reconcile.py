#!/usr/bin/env python3
"""Recompute the public 000616 November 2007 monthly/daily residual check."""
from __future__ import annotations
import argparse, copy, hashlib, json, re, sys
from datetime import date
from pathlib import Path

HEX64 = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_DATA = Path(__file__).with_name("reconciliation.json")
DEFAULT_SOURCE_ROOT = Path(__file__).resolve().parents[4] / "Index/enhancement/data/szse-000616-monthly-volume-review-20261209-v1"

class Invalid(ValueError): pass

def need(condition: bool, message: str) -> None:
    if not condition: raise Invalid(message)

def bounds(monthly: int, monthly_quantum: int, daily_sum: int, daily_quantum: int, n: int) -> list[int]:
    low = max(0, monthly - monthly_quantum - n * daily_quantum - daily_sum)
    high = max(0, monthly + monthly_quantum + n * daily_quantum - daily_sum)
    return [low, high]

def validate(d: dict, source_root: Path | None = None) -> dict:
    need(d.get("schema") == "monthly_daily_turnover_reconciliation/v1", "unsupported schema")
    month = d.get("month", "")
    need(bool(re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", month)), "invalid month")
    y, m = map(int, month.split("-"))
    target = date.fromisoformat(d["target_date"])
    need((target.year, target.month) == (y, m), "target date outside stated month")
    rows = d.get("daily_rows")
    need(isinstance(rows, list) and rows, "daily_rows must be a nonempty list")
    dates=[]
    for row in rows:
        dt=date.fromisoformat(row["date"])
        need((dt.year,dt.month)==(y,m), f"daily row outside month: {dt}")
        dates.append(row["date"])
        ex=row["exchange_display"]
        need(ex["volume_unit"]=="shares" and ex["amount_unit"]=="CNY", f"bad exchange units on {dt}")
        need(ex["volume"] >= 0 and ex["amount"] >= 0, f"negative exchange display on {dt}")
        need(ex["volume_quantum"] > 0 and ex["amount_quantum"] > 0, f"missing precision on {dt}")
        for src in [ex["source"],row["sina_projection"]["source"]]:
            need(HEX64.fullmatch(src.get("sha256", "")) is not None, f"invalid SHA-256 on {dt}")
        sina=row["sina_projection"]
        need(sina["volume_unit"]=="shares" and sina["amount_unit"]=="CNY",f"bad Sina units on {dt}")
        need((sina["volume"] is None or sina["volume"]>=0) and (sina["amount"] is None or sina["amount"]>=0),f"negative Sina value on {dt}")
        need(HEX64.fullmatch(sina.get("projection_artifact_sha256", "")) is not None,f"invalid projection artifact hash on {dt}")
    need(len(set(dates))==len(dates), "duplicate daily date")
    need(dates==sorted(dates), "daily rows must be sorted")
    import calendar
    expected_weekdays=[date(y,m,day).isoformat() for day in range(1,calendar.monthrange(y,m)[1]+1) if date(y,m,day).weekday()<5]
    need(dates==expected_weekdays, "daily archive rows do not span the expected November weekday session set")
    target_rows=[r for r in rows if r["date"]==d["target_date"]]
    need(len(target_rows)==1, "target date must occur exactly once")
    others=[r for r in rows if r["date"]!=d["target_date"]]
    need(len(rows)==22 and len(others)==21, "unexpected November report-day scope")
    nonvol=sum(r["exchange_display"]["volume"] for r in others)
    nonamt=sum(r["exchange_display"]["amount"] for r in others)
    md=d["monthly_display"]
    need(md["volume_unit"]=="shares" and md["amount_unit"]=="CNY", "bad monthly units")
    need(md["volume_quantum"]==10000 and md["amount_quantum"]==100, "unexpected monthly precision")
    bv=bounds(md["volume"],md["volume_quantum"],nonvol,100,len(others))
    ba=bounds(md["amount"],md["amount_quantum"],nonamt,100,len(others))
    a=d["assertions"]
    checks={
      "daily_rows_in_month":len(rows),"non_target_rows":len(others),
      "official_non_target_volume_display_sum":nonvol,
      "official_non_target_amount_display_sum":nonamt,
      "target_conservative_volume_bound":bv,
      "target_conservative_amount_bound":ba,
    }
    for k,v in checks.items(): need(a.get(k)==v,f"check mismatch {k}: expected {v}, found {a.get(k)}")
    t=target_rows[0]
    need(t["exchange_display"]["volume"]==0 and t["exchange_display"]["amount"]==0,"target archive printed fields changed")
    need(a.get("true_target_volume_status")=="unknown" and a.get("true_target_amount_status")=="unknown" and a.get("final_execution_status")=="unknown", "unknown status must remain explicit")
    sv=t["sina_projection"]["volume"]; sa=t["sina_projection"]["amount"]
    need(sv==a.get("sina_target_volume") and sa==a.get("sina_target_amount"), "Sina target values mismatch")
    compatible=sv is not None and sa is not None and sv<=bv[1] and sa<=ba[1]
    need(a.get("sina_claim_within_both_upper_bounds")==compatible, "vendor-bound compatibility check mismatch")
    # Verify archived source payloads when the original coordinator package is present.
    checked_sources=0
    if source_root is not None:
        for row in rows:
            src=row["exchange_display"]["source"]
            file=source_root/Path(src["url"].split("&txtBeginDate=")[0] if False else (row["date"]+".json"))
            need(file.is_file(),f"missing source daily archive {file}")
            need(hashlib.sha256(file.read_bytes()).hexdigest()==src["sha256"],f"source SHA mismatch {file.name}")
            payload=json.loads(file.read_text())
            need(len(payload)==1 and len(payload[0].get("data",[]))==1,"daily source must contain one row")
            raw=payload[0]["data"][0]
            # API reports volume in 10,000 shares and amount in 10,000 yuan, each to 0.01.
            v=int(round(float(raw["cjgs"].replace(",",""))*10000))
            am=int(round(float(raw["cjje"].replace(",",""))*10000))
            need(v==row["exchange_display"]["volume"] and am==row["exchange_display"]["amount"],f"source values mismatch {file.name}")
            checked_sources+=1
        for srcobj in [md["volume_source"],md["amount_source"],*d["scope_sources"]]:
            fn=srcobj.get("source_file")
            if fn:
                file=source_root/fn
                need(file.is_file(),f"missing source monthly/scope file {file}")
                need(hashlib.sha256(file.read_bytes()).hexdigest()==srcobj["sha256"],f"source SHA mismatch {fn}")
                checked_sources+=1
        comp=source_root/"comparison.json"
        if comp.is_file():
            expected=rows[0]["sina_projection"]["projection_artifact_sha256"]
            need(hashlib.sha256(comp.read_bytes()).hexdigest()==expected,"comparison projection SHA mismatch")
            compared=json.loads(comp.read_text())
            cm={r["date"]:r for r in compared}
            for row in rows:
                raw=cm[row["date"]]
                need(raw["sina_volume"]==row["sina_projection"]["volume"] and raw["sina_amount"]==row["sina_projection"]["amount"],f"projection row mismatch {row['date']}")
            checked_sources+=1
    return {"status":"PASS","monthly_volume_shares":md["volume"],"monthly_amount_cny":md["amount"],"non_target_daily_volume_sum_shares":nonvol,"non_target_daily_amount_sum_cny":nonamt,"target_volume_bound_shares":bv,"target_amount_bound_cny":ba,"sina_target_claim":{"volume_shares":sv,"amount_cny":sa,"within_bounds":compatible},"exact_target_volume":"unknown","exact_target_amount":"unknown","final_execution_status":"unknown","source_files_sha_verified":checked_sources}

def self_test(d:dict) -> None:
    validate(d)
    bad=copy.deepcopy(d); bad["daily_rows"][0]["date"]="2007-10-31"
    try: validate(bad)
    except Invalid: pass
    else: raise Invalid("self-test failed: out-of-month synthetic row was accepted")
    bad=copy.deepcopy(d); bad["daily_rows"][1]["date"]=bad["daily_rows"][0]["date"]
    try: validate(bad)
    except Invalid: pass
    else: raise Invalid("self-test failed: duplicate-date synthetic row was accepted")
    good=copy.deepcopy(d); a=good["assertions"]; a["sina_target_volume"]=a["target_conservative_volume_bound"][1]; a["sina_target_amount"]=a["target_conservative_amount_bound"][1]
    target=next(r for r in good["daily_rows"] if r["date"]==good["target_date"]); target["sina_projection"]["volume"]=a["sina_target_volume"]; target["sina_projection"]["amount"]=a["sina_target_amount"]; a["sina_claim_within_both_upper_bounds"]=True
    validate(good)
    # Existing vendor values form an over-bound counterexample; verify the computed compatibility flag stays false.
    result=validate(d)
    if result["sina_target_claim"]["within_bounds"]: raise Invalid("self-test failed: out-of-bound vendor claim accepted")
    bad=copy.deepcopy(good); bad["assertions"]["true_target_volume_status"]="exact_zero"
    try: validate(bad)
    except Invalid: pass
    else: raise Invalid("self-test failed: synthetic exact-zero inference was accepted")

def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DEFAULT_DATA)
    ap.add_argument("--source-root",type=Path,default=DEFAULT_SOURCE_ROOT,help="optional original coord package for SHA and source-value checks")
    ap.add_argument("--no-source-check",action="store_true",help="skip checking original-package files; recompute derived data only")
    ap.add_argument("--self-test",action="store_true",help="also exercise synthetic range, duplicate, boundary, and unknown-state cases")
    args=ap.parse_args()
    try:
        d=json.loads(args.data.read_text(encoding="utf-8"))
        root=None if args.no_source_check else args.source_root
        if root is not None and not root.exists(): raise Invalid(f"source root not found: {root}; use --no-source-check for standalone derived-data validation")
        result=validate(d,root)
        if args.self_test: self_test(d); result["synthetic_counterexamples"]="PASS (out-of-month, duplicate date, exceeded bound state, unknown status)"
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0
    except (Invalid,KeyError,ValueError,OSError,json.JSONDecodeError) as e:
        print(f"FAIL: {e}",file=sys.stderr); return 1
if __name__=="__main__": raise SystemExit(main())
