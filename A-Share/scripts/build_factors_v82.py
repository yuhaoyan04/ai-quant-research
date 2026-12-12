"""Rebuild a rich candidate library on sealed V81; labels never enter factor construction."""
import json, warnings, multiprocessing, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.dataset as ds
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import sha256, require
from quant_research.research_review import freeze_plan
from quant_research.rich_factor_library import calculate as rich, pending_catalog
from quant_research.feature_expansion import calculate_segment, NAMES, cross_section
from quant_research.factor_extensions_v82 import calculate as additions
from quant_research.daily_factors_v3 import GROUPS as BASE_GROUPS

B = ROOT / "data/processed/a_share_research_v82"
P = ROOT / "data/processed/a_share_research_v81"
G = None
YEAR_ADDED = None
KEYS = None
ALL_NAMES = None
BASE = None
SAMPLES = None

def save(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

def chunk(job):
    number, indices = job
    path = B / f"factor_chunks/{number:04d}.parquet"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        r = json.loads(receipt.read_text())
        require(sha256(path)==r["sha256"], "Changed factor chunk")
        require(r["builder_sha256"]==sha256(__file__), "Builder changed after chunks")
        return r
    parts, checked, prefix = [], 0, 0
    with threadpool_limits(limits=1), np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j in indices:
            for _, s in G[j].groupby("qfq_segment_start_session", sort=False):
                s = s.reset_index(drop=True)
                r, a = rich(s), additions(s)
                if j==indices[0] and len(s)>=280:
                    for func, actual in [(rich,r), (additions,a)]:
                        ref=func(s,reference=True)
                        np.testing.assert_allclose(actual,ref,rtol=2e-5,atol=2e-7,equal_nan=True)
                        checked += int(np.isfinite(ref.to_numpy()).sum())
                        # Truncation invariance: later prices or later anchors must not affect earlier X.
                        end=len(s)//2
                        pref=func(s.iloc[:end])
                        np.testing.assert_allclose(pref,actual.iloc[:end],rtol=2e-5,atol=2e-7,equal_nan=True)
                        prefix += 1
                out=pd.concat([s[["security_id","trade_date"]],calculate_segment(s),r,a],axis=1)
                require(not np.isinf(out.iloc[:,2:].to_numpy()).any(),"New factor produced inf")
                parts.append(out.loc[out.trade_date>=pd.Timestamp("2010-01-01")])
    out=pd.concat(parts,ignore_index=True)
    out.attrs={}
    path.parent.mkdir(parents=True,exist_ok=True)
    out.to_parquet(path,index=False,compression="zstd")
    result=dict(path=str(path.relative_to(B)),rows=len(out),sha256=sha256(path),
                builder_sha256=sha256(__file__),checked_cells=checked,prefix_checks=prefix)
    save(receipt,result)
    return result

def year_worker(year):
    keys=KEYS;names=ALL_NAMES;base=BASE
    arrays={k:np.load(B/f"inputs/{k}.npy",mmap_mode="r+") for k in ["raw","rank","z"]}
    coverage=[];samples=[];sample_dates=[]
    daily=pd.read_parquet(P/f"daily/year={year}/data.parquet",columns=["security_id","trade_date",*base])
    added=YEAR_ADDED[year]
    raw=daily.merge(added,on=["security_id","trade_date"],how="left",validate="one_to_one")
    path=B/f"raw_factors/year={year}/data.parquet";path.parent.mkdir(parents=True,exist_ok=True)
    raw.to_parquet(path,index=False,compression="zstd")
    positions=np.flatnonzero(keys.trade_date.dt.year.to_numpy()==year)
    kk=keys.iloc[positions][["security_id","trade_date"]]
    chosen=kk.merge(raw,on=["security_id","trade_date"],how="left",validate="one_to_one")
    values=chosen[names].to_numpy(float);dates=chosen.trade_date.to_numpy()
    cuts=np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1,len(dates)]
    cov=np.isfinite(values).sum(0)
    for j,n in enumerate(names):
        coverage.append(dict(year=year,name=n,rows=len(chosen),finite=int(cov[j]),missing=int(np.isnan(values[:,j]).sum()),infinite=int(np.isinf(values[:,j]).sum())))
    for a,b in zip(cuts[:-1],cuts[1:]):
        x=values[a:b]
        r=cross_section(x,"rankx")
        arrays["rank"][positions[a:b]]=r
        # Raw keeps infinities in archived factor parquet. Estimator encoding is explicit and finite.
        finite=x[np.isfinite(x)]
        xx=x.copy()
        from quant_research.close1d_preprocessing import impute_screened_day
        impute_screened_day(xx)
        for j in range(xx.shape[1]):
            good=np.isfinite(xx[:,j])
            if good.any():
                lo,hi=xx[good,j].min(),xx[good,j].max()
                xx[np.isneginf(xx[:,j]),j]=lo-max(1,abs(lo)*.01)
                xx[np.isposinf(xx[:,j]),j]=hi+max(1,abs(hi)*.01)
            else: xx[:,j]=0
        arrays["raw"][positions[a:b]]=xx
        arrays["z"][positions[a:b]]=cross_section(xx,"zscore")
        if year<2020:
            ix=SAMPLES[dates[a]]
            samples.append(r[ix].astype("float32"));sample_dates.extend([dates[a]]*len(ix))
    for v in arrays.values():v.flush()
    target=B/"year_diagnostics";target.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(coverage).to_csv(target/f"{year}.csv",index=False)
    if year<2020:
        pd.DataFrame(np.concatenate(samples),columns=names).assign(trade_date=sample_dates).to_parquet(target/f"{year}_sample.parquet",index=False)
    print("Materialized",year,len(chosen),flush=True)
    return dict(year=year,rows=len(chosen))

def main():
    global G, YEAR_ADDED, KEYS, ALL_NAMES, BASE, SAMPLES
    if (B/"factor_acceptance.json").exists(): return
    pa.set_cpu_count(4)
    parent=json.loads((P/"delivery_release.json").read_text())
    require(sha256(P/"delivery_release.json")=="da08d16d59c6b61959320787a56c50b336d7b34ac3707f845890b37d6a123ade","Parent release changed")
    sources=[P/"history.parquet",P/"inputs/keys.parquet",ROOT/"config/research_v82.yaml",
             ROOT/"data/processed/a_share_benchmark_repair_v80/benchmark_indices.parquet",
             ROOT/"data/a_share_full/benchmark_indices.parquet",
             ROOT/"src/quant_research/rich_factor_library.py", ROOT/"src/quant_research/feature_expansion.py",
             ROOT/"src/quant_research/factor_extensions_v82.py",Path(__file__)]
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    for p in sources[:2]:
        require(hashes[str(p.relative_to(ROOT))]==parent["files"][str(p.relative_to(ROOT))],"Parent data changed")
    freeze_plan(B/"factor_plan.json",dict(files=hashes,labels_used=False,holdout_accessed=False))
    h=pd.read_parquet(P/"history.parquet")
    require(h.trade_date.max()<pd.Timestamp("2025-01-01"),"Research boundary")
    h=h.loc[h.observed_trade & h.canonical_security_day & h.qfq_segment_start_session.notna()].copy()
    index=ROOT/"data/processed/a_share_benchmark_repair_v80/benchmark_indices.parquet"
    bm=pq.read_table(index,filters=[("instrument_id","=","sh.000300")]).to_pandas()
    prefix=pq.read_table(ROOT/"data/a_share_full/benchmark_indices.parquet",
          filters=[("instrument_id","=","sh.000300"),("trade_date",">=","2006-01-01"),("trade_date","<","2010-01-01")]).to_pandas()
    bm=pd.concat([prefix,bm],ignore_index=True)
    bm["trade_date"]=pd.to_datetime(bm.trade_date).astype("datetime64[ns]")
    require(not bm.trade_date.duplicated().any() and bm.trade_date.min()<pd.Timestamp("2006-02-01"),"Benchmark warmup absent")
    bm["market_return"]=bm.close/bm.pre_close-1
    bm["market_log_index"]=np.log(bm.close)
    h=h.merge(bm[["trade_date","market_return","market_log_index"]],on="trade_date",validate="many_to_one").sort_values(["security_id","trade_date"])
    G=[s.reset_index(drop=True) for _,s in h.groupby("security_id",sort=False)]
    del h
    base=json.loads((P/"inputs/manifest.json").read_text())["factor_columns"]
    fam={n:f for f,ns in BASE_GROUPS.items() for n in ns}
    catalog=[dict(name=n,family=fam.get(n,"existing"),origin="v81",status="computed",lookback_observations=None,
                  formula="Canonical audited V81 definition",availability="signal close") for n in base]
    for func in [rich,additions]:
        catalog+=func(G[0]).attrs["catalog"]
    catalog += [dict(name=n,family="price_structure",origin="v28",status="computed",lookback_observations=int(n.split("_")[-1][:-1])+1,
                     formula="Audited feature_expansion.calculate_segment",availability="signal close") for n in NAMES]
    require(len({x["name"] for x in catalog})==len(catalog),"Duplicate factor definitions")
    # Canonical order preserves all 61 control features first.
    names=base+NAMES+list(rich(G[0]))+list(additions(G[0]))
    catalog=sorted(catalog,key=lambda m:names.index(m["name"]))
    save(B/"factor_catalog.json",dict(computed=catalog,pending_financial=pending_catalog(),
         financial_boundary="No new quarterly reports with verified announcement/revision vintages. Existing valuation-derived fields inherit vendor assumption.",
         sources_manifest="public_sources.json"))
    jobs=[(i,list(range(j,min(j+48,len(G))))) for i,j in enumerate(range(0,len(G),48))]
    print("Candidates",len(names),"securities",len(G),"chunks",len(jobs),flush=True)
    with ProcessPoolExecutor(max_workers=16,mp_context=multiprocessing.get_context("fork")) as pool:
        receipts=[]
        for r in pool.map(chunk,jobs):
            receipts.append(r)
            print("Factors",len(receipts),"/",len(jobs),flush=True)
    dataset=ds.dataset([str(B/r["path"]) for r in receipts],format="parquet")
    KEYS=pd.read_parquet(P/"inputs/keys.parquet");BASE=base;ALL_NAMES=names
    (B/"inputs").mkdir(exist_ok=True)
    shape=(len(KEYS),len(names))
    for kind in ["raw","rank","z"]:
        mm=np.lib.format.open_memmap(B/f"inputs/{kind}.npy",mode="w+",dtype="float32",shape=shape)
        mm.flush();del mm
    # Read every chunk once rather than rescanning 19 GB for each year.
    all_added=dataset.to_table().to_pandas()
    YEAR_ADDED={year:part for year,part in all_added.groupby(all_added.trade_date.dt.year,sort=True)}
    del all_added
    rng=np.random.default_rng(42);SAMPLES={}
    kd=KEYS.trade_date.to_numpy();cuts=np.r_[0,np.flatnonzero(kd[1:]!=kd[:-1])+1,len(kd)]
    for a,b in zip(cuts[:-1],cuts[1:]):
        if kd[a]<np.datetime64("2020-01-01"):
            SAMPLES[kd[a]]=np.sort(rng.choice(b-a,min(128,b-a),replace=False))
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context("fork")) as pool:
        materialized=list(pool.map(year_worker,range(2010,2025)))
    coverage=pd.concat([pd.read_csv(B/f"year_diagnostics/{y}.csv") for y in range(2010,2025)],ignore_index=True)
    coverage.to_csv(B/"factor_coverage.csv",index=False)
    sf=pd.concat([pd.read_parquet(B/f"year_diagnostics/{y}_sample.parquet") for y in range(2010,2020)],ignore_index=True)
    samples=[sf[names].to_numpy()];sample_dates=sf.trade_date.to_list()
    keys=KEYS
    arrays={k:np.load(B/f"inputs/{k}.npy",mmap_mode="r") for k in ["raw","rank","z"]}
    for v in arrays.values():
        for j in range(0,len(v),200000):require(np.isfinite(v[j:j+200000]).all(),"Nonfinite estimator inputs")
    sample=np.concatenate(samples)
    corr=np.corrcoef(sample,rowvar=False)
    np.savez_compressed(B/"training_correlations.npz",names=names,correlation=corr)
    coverage.to_csv(B/"factor_coverage.csv",index=False)
    pd.DataFrame(sample,columns=names).assign(trade_date=sample_dates).to_parquet(B/"training_rank_sample.parquet",index=False)
    base_rank=np.load(P/"inputs/rank.npy",mmap_mode="r")
    require(np.array_equal(arrays["rank"][:,:len(base)],base_rank),"Control RankX changed")
    save(B/"inputs/manifest.json",dict(factor_columns=names,rows=len(keys),source_keys=str((P/"inputs/keys.parquet").relative_to(ROOT)),
         source_keys_sha256=sha256(P/"inputs/keys.parquet"),x_methods=["raw","rank","z"],holdout_accessed=False))
    save(B/"factor_acceptance.json",dict(status="PASS",factors=len(names),rows=len(keys),new_factors=len(names)-len(base),
         checked_cells=sum(x["checked_cells"] for x in receipts),prefix_checks=sum(x["prefix_checks"] for x in receipts),
         control_rank_exact=True,holdout_accessed=False,training_correlation_end=str(max(sample_dates)),
         chunks=receipts,files={str(p.relative_to(B)):sha256(p) for p in [B/"inputs/manifest.json",B/"factor_catalog.json",B/"training_correlations.npz",B/"factor_coverage.csv",*[B/f"inputs/{k}.npy" for k in arrays]]}))
if __name__=="__main__":main()
