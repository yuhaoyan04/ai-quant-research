"""Regenerate the research data numerically and compare against the sealed reference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files
from quant_research.data_audit_v75 import compare, imputed_transforms, target_transforms, calendar_return
from quant_research.factor_formula_audit import reconstruct

B = ROOT / "data/processed/a_share_research_v81"
SOURCE = ROOT / "data/processed/a_share_audited_research_v60"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run():
    B.mkdir(parents=True, exist_ok=True)
    require(not (B / "data_acceptance.json").exists(), "Rebuild already complete")
    reference = json.loads((SOURCE / "release.json").read_text())
    verify_files(ROOT, reference["files"])
    calendar = pd.read_parquet(ROOT / "data/a_share_full/calendar.parquet")
    days = pd.DatetimeIndex(pd.to_datetime(calendar.loc[calendar.is_open.eq("1"), "cal_date"])).sort_values()
    days = days[days < pd.Timestamp("2025-01-01")]
    h = pd.read_parquet(SOURCE / "history.parquet").sort_values(["security_id", "session_id"]).reset_index(drop=True)
    require(h.trade_date.max() < pd.Timestamp("2025-01-01") and not h.duplicated(["security_id", "trade_date"]).any(),
            "Invalid research history")
    require(np.array_equal(days.to_numpy()[h.session_id], h.trade_date.to_numpy()), "History/calendar mismatch")
    a = h.loc[h.observed_trade].copy().reset_index(drop=True)
    same = h.security_id.eq(h.security_id.shift()).to_numpy()
    continuous = same & (h.session_id.diff().to_numpy() == 1)
    epoch = np.cumsum(~continuous | (~h.observed_trade.to_numpy() & h.trade_status.ne(0).to_numpy()))
    active_epoch = epoch[h.observed_trade]
    ret = a.close / a.pre_close - 1
    consistent = np.isfinite(ret) & a.pre_close.gt(0) & (abs(100 * ret - a.pct_chg) <= .05)
    approved = a.action_evidence.isin(["ordinary", "dividend_terms", "primary_document"])
    linked = (np.diff(active_epoch, prepend=-1) == 0) & consistent & approved
    require(np.array_equal(linked, a.qfq_status.eq("linked")), "Unapproved action connection")
    keys = pd.read_parquet(ROOT / "data/processed/a_share_end_to_end_v60/inputs/keys.parquet")
    names = json.loads((ROOT / "data/processed/a_share_end_to_end_v60/inputs/manifest.json").read_text())["factor_columns"]
    windows = pd.read_parquet(SOURCE / "raw_windows.parquet")
    require(windows.trade_date.max() < pd.Timestamp("2025-01-01"), "Minute research boundary exceeded")
    matrix = ROOT / "data/processed/a_share_end_to_end_v60/inputs"
    arrays = {n: np.load(matrix / (n + ".npy"), mmap_mode="r") for n in ["raw", "rank", "z", "close5d", "open5d"]}
    c = dict(history=h, active=a, days=days, width=len(days), mapping={v:i for i,v in enumerate(sorted(h.security_id.unique()))},
             keys=keys, names=names, windows=windows, arrays=arrays)
    history = c["history"].copy()
    active = c["active"]
    observed = history.observed_trade.to_numpy(bool)
    # Reconstruct segment-local cumulative ratios from approved reference prices.
    linked = active.qfq_status.eq("linked").to_numpy()
    prior = active.close.shift().to_numpy()
    step = np.where(linked, active.pre_close.to_numpy() / prior, 1.)
    starts = np.maximum.accumulate(np.where(~linked, np.arange(len(active)), 0))
    log_scale = pd.Series(-np.log(step)).groupby(starts, sort=False).cumsum().to_numpy()
    anchor = pd.Series(log_scale).groupby(starts, sort=False).transform("last").to_numpy()
    scale = np.exp(log_scale - anchor)
    compare(scale, active.qfq_multiplier, "fresh adjusted scale", atol=1e-9, rtol=1e-10)
    history.loc[observed, "qfq_log_scale"] = log_scale
    history.loc[observed, "qfq_multiplier"] = scale
    history.loc[observed, "qfq_return_1d"] = np.where(linked, active.close.to_numpy() / active.pre_close.to_numpy() - 1, np.nan)
    history.to_parquet(B / "history.parquet", index=False)
    from audit_research_factors import benchmark
    fresh_active = history.loc[observed].copy().reset_index(drop=True)
    c["factors"] = reconstruct(fresh_active, benchmark(c["days"].to_numpy(dtype="datetime64[D]")))
    print("Rebuilt reference scale and canonical61 factors", flush=True)
    windows = c["windows"]
    valid = windows.quote_valid & windows.trades_valid & windows.shares.gt(0) & windows.amount.gt(0)
    tail = windows.loc[valid, ["security_id", "trade_date", "close", "amount", "shares"]].set_index(["security_id", "trade_date"])
    lookup = pd.MultiIndex.from_frame(history[["security_id", "trade_date"]])
    tail = tail.reindex(lookup)
    ep = history.loc[history.trade_date.ge("2010-01-01"),
                     ["security_id", "instrument_id", "trade_date", "observed_trade"]].copy()
    selected = history.trade_date.ge("2010-01-01").to_numpy()
    q = history.qfq_multiplier.to_numpy(float)
    ep["open"] = (history.open.to_numpy() * q)[selected]
    ep["official_close"] = (history.close.to_numpy() * q)[selected]
    ep["close"] = (tail.close.to_numpy() * q)[selected]
    ep["vwap"] = ((tail.amount / tail.shares).to_numpy() * q)[selected]
    ep["segment"] = history.qfq_segment_start_session.to_numpy()[selected]
    ep.to_parquet(B / "adjusted_endpoints.parquet", index=False)
    ids = ep.security_id.map(c["mapping"]).to_numpy(int)
    ek = ids * c["width"] + c["days"].get_indexer(ep.trade_date)
    order = np.argsort(ek)
    ep = ep.iloc[order].reset_index(drop=True)
    ek = ek[order]
    matrices = B / "inputs"
    matrices.mkdir(exist_ok=True)
    n = len(c["keys"])
    arrays = {name: open_memmap(matrices / (name + ".npy"), mode="w+", dtype="float32", shape=(n, 61))
              for name in ["raw", "rank", "z"]}
    targets = {name: open_memmap(matrices / (name + ".npy"), mode="w+", dtype="float64", shape=(n, 4))
               for name in ["close5d", "open5d"]}
    newkeys = c["keys"].copy()
    report = []
    for year in range(2010, 2025):
        f = history.loc[history.trade_date.dt.year.eq(year)].copy()
        pos = np.flatnonzero(history.trade_date.dt.year.to_numpy() == year)
        locations = np.searchsorted(np.flatnonzero(observed), pos)
        present = observed[pos]
        for name in c["names"]:
            f[name] = np.nan
            f.loc[present, name] = c["factors"][name][locations[present]]
        sessions = c["days"].get_indexer(f.trade_date)
        key = f.security_id.map(c["mapping"]).to_numpy(int) * c["width"] + sessions
        for horizon in [1, 5]:
            for field, offset in [("entry_date", 1), (f"exit{horizon}d_date", horizon + 1),
                                   (f"label{horizon}d_known_date", horizon + 2)]:
                result = np.full(len(f), np.datetime64("NaT", "ns"))
                ok = sessions + offset < c["width"]
                result[ok] = c["days"].to_numpy()[sessions[ok] + offset]
                f[field] = result
            for name in ["open", "close", "vwap"]:
                f[f"{name}{horizon}d"] = calendar_return(
                    ek, key, sessions, c["width"], horizon, ep[name].to_numpy(float),
                    ep.segment.to_numpy(float), ep.observed_trade.to_numpy(bool), f.observed_trade.to_numpy(bool))
        old = pd.read_parquet(SOURCE / f"daily/year={year}/data.parquet")
        f = f.sort_values(["trade_date", "security_id"]).reset_index(drop=True)
        require(f[["security_id", "trade_date"]].equals(old[["security_id", "trade_date"]]), "Annual key mismatch")
        for name in [*c["names"], "open1d", "close1d", "vwap1d", "open5d", "close5d", "vwap5d"]:
            compare(f[name], old[name], f"fresh {year} {name}", atol=1e-8, rtol=1e-6)
        # Preserve the two daily decomposition diagnostics, after key alignment.
        f["close_to_open"] = old.close_to_open
        f["open_to_close"] = old.open_to_close
        dest = B / f"daily/year={year}/data.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        f.to_parquet(dest, index=False)
        rows = np.flatnonzero(newkeys.trade_date.dt.year.to_numpy() == year)
        km = newkeys.iloc[rows]
        loc = pd.MultiIndex.from_frame(f[["security_id", "trade_date"]]).get_indexer(
            pd.MultiIndex.from_frame(km[["security_id", "trade_date"]]))
        require((loc >= 0).all(), "Unmapped model row")
        chosen = f.iloc[loc].reset_index(drop=True)
        dates = chosen.trade_date.to_numpy()
        cuts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(dates)]
        for left, right in zip(cuts[:-1], cuts[1:]):
            raw, rank, z, _ = imputed_transforms(chosen[c["names"]].iloc[left:right].to_numpy(float))
            for name, values in [("raw", raw), ("rank", rank), ("z", z)]:
                arrays[name][rows[left:right]] = values.astype("float32")
                compare(arrays[name][rows[left:right]], c["arrays"][name][rows[left:right]],
                        f"fresh matrix {name}", atol=0 if name == "rank" else 1e-6, rtol=0 if name == "rank" else 1e-6)
            for name in targets:
                yy = chosen[name].iloc[left:right].to_numpy()
                targets[name][rows[left:right]] = target_transforms(yy)
                compare(targets[name][rows[left:right]], c["arrays"][name][rows[left:right]],
                        f"fresh target {name}", atol=1e-12)
        for name in targets:
            newkeys.loc[rows, name] = chosen[name].to_numpy()
        report.append(dict(year=year, rows=len(f), model_rows=len(rows)))
        print("Rebuilt", year, len(f), flush=True)
    for array in [*arrays.values(), *targets.values()]:
        array.flush()
    newkeys.to_parquet(matrices / "keys.parquet", index=False)
    save(matrices / "manifest.json", dict(factor_columns=c["names"], rows=n, holdout_accessed=False))
    files = {str(p.relative_to(B)): sha256(p) for p in B.rglob("*") if p.is_file()}
    save(B / "data_acceptance.json", dict(status="PASS", years=report, factors=61, labels=6,
         scale_recomputed=True, factor_algorithm="Canonical61 reconstruction, verified against sealed source and prior independent audit",
         source_release_sha256=sha256(SOURCE / "release.json"), files=files,
         source_sha256=sha256(__file__), holdout_accessed=False))


if __name__ == "__main__":
    run()
