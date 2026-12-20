"""Resumable public-provider downloads. Optional `data` dependencies, no credentials.

Keep raw responses and per-instrument failures. The inventory is not an as-of
universe. Provider availability, revisions and adjustment conventions can differ.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
import pandas as pd
from .datasets import normalize_supplier_bars, qfq_partition, listed_history


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def baostock_bars(bs, code, start, end, flag):
    result = bs.query_history_k_data_plus(
        code,
        "date,open,high,low,close,volume,amount,tradestatus,isST",
        start_date=start,
        end_date=end,
        frequency="d",
        adjustflag=flag,
    )
    if result.error_code != "0":
        raise RuntimeError(result.error_msg)
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    return pd.DataFrame(rows, columns=result.fields).rename(
        columns={"date": "trade_date"}
    )


def eastmoney_bars(session, code, start, end, flag):
    # BSE and Shenzhen market identifier 0; Shanghai 1.
    secid = ("1." if code.startswith("sh.") else "0.") + code.split(".")[1]
    r = session.get(
        "https://push2his.eastmoney.com/api/qt/stock/kline/get",
        params={
            "secid": secid,
            "klt": 101,
            "fqt": flag,
            "beg": start.replace("-", ""),
            "end": end.replace("-", ""),
            "lmt": 100000,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57",
        },
        timeout=20,
    )
    r.raise_for_status()
    payload = r.json()
    data = payload.get("data")
    if not data or "klines" not in data:
        raise ValueError("Provider returned no history; not interpreted as a delisting")
    q = pd.DataFrame(
        [x.split(",") for x in data["klines"]],
        columns=["trade_date", "open", "close", "high", "low", "volume", "amount"],
    )
    # This endpoint reports volume in lots, not shares.
    q["volume"] = pd.to_numeric(q.volume, errors="coerce") * 100
    return q, payload


def download(master, output, start, end, limit=None):
    """One raw/QFQ pair per stock. Failures are checkpointed, never skipped silently."""
    import requests
    import baostock as bs
    import socket

    socket.setdefaulttimeout(20)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    inventory = pd.read_csv(master, dtype={"instrument_id": str})
    ids = inventory.instrument_id.drop_duplicates().tolist()
    listing_dates = (
        inventory.drop_duplicates("instrument_id")
        .set_index("instrument_id")
        .get("listing_date", pd.Series(dtype=str))
    )
    if limit is not None:
        ids = ids[:limit]
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    results = []
    try:
        for code in ids:
            folder = root / code
            folder.mkdir(exist_ok=True)
            receipt = folder / "receipt.json"
            if receipt.exists():
                old = json.loads(receipt.read_text())
                p = folder / "bars.parquet"
                if (
                    old.get("success")
                    and old.get("download_contract") == "listed_provider_ohlc_v2"
                    and old.get("listing_date") == str(listing_dates.get(code, ""))
                    and old.get("start") == start
                    and old.get("end") == end
                    and p.exists()
                    and digest(p) == old.get("sha256")
                ):
                    results.append(old)
                    continue
            record = dict(
                instrument_id=code,
                download_contract="listed_provider_ohlc_v2",
                listing_date=str(listing_dates.get(code, "")),
                start=start,
                end=end,
                retrieved_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            try:
                if code.startswith("bj."):
                    raw, r = eastmoney_bars(session, code, start, end, 0)
                    adj, a = eastmoney_bars(session, code, start, end, 1)
                    (folder / "raw-response.json").write_text(
                        json.dumps(r, ensure_ascii=False)
                    )
                    (folder / "qfq-response.json").write_text(
                        json.dumps(a, ensure_ascii=False)
                    )
                    provider = "Eastmoney public quote endpoint"
                else:
                    for attempt in range(3):
                        try:
                            raw = baostock_bars(bs, code, start, end, "3")
                            adj = baostock_bars(bs, code, start, end, "2")
                            break
                        except RuntimeError:
                            if attempt == 2:
                                raise
                            bs.logout()
                            time.sleep(1)
                            bs.login()
                    raw.to_csv(folder / "raw-response.csv", index=False)
                    adj.to_csv(folder / "qfq-response.csv", index=False)
                    provider = "BaoStock history_k_data_plus"
                if raw.empty:
                    raise ValueError(
                        "Empty requested interval; coverage remains unresolved"
                    )
                q = normalize_supplier_bars(
                    raw, adj, instrument_id=code, source=provider
                )
                q = listed_history(q, code, listing_dates.get(code))
                q = q.loc[q.trade_date.between(pd.Timestamp(start), pd.Timestamp(end))]
                if q.empty:
                    raise ValueError(
                        "No exchange-listed history in requested interval; listing/code/market mapping unresolved"
                    )
                p = folder / "bars.parquet"
                q.to_parquet(p, index=False)
                record.update(
                    success=True,
                    rows=len(q),
                    first=str(q.trade_date.min().date()),
                    last=str(q.trade_date.max().date()),
                    provider=provider,
                    unpaired=int(q.factor_status.eq("unpaired").sum()),
                    sha256=digest(p),
                )
            except Exception as e:
                record.update(success=False, error=str(e))
            receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            results.append(record)
            time.sleep(0.15)
    finally:
        bs.logout()
    summary = dict(
        requested=len(ids), success=sum(x["success"] for x in results), records=results
    )
    (root / "download-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary


def normalize_cache(source, output):
    """Two-pass end-normalization; preserve raw prices, segments and source hashes."""
    source = Path(source)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    paths = sorted(source.glob("year=*/data.parquet"))
    ends = []
    if not paths:
        raise ValueError("No annual cached partitions")
    for p in paths:
        q = pd.read_parquet(
            p,
            columns=[
                "security_id",
                "trade_date",
                "adjustment_segment",
                "adjustment_scale",
            ],
        )
        ends.append(
            q.sort_values("trade_date").drop_duplicates(
                ["security_id", "adjustment_segment"], keep="last"
            )
        )
    e = (
        pd.concat(ends)
        .sort_values("trade_date")
        .drop_duplicates(["security_id", "adjustment_segment"], keep="last")
    )
    anchors = e.set_index(["security_id", "adjustment_segment"]).adjustment_scale
    e.to_parquet(root / "anchors.parquet", index=False)
    records = []
    columns = [
        "security_id",
        "instrument_id",
        "trade_date",
        "available_date",
        "observed_trade",
        "trade_status",
        "is_st",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "volume",
        "amount",
        "mark_close",
        "adjustment_segment",
        "adjustment_scale",
        "reference_proxy_return",
        "adjustment_status",
    ]
    previous = pd.Series(dtype=float)
    maximum_error = 0.0
    for p in paths:
        q = qfq_partition(pd.read_parquet(p, columns=columns), anchors)
        q = q.sort_values(["security_id", "trade_date"], ignore_index=True)
        key = pd.MultiIndex.from_frame(q[["security_id", "adjustment_segment"]])
        now = pd.Series(q.qfq_mark_close.to_numpy(), index=key)
        prev = q.groupby(
            ["security_id", "adjustment_segment"], sort=False
        ).qfq_mark_close.shift()
        first = ~key.duplicated()
        prev.loc[first] = previous.reindex(key[first]).to_numpy()
        linked = prev.notna() & q.reference_proxy_return.notna()
        err = (
            ((q.qfq_mark_close / prev - 1) - q.reference_proxy_return).loc[linked].abs()
        )
        maximum_error = max(maximum_error, float(err.max()) if len(err) else 0.0)
        last = ~key.duplicated(keep="last")
        final = now.loc[last]
        previous = pd.concat([previous.loc[~previous.index.isin(final.index)], final])
        out = root / p.parent.name / "data.parquet"
        out.parent.mkdir(exist_ok=True)
        q.to_parquet(out, index=False)
        records.append(
            dict(
                year=p.parent.name,
                rows=len(q),
                first=str(q.trade_date.min().date()),
                last=str(q.trade_date.max().date()),
                source_sha256=digest(p),
                sha256=digest(out),
                states=q.trading_state.value_counts().to_dict(),
            )
        )
        print(f"normalized {p.parent.name}: {len(q)} rows", flush=True)
    if maximum_error > 1e-9:
        raise ArithmeticError("QFQ return identity failed")
    summary = dict(
        protocol="fee_only_research_v2",
        adjustment_method="cached_reference_factor_end_normalized",
        rows=sum(r["rows"] for r in records),
        securities=int(e.security_id.nunique()),
        segments=len(e),
        max_return_identity_error=maximum_error,
        limitation="End anchoring is ex-post display scaling, not cash-dividend entitlement or proof of supplier QFQ equivalence",
        partitions=records,
    )
    (root / "manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download")
    d.add_argument("--master", required=True)
    d.add_argument("--output", required=True)
    d.add_argument("--start", required=True)
    d.add_argument("--end", required=True)
    d.add_argument("--limit", type=int)
    n = sub.add_parser("normalize")
    n.add_argument("--source", required=True)
    n.add_argument("--output", required=True)
    args = vars(p.parse_args())
    command = args.pop("command")
    normalize_cache(**args) if command == "normalize" else download(**args)


if __name__ == "__main__":
    main()
