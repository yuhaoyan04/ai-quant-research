"""Measured coverage of a supplied PIT census; never equate that with all history."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .ingestion import digest


A_SHARE = r"^(sh\.6\d{5}|sz\.(?:00|30)\d{4}|bj\.\d{6})$"


def match_snapshot(snapshot, quotes, aliases=None):
    """Exact instrument first, reconciled stable alias second; no name matching."""
    s = snapshot.drop_duplicates(["instrument_id", "asof_date"]).copy()
    s["asof_date"] = pd.to_datetime(s.asof_date)
    q = quotes.copy()
    q["trade_date"] = pd.to_datetime(q.trade_date)
    real = pd.MultiIndex.from_frame(q[["instrument_id", "trade_date"]])
    stable = pd.MultiIndex.from_frame(q[["security_id", "trade_date"]])
    if real.duplicated().any() or stable.duplicated().any():
        raise ValueError("Duplicate quote identity/day")
    wanted = pd.MultiIndex.from_frame(s[["instrument_id", "asof_date"]])
    direct = wanted.isin(real)
    mapped = (
        s.instrument_id.map(aliases).fillna(s.instrument_id)
        if aliases is not None
        else s.instrument_id
    )
    wanted_stable = pd.MultiIndex.from_arrays([mapped, s.asof_date])
    alias = ~direct & wanted_stable.isin(stable)
    session = s.asof_date.isin(q.trade_date.unique()).to_numpy()
    s["match"] = np.select(
        [~session, direct, alias],
        ["non_session", "instrument", "stable_alias"],
        default="missing",
    )
    return s


def audit(snapshot, quotes, output):
    root = Path(quotes)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    census = pd.read_parquet(snapshot)
    census = census.loc[census.instrument_id.str.match(A_SHARE)].copy()
    census.asof_date = pd.to_datetime(census.asof_date)
    rows = []
    missing = []
    identifiers = set()
    stable_ids = set()
    pairs = []
    for p in sorted(root.glob("year=*/data.parquet")):
        pairs.append(
            pd.read_parquet(
                p, columns=["instrument_id", "security_id"]
            ).drop_duplicates()
        )
    mapping = pd.concat(pairs, ignore_index=True).drop_duplicates()
    ambiguous = mapping.groupby("instrument_id").security_id.nunique().gt(1)
    # A reused ticker is resolved by the exact instrument/day quote, never by
    # a timeless alias. Ambiguous aliases cannot be used as a fallback.
    aliases = (
        mapping.loc[~mapping.instrument_id.isin(ambiguous.index[ambiguous])]
        .set_index("instrument_id")
        .security_id
    )
    mapping.to_csv(out / "identity_map.csv", index=False)
    for p in sorted(root.glob("year=*/data.parquet")):
        year = int(p.parent.name.split("=")[1])
        q = pd.read_parquet(p, columns=["security_id", "instrument_id", "trade_date"])
        identifiers.update(q.instrument_id.unique())
        stable_ids.update(q.security_id.unique())
        s = census.loc[census.asof_date.dt.year.eq(year)]
        s = s.loc[s.asof_date.between(q.trade_date.min(), q.trade_date.max())]
        result = match_snapshot(s, q, aliases)
        eligible = result.match.ne("non_session")
        bad = result.match.eq("missing")
        missing.append(result.loc[bad])
        counts = result.match.value_counts().to_dict()
        rows.append(
            dict(
                year=year,
                snapshot_rows=len(result),
                snapshot_dates=result.asof_date.nunique(),
                session_rows=int(eligible.sum()),
                direct=counts.get("instrument", 0),
                alias=counts.get("stable_alias", 0),
                missing=int(bad.sum()),
                non_session=counts.get("non_session", 0),
                active_missing=int(
                    (bad & result.trade_status.astype(str).eq("1")).sum()
                ),
                quotes_sha256=digest(p),
            )
        )
        print(year, rows[-1], flush=True)
    all_codes = set(census.instrument_id)
    missing_codes = sorted(all_codes - identifiers - stable_ids)
    gaps = pd.concat(missing, ignore_index=True)
    gaps.to_csv(out / "snapshot_gaps.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "coverage_by_year.csv", index=False)
    summary = dict(
        scope="Supplied weekly PIT proxy census; not an independent complete exchange history census",
        snapshot_sha256=digest(snapshot),
        first_snapshot=str(census.asof_date.min().date()),
        last_snapshot=str(census.asof_date.max().date()),
        snapshot_codes=len(all_codes),
        quote_instrument_codes=len(identifiers),
        quote_stable_ids=len(stable_ids),
        missing_codes=missing_codes,
        eligible_snapshot_rows=sum(x["session_rows"] for x in rows),
        missing_snapshot_rows=len(gaps),
        active_missing_rows=sum(x["active_missing"] for x in rows),
        alias_rows=sum(x["alias"] for x in rows),
        non_session_rows=sum(x["non_session"] for x in rows),
    )
    summary["dated_reused_tickers"] = ambiguous.index[ambiguous].tolist()
    summary["snapshot_row_coverage"] = 1 - len(gaps) / summary["eligible_snapshot_rows"]
    (out / "coverage.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    return summary


def audit_lifetimes(master, quotes, no_trade_episodes, output):
    """Daily census by dated identity; proven no-trade intervals are not fake bars."""
    root = Path(quotes)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(master)
    m.listing_date = pd.to_datetime(m.listing_date, errors="coerce")
    m.delisting_date = pd.to_datetime(m.delisting_date, errors="coerce")
    meta = []
    for sid, g in m.groupby("security_id"):
        active = g.currently_listed.astype(str).eq("True").any()
        end = pd.NaT if active else g.delisting_date.max()
        meta.append(
            dict(
                security_id=sid,
                start=g.listing_date.min(),
                end=end,
                unresolved=(not active and pd.isna(end)) or g.listing_date.isna().all(),
            )
        )
    meta = pd.DataFrame(meta).set_index("security_id")
    halts = pd.read_csv(no_trade_episodes)
    halts.start = pd.to_datetime(halts.start)
    halts.end_exclusive = pd.to_datetime(halts.end_exclusive)
    records = []
    gaps = []
    covered_ids = set()
    expected_ids = set()
    for p in sorted(root.glob("year=*/data.parquet")):
        year = int(p.parent.name[5:])
        q = pd.read_parquet(p, columns=["security_id", "trade_date"])
        cal = pd.DatetimeIndex(q.trade_date.unique()).sort_values()
        listed = q.security_id.map(meta.start)
        ended = q.security_id.map(meta.end)
        valid = q.trade_date.ge(listed) & (ended.isna() | q.trade_date.lt(ended))
        counts = q.loc[valid].groupby("security_id").size()
        lo = cal.searchsorted(meta.start.fillna(cal[-1] + pd.Timedelta(days=1)))
        hi = cal.searchsorted(meta.end.fillna(cal[-1] + pd.Timedelta(days=1)))
        expected = np.maximum(0, hi - lo)
        expected[meta.unresolved.to_numpy()] = 0
        explained = 0
        unexplained = 0
        total_missing = 0
        for i, sid in enumerate(meta.index):
            if expected[i]:
                expected_ids.add(sid)
            actual = int(counts.get(sid, 0))
            if actual:
                covered_ids.add(sid)
            if int(expected[i]) > actual:
                have = pd.DatetimeIndex(q.loc[q.security_id.eq(sid), "trade_date"])
                need = cal[lo[i] : hi[i]].difference(have)
                known = np.zeros(len(need), bool)
                for r in halts.loc[halts.security_id.eq(sid)].itertuples():
                    known |= (need >= r.start) & (need < r.end_exclusive)
                total_missing += len(need)
                explained += int(known.sum())
                unexplained += int((~known).sum())
                gaps.append(
                    dict(
                        year=year,
                        security_id=sid,
                        missing_quotes=len(need),
                        explained_no_trade=int(known.sum()),
                        unexplained=int((~known).sum()),
                        first=str(need.min().date()),
                        last=str(need.max().date()),
                    )
                )
        records.append(
            dict(
                year=year,
                expected_security_days=int(expected.sum()),
                missing_quote_days=total_missing,
                explained_no_trade_days=explained,
                unexplained_days=unexplained,
            )
        )
    pd.DataFrame(records).to_csv(out / "daily_coverage_by_year.csv", index=False)
    pd.DataFrame(gaps).to_csv(out / "daily_quote_gaps.csv", index=False)
    result = dict(
        expected_security_episodes=len(expected_ids),
        episodes_with_quotes=len(covered_ids),
        no_quote_episodes=sorted(expected_ids - covered_ids),
        unknown_lifetime_episodes=meta.index[meta.unresolved].tolist(),
        expected_security_days=sum(x["expected_security_days"] for x in records),
        missing_quote_days=sum(x["missing_quote_days"] for x in records),
        explained_no_trade_days=sum(x["explained_no_trade_days"] for x in records),
        unexplained_days=sum(x["unexplained_days"] for x in records),
        caveat="Conditional on collected historical listings/end dates, not proof of an independently exhaustive all-time exchange registry. No-trade states do not imply observed or executable prices.",
    )
    (out / "daily_coverage.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    return result


def verify_dataset(root):
    """Explicit private-data integrity check, separate from verify_public.py."""
    import pyarrow.parquet as pq

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    seal = root / "research_seal.json"
    if seal.exists() and json.loads(seal.read_text())["manifest_sha256"] != digest(
        root / "manifest.json"
    ):
        raise ValueError("Changed sealed dataset manifest")
    rows = 0
    for item in manifest["partitions"]:
        path = root / f"year={item['year']}/data.parquet"
        if digest(path) != item["sha256"]:
            raise ValueError("Changed price partition: " + str(path))
        n = pq.ParquetFile(path).metadata.num_rows
        if n != item["rows"]:
            raise ValueError("Partition row count changed")
        rows += n
    for filename, key in [
        ("securities_verified.csv", "security_episodes_sha256"),
        ("no_trade_episodes.csv", "no_trade_intervals_sha256"),
    ]:
        if digest(root.parent / filename) != manifest[key]:
            raise ValueError("Changed universe/state input: " + filename)
    for name, pin in manifest.get("source_packet_sha256", {}).items():
        if Path(name).name != name:
            raise ValueError("Source path escape")
        if digest(root.parent / "provider" / name) != pin:
            raise ValueError("Changed raw evidence: " + name)
    if rows != manifest["rows"]:
        raise ValueError("Dataset rows differ")
    return dict(
        status="passed",
        partitions=len(manifest["partitions"]),
        rows=rows,
        security_and_state_inputs_verified=True,
        raw_evidence_verified=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root")
    for key in ["snapshot", "quotes", "output"]:
        p.add_argument("--" + key)
    args = vars(p.parse_args())
    dataset = args.pop("dataset_root")
    if dataset:
        result = verify_dataset(dataset)
    else:
        if any(x is None for x in args.values()):
            p.error("snapshot, quotes and output are required for census audit")
        result = audit(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
