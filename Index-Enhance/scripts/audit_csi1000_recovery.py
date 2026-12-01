"""Read-only inventory and recovery feasibility audit. Never writes recovered weights."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timezone
import hashlib
from html import unescape
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xlrd

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
BASE = PROJECT / "data/inception/20261125"
PUBLIC = PROJECT / "data/rebalance/20261125/public_archive"
START, END = "2014-10-31", "2026-11-25"
CODE = "000852"
OFFICIAL = "https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id="
ALIASES = {
    "001872": ("000022", "2018-12-26"),
    "001914": ("000043", "2019-12-16"),
    "302132": ("300114", "2025-02-17"),
    "601360": ("601313", "2018-02-28"),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def label(path):
    path = Path(path).resolve()
    return str(path.relative_to(WORKSPACE)) if path.is_relative_to(WORKSPACE) else str(path)


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def instrument(value):
    s = str(value).strip().removesuffix(".0")
    if re.fullmatch(r"(?:sh|sz)\.\d{6}", s):
        return s
    m = re.search(r"\d{6}", s.zfill(6))
    if m is None:
        return None
    code = m[0]
    return ("sh." if code[0] == "6" else "sz.") + code


def historical_id(value, day):
    inst = instrument(value)
    if inst is None:
        return None
    code = inst[-6:]
    if code in ALIASES and day < ALIASES[code][1]:
        return instrument(ALIASES[code][0])
    return inst


def read_book(path):
    if Path(path).suffix.lower() == ".xls":
        book = xlrd.open_workbook(str(path), on_demand=True)
        return [(s.name, [s.row_values(i) for i in range(s.nrows)]) for s in book.sheets()]
    result = []
    with ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            strings = ["".join(t.text or "" for t in x.findall(".//{*}t"))
                       for x in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("{*}si")]
        rel = {x.get("Id"): x.get("Target") for x in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        for sheet in ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet"):
            target = rel[sheet.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            rows = []
            for row in ET.fromstring(z.read(target)).findall(".//{*}row"):
                cells = {}
                for c in row.findall("{*}c"):
                    letters = re.match(r"[A-Z]+", c.get("r", "A1"))[0]
                    col = 0
                    for ch in letters:
                        col = 26 * col + ord(ch) - 64
                    value = c.findtext("{*}v")
                    if c.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in c.findall(".//{*}t"))
                    elif c.get("t") == "s" and value is not None:
                        value = strings[int(value)]
                    cells[col - 1] = "" if value is None else value
                rows.append([cells.get(i, "") for i in range(max(cells, default=-1) + 1)])
            result.append((sheet.get("name"), rows))
    return result


def read_changes(path):
    values = {"add": set(), "remove": set()}
    if path.suffix in {".xls", ".xlsx"}:
        for name, rows in read_book(path):
            if name.strip() not in {"调入", "调出"}:
                continue
            action = "add" if name.strip() == "调入" else "remove"
            for row in rows:
                if len(row) >= 3 and str(row[0]).strip().removesuffix(".0").zfill(6) == CODE:
                    values[action].add(instrument(row[2]))
    else:
        text = subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)
        pieces = re.split(r"中证\s*1000\s*指数\s*(?:样本)?调整名单\s*[：:]?", text, maxsplit=1)
        if len(pieces) != 2:
            raise ValueError(f"No CSI 1000 section in {path}")
        body = re.split(r"^\s*(?:沪深|中证)\s*(?:[A0-9]\w*)\s*指数\s*(?:样本调整|备选)名单",
                        pieces[1], maxsplit=1, flags=re.M)[0]
        for line in body.splitlines():
            pair = re.findall(r"(?<!\d)\d{6}(?!\d)", line)
            if len(pair) == 2:
                values["remove"].add(instrument(pair[0]))
                values["add"].add(instrument(pair[1]))
    if len(values["add"]) != 100 or len(values["remove"]) != 100 or None in values["add"] | values["remove"]:
        raise ValueError(f"Unexpected published constituent changes in {path}")
    return values


class Inventory:
    def __init__(self, sessions):
        self.rows, self.views, self.assets = [], {}, {}
        self.sessions = sessions
        archive = json.loads((PUBLIC / "manifest.json").read_bytes())
        self.raw_origins = {x.get("archive_url", ""): PUBLIC / x["path"] for x in archive["weight_workbooks"]}

    def add(self, path, source, day, codes, weights=None, layer="raw", official=False, reference="close", url=""):
        if day and not START <= day <= END:
            return
        path = Path(path)
        self.assets[label(path)] = path
        ids = pd.Series([instrument(x) for x in codes], dtype="object")
        historical = pd.Series([historical_id(x, day) for x in codes], dtype="object") if day else ids
        w = pd.Series(weights, dtype=float) if weights is not None else pd.Series(np.nan, index=ids.index)
        total = float(w.sum()) if weights is not None else None
        good_weights = weights is not None and len(w) == len(ids) and bool((np.isfinite(w) & w.gt(0)).all())
        complete_members = len(ids) == 1000 and ids.notna().all() and ids.nunique() == 1000
        complete_weights = bool(complete_members and good_weights and abs(total - 100) <= .5)
        key = f"{layer}|{source}|{label(path)}|{day or 'date_unresolved'}"
        if key in self.views:
            raise ValueError(f"Repeated inventory key {key}")
        self.views[key] = pd.DataFrame({"instrument_id": historical, "raw_id": ids, "weight_pct": w})
        original = path if layer == "raw" else BASE / url if url.startswith("source/") else self.raw_origins.get(url)
        self.rows.append({
            "snapshot_id": key, "data_date": day, "source": source, "layer": layer,
            "original_file": label(path), "source_url": url, "reference": reference,
            "original_source_file": label(original) if original is not None else None,
            "original_source_file_resolved": original is not None and original.is_file(),
            "issuer_origin_confirmed": official, "rows": len(ids), "unique_stocks": ids.nunique(),
            "duplicate_stock_rows": int(ids.duplicated().sum()),
            "historical_identity_collisions": int(historical.duplicated().sum()),
            "historical_code_mapping_rows": int(ids.ne(historical).sum()),
            "invalid_stock_rows": int(ids.isna().sum()),
            "weight_missing_rows": int(w.isna().sum()),
            "weight_nonpositive_rows": int(w.le(0).sum()),
            "weight_nonfinite_rows": int((~np.isfinite(w)).sum()),
            "weight_sum_pct": total, "membership_complete": bool(complete_members),
            "weight_complete": complete_weights, "date_is_exchange_session": day in self.sessions if day else None,
            "historical_codes_unique_after_documented_mapping": bool(historical.nunique() == 1000 and len(ids) == 1000),
        })


def inventory_snapshots(sessions):
    inv = Inventory(sessions)
    main = json.loads((BASE / "manifest.json").read_bytes())
    for path in sorted((BASE / "source/dolt").glob("000852*.json")):
        payload = json.loads(path.read_bytes())
        for row in payload.get("rows", []):
            entries = json.loads(row["data"]) if isinstance(row["data"], str) else row["data"]
            if int(row["n"]) != len(entries):
                raise ValueError(f"Dolt n disagrees with contents: {path}")
            inv.add(path, "DoltHub raw ts_index_weight", row["trade_date"], [x[0] for x in entries], [x[1] for x in entries],
                    url=main["dolt_sources"][str(path.relative_to(BASE))]["url"])
    path = BASE / "source/juyuan_public_history/zz1000-weight-snapshots.parquet"
    raw = pd.read_parquet(path)
    for day, rows in raw.groupby("EndDate"):
        inv.add(path, "GitHub archived Juyuan raw", str(day), rows.SecuCode.tolist(), (100 * rows.weight_raw).tolist(),
                url=main["public_research_supplement"]["project_url"])
    manifest = json.loads((PUBLIC / "manifest.json").read_bytes())
    workbook_urls = {str((PUBLIC / x["path"]).resolve()): x.get("archive_url", "") for x in manifest["weight_workbooks"]}
    books = [p for p in (PUBLIC / "weights").rglob("*.xls") if p.name.startswith(CODE)]
    books += list((PROJECT / "data/snapshots").glob("*/raw/000852/weights.xls"))
    books += [BASE / "source/official-data-service/000852-current-closeweight.xls"]
    books += [WORKSPACE / "Index-Build/data/benchmark_v1/official_weights/000852-20261030.xls"]
    for path in sorted(set(books)):
        direct = "snapshots" in path.parts or "official-data-service" in path.parts or "Index-Build" in path.parts
        source = "CSI website direct workbook" if direct else "CSI-format workbook in third-party archive"
        for _, rows in read_book(path):
            if len(rows) < 2:
                continue
            header = [re.sub(r"\s+", "", str(v)).lower() for v in rows[0]]
            wi = next((i for i, x in enumerate(header) if "weight" in x and "%" in x), None)
            ci = next((i for i, x in enumerate(header) if "constituentcode" in x), None)
            if wi is None or ci is None:
                continue
            data = [r for r in rows[1:] if len(r) > wi and str(r[0]).strip()]
            days = {str(r[0]).strip().removesuffix(".0") for r in data}
            if len(days) != 1:
                raise ValueError(f"Mixed dates in {path}")
            s = next(iter(days));day = date.fromisoformat(s).isoformat() if "-" in s else datetime.strptime(s, "%Y%m%d").date().isoformat()
            inv.add(path, source, day, [r[ci] for r in data], [r[wi] for r in data], official=direct,
                    url=workbook_urls.get(str(path.resolve()), "https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/closeweight/000852closeweight.xls"))
    for name in ["weight_observations.parquet", "complete_weight_snapshots.parquet"]:
        path = BASE / name
        frame = pd.read_parquet(path, filters=[("index_code", "==", CODE)])
        for (day, source), rows in frame.groupby(["weight_as_of", "source"]):
            inv.add(path, source, day, rows.stock_code.tolist(), rows.weight_pct.tolist(), layer=name.removesuffix(".parquet"),
                    url=str(rows.source_path.iloc[0]))
    for path in sorted((PUBLIC / "membership/yfiua/1000").glob("*.csv")):
        frame = pd.read_csv(path, dtype=str)
        inv.add(path, "GitHub monthly membership only; exact date unresolved", None, frame.Symbol.tolist(), reference="month_label_" + path.stem,
                url="https://github.com/yfiua/index-constituents")
    for path in (PROJECT / "data/snapshots").glob("*/raw/000852/constituents.xls"):
        rows = read_book(path)[0][1]
        day = datetime.strptime(str(rows[1][0]), "%Y%m%d").date().isoformat()
        inv.add(path, "CSI website current constituents", day, [r[4] for r in rows[1:]], official=True, reference="membership_only")
    return inv


def regular_baseline(sessions, selected):
    old = pd.read_csv(BASE / "replication/official_regular_review_coverage.csv", dtype=str).fillna("")
    old = old.loc[old.index_code.eq(CODE)]
    expected_changes = pd.read_csv(BASE / "replication/official_regular_review_changes.csv", dtype=str)
    records, changes, members, inputs = [], [], {}, []
    dates = sorted(selected)
    for row in old.itertuples(index=False):
        path = BASE / "source/regular-rebalances" / (row.notice_id + ".json")
        payload = json.loads(path.read_bytes())["data"]
        text = re.sub(r"\s+", "", unescape(re.sub(r"<[^>]+>", "", payload["content"])))
        match = re.search(r"(20\d{2})年(\d{1,2})月(\d{1,2})日(收(?:市|盘)后生效|调整)", text)
        if not match:
            raise ValueError(f"No effective-date text in {path}")
        quoted = date(*map(int, match.groups()[:3])).isoformat()
        effective = sessions[bisect_right(sessions, quoted)] if match[4] != "调整" else quoted
        if effective != row.effective_date or effective not in sessions:
            raise ValueError(f"Date mismatch for {path}")
        prior = dates[bisect_left(dates, effective)-1]
        anchor = dates[bisect_left(dates, effective)]
        before, after = set(selected[prior].instrument_id), set(selected[anchor].instrument_id)
        additions, removals, member_status = None, None, "published_changes_missing"
        declared = None
        inputs.append(path)
        if row.appendix_filename:
            annex = BASE / "source/regular-rebalances" / row.appendix_filename
            values = read_changes(annex)
            inputs.append(annex)
            additions, removals = values["add"], values["remove"]
            saved = expected_changes.loc[expected_changes.index_code.eq(CODE) & expected_changes.effective_date.eq(effective)]
            for action in ("add", "remove"):
                if set(saved.loc[saved.action.eq(action), "instrument_id"]) != values[action]:
                    raise ValueError(f"Previously parsed annex disagrees with raw contents: {annex}")
            declared = (before - removals) | additions
            if effective == "2019-12-16":
                declared = (declared - {"sz.000043"}) | {"sz.001914"}
            if len(declared) != 1000 or not removals <= before or additions & before:
                raise ValueError(f"Invalid published basket replay on {effective}")
            member_status = "published_changes_replayed_match_anchor" if declared == after else "published_changes_replayed_anchor_disagreement"
            members[effective] = declared
            changes.extend({"effective_date": effective, "action": action, "instrument_id": inst,
                            "origin": "official_announcement", "notice_id": row.notice_id}
                           for action, stocks in values.items() for inst in sorted(stocks))
        records.append({
            "effective_date": effective, "adjustment_type": "定期调整", "announcement_date": payload["publishDate"],
            "notice_id": row.notice_id, "official_announcement_source": OFFICIAL + row.notice_id,
            "official_announcement_file": label(path), "quoted_effective_text": match[0],
            "effective_date_basis": "next_exchange_session_after_announced_close" if match[4] != "调整" else "announced_effective_trading_date",
            "csi1000_specific_change_appendix_available": bool(row.appendix_filename),
            "added_stocks": None if additions is None else json.dumps(sorted(additions)),
            "removed_stocks": None if removals is None else json.dumps(sorted(removals)),
            "added_count": None if additions is None else len(additions), "removed_count": None if removals is None else len(removals),
            "membership_status": member_status, "declared_effective_members": None if declared is None else len(declared),
            "prior_snapshot_date": prior, "anchor_snapshot_date": anchor,
            "observed_added_candidates": json.dumps(sorted(after - before)),
            "observed_removed_candidates": json.dumps(sorted(before - after)),
            "observed_difference_is_official_change_list": False,
            "declared_only_stocks": json.dumps(sorted(declared - after)) if declared is not None else None,
            "anchor_only_stocks": json.dumps(sorted(after - declared)) if declared is not None else None,
            "documented_security_code_change": json.dumps({"effective_date": effective, "old": "sz.000043", "new": "sz.001914",
                "evidence": label(BASE / "source/regular-rebalances/2019-12-16-code-change.pdf")}) if effective == "2019-12-16" else None,
        })
    result = pd.DataFrame(records).sort_values("effective_date").reset_index(drop=True)
    if len(result) != 24 or not result.effective_date.is_unique:
        raise ValueError("Unexpected regular-review baseline")
    return result, pd.DataFrame(changes), members, inputs


def local_temporary_candidates(cached):
    found, inputs = {}, []
    if cached.is_dir():
        for path in sorted(cached.glob("page-*.json")):
            inputs.append(path)
            for row in json.loads(path.read_bytes())["data"]:
                if "中证1000" in row["title"] and row.get("theme") == "指数调样" and START <= row["publishDate"] <= END:
                    found[str(row["id"])] = row
    regular_ids = set(pd.read_csv(BASE / "replication/official_regular_review_coverage.csv", dtype=str).notice_id)
    records = []
    for key, row in found.items():
        if key in regular_ids:
            continue
        records.append({"notice_id": key, "announcement_date": row["publishDate"], "title": row["title"],
                        "adjustment_type": "临时调整候选" if "不实施" not in row["title"] else "撤销候选调整的通知",
                        "effective_date": None, "official_announcement_source": OFFICIAL + key,
                        "added_stocks": None, "removed_stocks": None,
                        "status": "catalogue_only_effective_date_not_verified",
                        "included_in_adjustment_denominator": False})
    columns = ["notice_id", "announcement_date", "title", "adjustment_type", "effective_date",
               "official_announcement_source", "added_stocks", "removed_stocks", "status", "included_in_adjustment_denominator"]
    return pd.DataFrame(records, columns=columns).sort_values("announcement_date"), inputs


def observed_transitions(baseline, selected):
    records = []
    prior = None
    for day, frame in sorted(selected.items()):
        if prior is not None:
            old = set(selected[prior].instrument_id)
            current = set(frame.instrument_id)
            reviews = baseline.loc[baseline.effective_date.gt(prior) & baseline.effective_date.le(day), "effective_date"].tolist()
            records.append({"previous_snapshot_date": prior, "current_snapshot_date": day,
                            "added_count": len(current - old), "removed_count": len(old - current),
                            "observed_added": json.dumps(sorted(current - old)),
                            "observed_removed": json.dumps(sorted(old - current)),
                            "regular_effective_dates_between": json.dumps(reviews),
                            "nonregular_membership_change_window": bool(current != old and not reviews),
                            "actual_effective_date": None,
                            "snapshot_date_is_not_assumed_effective_date": True})
        prior = day
    return pd.DataFrame(records)


def price_and_action_checks(baseline, baskets, selected, reference_path):
    windows = {}
    all_days = set()
    sessions = pd.read_csv(BASE / "calendar.csv", dtype=str).trade_date.tolist()
    for event in baseline.itertuples(index=False):
        target, anchor = event.effective_date, event.anchor_snapshot_date
        days = sessions[bisect_left(sessions, target):bisect_right(sessions, anchor)]
        members = baskets.get(target, set(selected[anchor].instrument_id))
        windows[target] = (anchor, days, members)
        all_days.update(days)
    parts, inputs = [], []
    root = WORKSPACE / "A-Share/data/processed/daily_qfq_rebuilt_v1/daily"
    columns = ["trade_date", "instrument_id", "source", "close", "pre_close", "trade_status", "observed_trade", "qfq_status", "qfq_return_1d"]
    for year in sorted({day[:4] for day in all_days}):
        path = root / f"year={year}/data.parquet"
        inputs.append(path)
        days = [date.fromisoformat(d) for d in sorted(all_days) if d.startswith(year)]
        frame = pd.read_parquet(path, columns=columns, filters=[("trade_date", "in", days), ("canonical_security_day", "==", True)])
        frame["trade_date"] = frame.trade_date.astype(str)
        # Documented vendor alias already used by the project's existing price audit.
        alias = frame.instrument_id.eq("sh.601360") & frame.trade_date.lt("2018-02-28")
        frame.loc[alias, "instrument_id"] = "sh.601313"
        parts.append(frame)
    quotes = pd.concat(parts, ignore_index=True)
    if quotes.duplicated(["trade_date", "instrument_id"]).any():
        raise ValueError("Non-unique canonical prices in the audit window")
    quotes = quotes.set_index(["trade_date", "instrument_id"])
    # Cross-check only, using a quote archive downloaded during the earlier source survey.
    quotes["reference_close"] = np.nan
    quotes["reference_pre_close"] = np.nan
    if reference_path.is_file():
        identifiers_path = BASE / "source/juyuan_public_history/zz1000-weight-snapshots.parquet"
        identifiers = pd.read_parquet(identifiers_path, columns=["InnerCode", "SecuCode"]).drop_duplicates()
        if not identifiers.InnerCode.is_unique:
            raise ValueError("Ambiguous archived quote security identifiers")
        reference = pd.read_parquet(reference_path, filters=[("TradingDay", "in", [date.fromisoformat(d) for d in sorted(all_days)])])
        reference = reference.merge(identifiers, on="InnerCode", how="left", validate="many_to_one")
        reference = reference.loc[reference.SecuCode.notna()].copy()
        reference["trade_date"] = reference.TradingDay.astype(str)
        reference["instrument_id"] = [historical_id(c, d) for c, d in zip(reference.SecuCode, reference.trade_date)]
        if reference.duplicated(["trade_date", "instrument_id"]).any():
            raise ValueError("Duplicate cross-provider historical quote keys")
        reference = reference.set_index(["trade_date", "instrument_id"])
        quotes["reference_close"] = reference.ClosePrice.reindex(quotes.index)
        quotes["reference_pre_close"] = reference.PrevClosePrice.reindex(quotes.index)
        inputs.extend([reference_path, identifiers_path])
    ca_path = WORKSPACE / "Index-Build/data/benchmark_v1/gbbq-b3ee45bdb73a480a.parquet"
    inputs.append(ca_path)
    actions = pd.read_parquet(ca_path)
    actions["event_date"] = pd.to_datetime(actions.datetime.astype(str), format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d")
    actions["instrument_id"] = actions.market.map({0: "sz.", 1: "sh."}) + actions.code
    actions = actions.loc[actions.event_date.between(START, END)].drop_duplicates()
    details, summary, action_rows = [], [], []
    for target, (anchor, days, members) in windows.items():
        index = pd.MultiIndex.from_product([days, sorted(members)], names=["trade_date", "instrument_id"])
        view = quotes.reindex(index).reset_index()
        view["positive_close"] = np.isfinite(view.close) & view.close.gt(0)
        view["row_present"] = view.source.notna()
        view["halted"] = view.trade_status.eq(0)
        view["unpriced_halt"] = view.halted & ~view.positive_close
        view["unpriced_other"] = ~view.halted & ~view.positive_close
        view["return_chain_issue"] = view.observed_trade.eq(True) & (~view.qfq_status.eq("linked") | view.qfq_return_1d.isna())
        view["cross_close_available"] = view.reference_close.gt(0)
        view["cross_close_mismatch"] = view.cross_close_available & view.positive_close & view.close.sub(view.reference_close).abs().gt(.011)
        view["cross_reference_mismatch"] = view.reference_pre_close.gt(0) & view.pre_close.gt(0) & view.pre_close.sub(view.reference_pre_close).abs().gt(.011)
        counts = view.groupby("instrument_id").agg(
            observed_quote_rows=("row_present", "sum"), positive_close_sessions=("positive_close", "sum"),
            halted_sessions=("halted", "sum"), unpriced_halt_sessions=("unpriced_halt", "sum"),
            unpriced_other_sessions=("unpriced_other", "sum"), return_chain_issues=("return_chain_issue", "sum"),
            cross_provider_close_rows=("cross_close_available", "sum"), cross_provider_close_mismatches=("cross_close_mismatch", "sum"),
            cross_provider_reference_mismatches=("cross_reference_mismatch", "sum"))
        endpoints = view.loc[view.trade_date.isin({target, anchor})].groupby("instrument_id").positive_close.all()
        counts["both_endpoints_priced"] = endpoints
        counts["expected_sessions"] = len(days)
        counts["effective_date"] = target
        counts["anchor_snapshot_date"] = anchor
        counts["basket_basis"] = "official_changes_replayed" if target in baskets else "later_snapshot_proxy_only"
        details.extend(counts.reset_index().to_dict("records"))
        window_actions = actions.loc[actions.event_date.between(target, anchor) & actions.instrument_id.isin(members)].copy()
        window_actions["effective_date"] = target
        window_actions["anchor_snapshot_date"] = anchor
        window_actions["cash_distribution_candidate"] = window_actions.category.eq(1) & window_actions.hongli_panqianliutong.gt(0)
        window_actions["bonus_candidate"] = window_actions.category.eq(1) & window_actions.songgu_qianzongguben.gt(0)
        window_actions["rights_candidate"] = window_actions.category.eq(1) & window_actions.peigu_houzongguben.gt(0)
        window_actions["other_structure_record"] = window_actions.category.ne(1)
        window_actions["confirmed_index_adjusted_share_change"] = False
        action_rows.extend(window_actions.to_dict("records"))
        summary.append({"effective_date": target, "price_checked_constituents": len(members),
                        "price_expected_stock_sessions": len(view), "price_unobserved_stock_sessions": int((~view.row_present).sum()),
                        "price_missing_close_stock_sessions": int((~view.positive_close).sum()),
                        "price_unpriced_halt_stock_sessions": int(view.unpriced_halt.sum()),
                        "price_unpriced_other_stock_sessions": int(view.unpriced_other.sum()),
                        "price_constituents_with_both_endpoints": int(endpoints.sum()),
                        "price_return_chain_issues": int(view.return_chain_issue.sum()),
                        "cross_provider_close_rows": int(view.cross_close_available.sum()),
                        "cross_provider_close_mismatches": int(view.cross_close_mismatch.sum()),
                        "cross_provider_reference_mismatches": int(view.cross_reference_mismatch.sum()),
                        "corporate_action_records": len(window_actions),
                        "cash_distribution_records": int(window_actions.cash_distribution_candidate.sum()),
                        "bonus_records": int(window_actions.bonus_candidate.sum()),
                        "rights_records": int(window_actions.rights_candidate.sum()),
                        "other_structure_records": int(window_actions.other_structure_record.sum()),
                        "corporate_action_archive_exhaustive": False,
                        "index_adjusted_share_history_available": False,
                        "historical_categorized_free_float_available": False})
    return pd.DataFrame(summary), pd.DataFrame(details), pd.DataFrame(action_rows), inputs


def coverage_matrix(baseline, inv, price_checks):
    inventory = pd.DataFrame(inv.rows)
    chosen = inventory.loc[inventory.layer.eq("complete_weight_snapshots")]
    rows, distances = [], []
    sessions = pd.read_csv(BASE / "calendar.csv", dtype=str).trade_date.tolist()
    for event in baseline.itertuples(index=False):
        day, anchor = event.effective_date, event.anchor_snapshot_date
        exact = inventory.loc[inventory.layer.eq("raw") & inventory.data_date.eq(day) & inventory.weight_complete]
        official = exact.loc[exact.issuer_origin_confirmed]
        anchor_rows = chosen.loc[chosen.data_date.eq(anchor)]
        has_anchor = not anchor_rows.empty and bool(anchor_rows.weight_complete.all())
        if not exact.empty:
            category = "A"
            confirmed = not official.empty
            category_status = "confirmed_issuer_snapshot" if confirmed else "candidate_third_party_csi_format_provenance_pending"
        elif has_anchor:
            category, confirmed, category_status = "B", True, "later_complete_snapshot_reconstruction_candidate"
        elif event.declared_effective_members == 1000:
            category, confirmed, category_status = "C", True, "membership_only_adjusted_shares_required"
        else:
            category, confirmed, category_status = "D", True, "neither_effective_membership_nor_weight_anchor"
        rows.append({**event._asdict(), "coverage_class": category,
                     "class_evidence_confirmed": confirmed, "class_status": category_status,
                     "complete_same_day_snapshot_present": not exact.empty,
                     "same_day_issuer_origin_confirmed": not official.empty,
                     "audited_weight_reference": "effective_day_close",
                     "benchmark_start_reference_required": "effective_day_open_reference",
                     "official_open_reference_price_check": "unverified",
                     "anchor_calendar_days_after_effective": (date.fromisoformat(anchor) - date.fromisoformat(day)).days,
                     "anchor_trading_sessions_after_effective": bisect_left(sessions, anchor) - bisect_left(sessions, day),
                     "known_regular_events_between": int(baseline.effective_date.gt(day).mul(baseline.effective_date.le(anchor)).sum()),
                     "temporary_event_check": "unverified_incomplete_event_inventory",
                     "issuance_effectiveness_check": "unverified_structure_records_are_not_index_effectiveness",
                     "stock_split_reverse_split_check": "unverified_no_complete_index_action_log",
                     "merger_delisting_disposition_check": "unverified_no_complete_index_disposition_log",
                     "adjusted_share_change_check": "unverified_no_index_specific_share_history",
                     "publication_timestamp_check": "unverified",
                     "reconstruction_executed": False, "ready_to_reconstruct": False,
                     "reconstructed_weights_created": 0})
        for snap in inv.rows:
            s = snap["data_date"]
            if s:
                distances.append({"effective_date": day, "snapshot_id": snap["snapshot_id"], "snapshot_date": s,
                                  "calendar_day_distance": (date.fromisoformat(s) - date.fromisoformat(day)).days,
                                  "trading_session_distance": bisect_left(sessions, s) - bisect_left(sessions, day),
                                  "weight_complete": snap["weight_complete"], "layer": snap["layer"]})
    return pd.DataFrame(rows).merge(price_checks, on="effective_date", validate="one_to_one"), pd.DataFrame(distances)


def share_input_inventory(price_inputs):
    records = []
    paths = [BASE / "source/juyuan_public_history/zz1000-weight-snapshots.parquet", *price_inputs]
    for path in sorted(set(p for p in paths if p.suffix == ".parquet")):
        fields = pq.ParquetFile(path).schema_arrow.names
        if "float_shares_est" in fields:
            meaning = "Estimated tradable shares; not historical index adjusted shares or categorized free float"
        elif "hongli_panqianliutong" in fields:
            meaning = "Market corporate-action and share-structure records; no index-specific share effectiveness or inclusion tiers"
        else:
            meaning = "Archived weights or quotes; no historical CSI 1000 adjusted-share fields"
        records.append({"source_file": label(path), "fields": json.dumps(fields),
                        "historical_csi1000_adjusted_shares": False,
                        "historical_csi1000_categorized_free_float": False, "assessment": meaning})
    sample = BASE / "source/official-data-service/sample_schema.json"
    if sample.is_file():
        records.append({"source_file": label(sample), "fields": "Shares in Index; Categorized Inclusion Factor; Cap Factor",
                        "historical_csi1000_adjusted_shares": False, "historical_csi1000_categorized_free_float": False,
                        "assessment": "CSI 300 service samples only; must not substitute for CSI 1000 or for earlier dates"})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, default=Path("/tmp/index-weights-public-20261126/csi_official_catalog"))
    parser.add_argument("--reference-quotes", type=Path, default=Path("/tmp/index-weights-public-20261126/zz1000-public-daily-quotes.parquet"))
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise SystemExit("Use a new output directory; the audit does not overwrite prior results")
    if (PROJECT / "data").resolve() == out or (PROJECT / "data").resolve() in out.parents:
        raise SystemExit("Audit output must be outside the existing data directory")
    out.mkdir(parents=True)
    protected = {label(p): digest(p) for p in (PROJECT / "data").rglob("*") if p.is_file()}
    dump(out / "protected_data_before.json", protected)
    sessions = pd.read_csv(BASE / "calendar.csv", dtype=str).trade_date.tolist()
    selected_frame = pd.read_parquet(BASE / "complete_weight_snapshots.parquet", filters=[("index_code", "==", CODE)])
    selected = dict(tuple(selected_frame.groupby("weight_as_of")))
    print("Reading raw and selected snapshot contents", flush=True)
    inv = inventory_snapshots(sessions)
    baseline, changes, baskets, inputs = regular_baseline(sessions, selected)
    temporary, catalogue_inputs = local_temporary_candidates(args.catalogue)
    transitions = observed_transitions(baseline, selected)
    print("Checking daily prices and corporate-action records for 24 windows", flush=True)
    prices, price_details, actions, price_inputs = price_and_action_checks(baseline, baskets, selected, args.reference_quotes)
    coverage, distances = coverage_matrix(baseline, inv, prices)
    pd.DataFrame(inv.rows).to_csv(out / "snapshot_inventory.csv", index=False)
    baseline.to_csv(out / "adjustment_baseline.csv", index=False)
    changes.to_csv(out / "official_added_removed.csv", index=False)
    temporary.to_csv(out / "temporary_adjustment_candidates.csv", index=False)
    transitions.to_csv(out / "observed_membership_transitions.csv", index=False)
    coverage.to_csv(out / "adjustment_coverage_matrix.csv", index=False)
    distances.to_csv(out / "snapshot_event_distances.csv", index=False)
    price_details.to_csv(out / "stock_price_readiness.csv", index=False)
    actions.to_csv(out / "corporate_action_candidates.csv", index=False)
    share_input_inventory(price_inputs).to_csv(out / "adjusted_share_input_inventory.csv", index=False)
    # Read-only structural comparison between all archived raw views and the selected snapshot.
    comparisons = []
    for row in inv.rows:
        day = row["data_date"]
        if row["layer"] != "raw" or not row["weight_complete"] or day not in selected:
            continue
        view = inv.views[row["snapshot_id"]]
        if view.instrument_id.duplicated().any():
            continue
        canonical = selected[day].set_index("instrument_id").weight_pct
        offered = view.set_index("instrument_id").weight_pct
        common = canonical.index.intersection(offered.index)
        difference = (canonical.loc[common] - offered.loc[common]).abs()
        comparisons.append({"snapshot_id": row["snapshot_id"], "data_date": day, "common_constituents": len(common),
                            "selected_only_constituents": len(canonical.index.difference(offered.index)),
                            "raw_only_constituents": len(offered.index.difference(canonical.index)),
                            "max_weight_difference_percentage_points": float(difference.max()),
                            "sum_absolute_weight_difference_percentage_points": float(difference.sum())})
    pd.DataFrame(comparisons).to_csv(out / "raw_selected_comparisons.csv", index=False)
    source_inputs = set(inputs + catalogue_inputs + price_inputs + list(inv.assets.values()))
    source_inputs |= {BASE / "calendar.csv", BASE / "manifest.json", BASE / "historical_security_code_corrections.csv",
                      BASE / "replication/official_regular_review_coverage.csv", BASE / "replication/official_regular_review_changes.csv",
                      BASE / "source/regular-rebalances/2019-12-16-code-change.pdf",
                      BASE / "source/official-data-service/sample_schema.json"}
    receipts = {label(p): {"sha256": digest(p), "bytes": p.stat().st_size} for p in sorted(source_inputs)}
    after = {label(p): digest(p) for p in (PROJECT / "data").rglob("*") if p.is_file()}
    if protected != after:
        raise RuntimeError("Existing project data changed during the inventory")
    dump(out / "protected_data_after.json", after)
    summary = {
        "scope": {"index_code": CODE, "start": START, "cutoff": END, "regular_events": len(baseline),
                  "all_temporary_events_verified": False, "initial_date_is_not_a_rebalance": True},
        "audit_only": True, "reconstruction_executed": False, "existing_data_files_unchanged": len(protected),
        "raw_snapshot_views": sum(x["layer"] == "raw" for x in inv.rows),
        "selected_complete_snapshot_dates": len(selected),
        "classification_counts": {c: int(coverage.coverage_class.eq(c).sum()) for c in "ABCD"},
        "class_A_confirmed": int((coverage.coverage_class.eq("A") & coverage.class_evidence_confirmed).sum()),
        "class_A_candidates_only": int((coverage.coverage_class.eq("A") & ~coverage.class_evidence_confirmed).sum()),
        "class_B_membership_status": coverage.loc[coverage.coverage_class.eq("B"), "membership_status"].value_counts().to_dict(),
        "ready_to_reconstruct": int(coverage.ready_to_reconstruct.sum()),
        "candidate_temporary_notices": len(temporary),
        "nonregular_membership_change_windows": int(transitions.nonregular_membership_change_window.sum()),
        "historical_price_crosscheck_archive_used": args.reference_quotes.is_file(),
        "corporate_action_candidates": len(actions),
        "input_receipts": receipts,
    }
    dump(out / "audit_manifest.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "input_receipts"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
