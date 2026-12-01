"""Build a source-linked, date-only listing-status tape from archived disclosures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path
import re
import subprocess
import unicodedata

import pandas as pd
import requests

from download_research_delisting_notices import END, HEADERS, OUTPUT
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT
from stage_close1d_research_replay import DAILY, load_json
from build_minute_qfq import save_json


DECISION_TITLE = re.compile(r"(?:股票.{0,16}(?:(?:被|将)?终止上市|进入退市整理期)|"
                            r"收到.{0,32}终止.{0,10}上市决定|进入退市整理期(?:交易)?的公告|"
                            r"整理期(?:结束|届满).{0,12}摘牌|股票终止上市暨摘牌)")
EXCLUDE_TITLE = re.compile(r"可能|风险|提示|核查|事先告知|申请|听证|异议|工作函|监管函|暂停上市|"
                           r"债券|可转债|子公司|附属公司|参股|投资者|诉讼|异动|进展|征询|实施细则|业务规则|"
                           r"B股|Ｂ股|H股|Ｈ股|境外|转板|换股|吸收合并")
CLOSE_TITLE = re.compile(r"摘牌|整理期(?:结束|届满)|股票终止上市")
# CNINFO associates these notices with the acquiring A shares 002314 and 600649.
# The notices identify the removed B shares as 200053 and 900935 respectively.
OTHER_SECURITIES = {"1205061189", "1202873902"}
PAPER_DATE = r"(20\d{2})年(\d{1,2})月(\d{1,2})日"
CLOSE_PATTERNS = (re.compile(r"(?:摘牌日期|摘牌日)[：:为]" + PAPER_DATE),
                  re.compile(r"(?:将于|于|自)" + PAPER_DATE + r"(?:起|正式|被|在本所|由深交所|由上交所|由北交所|对其|予以|被深交所|被上交所|终止上市暨|终止上市并){0,6}摘牌"),
                  re.compile(r"(?:将于|于)" + PAPER_DATE + r"[^。；，、]{0,25}(?:予以|进行)摘牌"))


def decision_title(title):
    title = re.sub(r"\s+", "", unicodedata.normalize("NFKC", title)).upper()
    title = re.sub(r"股票(?:及|与|和|、)(?:可转换公司债券|可转债)", "股票", title)
    return "公告" in title and not EXCLUDE_TITLE.search(title) and bool(DECISION_TITLE.search(title))


def removal_date(text, published):
    condensed = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    dates = set()
    for expression in CLOSE_PATTERNS:
        for hit in expression.finditer(condensed):
            try:
                day = date(*(int(s) for s in hit.groups()))
            except ValueError:
                continue
            if -14 <= (day - published).days <= 45 and day <= END:
                dates.add(day)
    return next(iter(dates)) if len(dates) == 1 else None


def load_pdf(row, output, reuse):
    file = output / "notices" / f"{row.announcementId}.pdf"
    if not file.exists() and reuse is not None:
        cached = reuse / "notices" / file.name
        if cached.exists():
            file = cached
    if not file.exists():
        for _ in range(2):
            try:
                response = requests.get(row.source_url, timeout=18, headers=HEADERS)
                response.raise_for_status()
                if response.content.startswith(b"%PDF"):
                    file.write_bytes(response.content)
                    break
            except requests.RequestException:
                continue
        else:
            return row, None, None
    result = subprocess.run(["pdftotext", "-layout", str(file), "-"], capture_output=True, check=False)
    return row, removal_date(result.stdout.decode("utf-8", errors="replace"), row.published_date), sha256_file(file)


def removal_evidence(rows, output, reuse):
    records = []
    for row in rows.itertuples(index=False):
        record = load_pdf(row, output, reuse)
        records.append(record)
        if record[1] is not None:
            break
    return records


def research_securities():
    identities, last_dates = [], []
    for year in range(2010, END.year + 1):
        part = DAILY / f"daily/year={year}/data.parquet"
        rows = pd.read_parquet(part, columns=["instrument_id", "security_id", "trade_date", "observed_trade"])
        if not pd.to_datetime(rows.trade_date).dt.year.eq(year).all():
            raise ValueError(f"Unexpected dates in {part}")
        identities.append(rows[["instrument_id", "security_id"]].drop_duplicates())
        last_dates.append(rows.loc[rows.observed_trade].groupby("security_id").trade_date.max())
    names = pd.concat(identities).drop_duplicates()
    return names, pd.to_datetime(pd.concat(last_dates).groupby(level=0).max())


def main(output=OUTPUT, reuse=None):
    archives = load_json(output / "download_manifest.json")
    path = output / "announcements.parquet"
    if sha256_file(path) != archives["sha256"]:
        raise ValueError("Listing disclosure cache changed")
    if archives["end"] != str(END):
        raise ValueError("Expected a research-only announcement archive")
    notices = pd.read_parquet(path)
    names, last_dates = research_securities()
    names["secCode"] = names.instrument_id.str.split(".").str[1]
    if names.secCode.duplicated().any():
        raise ValueError("Announcement ticker could identify multiple securities")
    notices = notices.merge(names, on="secCode", validate="many_to_one")
    eligible = notices.loc[notices.title.map(decision_title) & ~notices.announcementId.astype(str).isin(OTHER_SECURITIES)].copy()
    venue = eligible.instrument_id.str[:2]
    mapped = eligible.orgId.fillna("")
    # Some companies issue both A and B share announcements. Their A-share code
    # must be present in the issuer record linked by CNINFO.
    compatible = ((venue.eq("sh") & mapped.str.startswith("gssh"))
                  | (venue.eq("sz") & mapped.str.startswith("gssz"))
                  | mapped.str.fullmatch(r"99\d+") | venue.eq("bj"))
    eligible = eligible.loc[compatible].sort_values(["published_date", "announcementId"])
    first = eligible.drop_duplicates("security_id")
    candidates = eligible.loc[eligible.title.str.contains(CLOSE_TITLE)].copy()
    # Prefer explicit removal notices over a generic decision, which may give
    # only the length of the trading period.
    candidates["priority"] = candidates.title.str.contains("摘牌").astype(int)
    candidates = candidates.sort_values(["priority", "published_date"], ascending=False).groupby("security_id").head(3)
    (output / "notices").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        parse = partial(removal_evidence, output=output, reuse=reuse)
        papers = [record for group in pool.map(parse, (f for _, f in candidates.groupby("security_id")))
                  for record in group]
    bindings = [{"security_id": r.security_id, "published_on": r.published_date, "closed_on": closed,
                 "source_url": r.source_url, "title": r.title, "pdf_sha256": digest}
                for r, closed, digest in papers]
    parsed = pd.DataFrame(bindings)
    dated = parsed.dropna(subset=["closed_on"]).sort_values("published_on")
    consensus = dated.groupby("security_id").closed_on.nunique()
    dated = dated.loc[dated.security_id.isin(consensus[consensus.eq(1)].index)].drop_duplicates("security_id")
    published = first.rename(columns={"published_date": "published_on"}).assign(closed_on=None, pdf_sha256=None)
    columns = ["security_id", "published_on", "closed_on", "source_url", "title", "pdf_sha256"]
    events = pd.concat([published[columns], dated[columns]], ignore_index=True)
    override_path = ROOT / "config/research_listing_exchange_notices.csv"
    official = pd.read_csv(override_path, dtype=str)
    official["published_on"] = pd.to_datetime(official.published_on).dt.date
    official["closed_on"] = pd.to_datetime(official.closed_on).dt.date
    official["pdf_sha256"] = None
    events = pd.concat([events, official[columns]], ignore_index=True)
    events = events.sort_values(["security_id", "published_on", "closed_on"]).drop_duplicates(columns[:4])
    event_closed = pd.to_datetime(events.closed_on)
    conflicts = events.loc[events.security_id.map(last_dates).ge(event_closed), "security_id"].unique()
    if len(conflicts):
        raise ValueError(f"Trading observed on or after a proposed removal date: {', '.join(sorted(conflicts))}")
    destination = output / "listing_notices.csv"
    events.to_csv(destination, index=False)
    parsed.to_parquet(output / "parsed_removal_evidence.parquet", index=False)
    save_json(output / "manifest.json", {"holdout_accessed": False, "input_sha256": archives["sha256"],
                                         "listing_notices_sha256": sha256_file(destination), "securities": int(events.security_id.nunique()),
                                         "announcements": len(events), "securities_with_explicit_closure": events.dropna(subset=["closed_on"]).security_id.nunique(),
                                         "exchange_overrides_sha256": sha256_file(override_path),
                                         "excluded_other_security_notice_ids": sorted(OTHER_SECURITIES),
                                         "closure_date_conflicts": sorted(consensus[consensus.gt(1)].index.tolist()),
                                         "start_inclusive": archives["start"],
                                         "end_inclusive": str(END)})
    print(load_json(output / "manifest.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    main(args.output, args.reuse)
