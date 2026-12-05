"""Reviewed issuer terms for every remaining normal-stock research-period event.

All numbers below occur in the sealed primary PDFs. Published share bases,
not market price changes, determine treasury-share dilution.
"""

import json
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan
from quant_research.differential_actions import compact, ex_dates
from fit_rich_factor_study import write_json

OLD = ROOT / "data/processed/a_share_actions_v52"
P = ROOT / "data/processed/a_share_actions_v54"
SPECS = [
    ("sh.600600", "2023-07-14", "AN202307061592071824", 1.8, 0.0, ["1.80"], None),
    ("sh.601601", "2021-06-30", "AN202106211499157648", 1.3, 0.0, ["1.30"], None),
    (
        "sz.000157",
        "2023-07-21",
        "AN202307131592241885",
        0.32 * 8254035470 / 8677992236,
        0.0,
        ["8254035470", "8677992236", "3.2"],
        None,
    ),
    (
        "sz.000538",
        "2021-06-07",
        "AN202105271494301240",
        3.8490137,
        0.0,
        ["3.8490137"],
        None,
    ),
    (
        "sz.000581",
        "2020-06-24",
        "AN202006151385074457",
        1.1 * 993855700 / 1008950570,
        0.0,
        ["993855700", "1008950570", "11.00"],
        None,
    ),
    (
        "sz.000952",
        "2020-05-29",
        "AN202005211380054685",
        20066663.12 / 289661716,
        57333323 / 289661716,
        ["20066663.12", "289661716", "57333323"],
        None,
    ),
    (
        "sz.002876",
        "2021-04-23",
        "AN202104151485361024",
        0.196654,
        0.393309,
        ["0.196654", "0.393309"],
        "AN202104151485280656",
    ),
    (
        "sz.300657",
        "2021-07-13",
        "AN202107051501976443",
        0.0595573,
        0.1985244,
        ["0.0595573", "0.1985244"],
        None,
    ),
    (
        "sz.300773",
        "2021-05-17",
        "AN202105101490899639",
        779855042 / (779855042 + 20164958),
        0.0,
        ["779855042.00", "20164958.00", "10.000000"],
        None,
    ),
    (
        "sz.300896",
        "2024-04-29",
        "AN202404191630700655",
        2.3104823,
        0.3978445,
        ["2.3104823", "0.3978445"],
        None,
    ),
]


def run():
    if (P / "release.json").exists():
        raise RuntimeError("Additional corpus is frozen")
    P.mkdir(exist_ok=True)
    targets = pd.read_parquet(OLD / "targets.parquet")
    records = []
    for code, day, article, cash, bonus, required, date_article in SPECS:
        query = json.loads(
            (OLD / "queries" / f"{code.split('.')[1]}_{day}.json").read_text()
        )
        notice = next(n for n in query["notices"] if n["article_code"] == article)
        assert notice["notice_date"] < day
        text = (OLD / "text" / f"{article}.txt").read_text()
        s = compact(text)
        assert code.split(".")[1] in text and all(v in s for v in required)
        date_article = date_article or article
        date_text = (OLD / "text" / f"{date_article}.txt").read_text()
        assert day in ex_dates(date_text), (code, day, ex_dates(date_text))
        date_notice = next(
            n for n in query["notices"] if n["article_code"] == date_article
        )
        assert date_notice["notice_date"] < day
        row = targets.loc[
            targets.instrument_id.eq(code) & targets.trade_date.eq(day)
        ].iloc[0]
        expected = (row.previous_close - cash) / (1 + bonus)
        assert abs(expected - row.pre_close) <= 0.010001 + 2e-6 * abs(
            row.previous_close
        ), (code, expected, row.pre_close)
        meta = json.loads((OLD / "pdf" / f"{article}.json").read_text())
        assert meta["ok"] and digest(OLD / "pdf" / f"{article}.pdf") == meta["sha256"]
        records.append(
            dict(
                security_id=row.security_id,
                instrument_id=code,
                effective_date=day,
                notice_date=notice["notice_date"],
                source="reviewed_candidate_primary_pdf",
                article_code=article,
                pdf_sha256=meta["sha256"],
                pdf_url=meta["url"],
                cash=cash,
                bonus=bonus,
                reserve=0.0,
                rights=0.0,
                rights_price=0.0,
                expected_reference=expected,
                published_reference=row.pre_close,
                previous_close=row.previous_close,
                method="reviewed_primary_terms",
                snippet=";".join(required),
                document_link_review="Reviewed combined special dividend, published dilution base, Unicode arithmetic, or issuer correction; no market-gap estimation.",
                date_article_code=date_article,
                date_pdf_sha256=digest(OLD / "pdf" / f"{date_article}.pdf"),
            )
        )
    extra = pd.DataFrame(records)
    extra.to_parquet(P / "additional_actions.parquet", index=False)
    original = pd.read_parquet(OLD / "differential_actions.parquet")
    allrows = pd.concat([original, extra], ignore_index=True)
    assert not allrows.duplicated(["security_id", "effective_date"]).any()
    allrows.to_parquet(P / "differential_actions.parquet", index=False)
    write_json(
        P / "parse_manifest.json",
        dict(
            primary_corrections=len(allrows),
            additional=len(extra),
            parent_corpus_release_sha256=digest(OLD / "release.json"),
            source_sha256=digest(__file__),
            actions_sha256=digest(P / "differential_actions.parquet"),
            holdout_accessed=False,
        ),
    )
    print(
        "Full normal-stock candidate supplement",
        len(extra),
        "total primary corrections",
        len(allrows),
        flush=True,
    )


if __name__ == "__main__":
    run()
