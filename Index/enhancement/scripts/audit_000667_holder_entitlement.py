"""Verify 000667's historical floating-holder share entitlement from CNINFO originals.

This narrowly scoped audit records share entitlement facts only. It does not
certify cash receipt, account-level fractional-share rounding, total wealth, or
the market's ex-rights reference convention.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from decimal import Decimal
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = BASE / "data/remaining-legacy-cninfo-originals-20261208-v1"
DEFAULT_OUTPUT = BASE / "data/private-000667-holder-entitlement-20261209-v1"
EXPECTED = {
    "CNI16360840": "2006-01-10",
    "CNI16448113": "2006-02-16",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_source(source: Path) -> dict:
    with (source / "document_receipts.csv").open(encoding="utf-8", newline="") as f:
        receipts = {r["article_code"]: r for r in csv.DictReader(f)}
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    docs = {}
    for code, notice_date in EXPECTED.items():
        r = receipts[code]
        if r["status"] != "CAPTURED":
            raise ValueError(f"{code} is not captured")
        raw_path = source / r["document_path"]
        raw_sha = sha256(raw_path.read_bytes())
        if raw_sha != r["document_sha256"] or raw_sha != manifest["files"][r["document_path"]]:
            raise ValueError(f"raw identity hash mismatch: {code}")
        text_path = source / "text" / f"{code}.txt"
        text_bytes = text_path.read_bytes()
        text_sha = sha256(text_bytes)
        if text_sha != r["text_sha256"] or text_sha != manifest["files"][f"text/{code}.txt"]:
            raise ValueError(f"text identity hash mismatch: {code}")
        text = text_bytes.decode("utf-8")
        if r["document_format"] not in ("HTML", "PDF"):
            raise ValueError(f"unexpected format: {code}")
        if notice_date not in r["document_url"]:
            raise ValueError(f"publication date identity mismatch: {code}")
        if not re.search(r"股票代码\s*[：:]\s*000667", text):
            raise ValueError(f"issuer code missing from {code}")
        docs[code] = {"receipt": r, "text": text, "raw_sha256": raw_sha, "text_sha256": text_sha}

    cash = re.sub(r"\s+", "", unicodedata.normalize("NFKC", docs["CNI16360840"]["text"]))
    if not all(x in cash for x in ["每10股派发现金股利人民币3.70元", "股权登记日为:2006年1月16日", "除息日为2006年1月17日"]):
        raise ValueError("cash event terms or dates did not match original")
    reform = re.sub(r"\s+", "", unicodedata.normalize("NFKC", docs["CNI16448113"]["text"]))
    required = [
        "流通股股东(含高管股)按每10股转增3.87股",
        "股份变更登记日:2006年2月17日",
        "转增股份的股份到账日:2006年2月20日",
        "流通股股东获转增股份上市交易日:2006年2月20日",
        "股票将于2006年2月20日复牌,当日公司股票不计算除权参考价",
        "每10股转增1.37股",
        "每10股转增2.50股",
        "合计向全体流通股股东每10股转增3.87股",
    ]
    if not all(x in reform for x in required):
        raise ValueError("reform holder terms or dates did not match original")
    parts = Decimal("1.37") + Decimal("2.50")
    if parts != Decimal("3.87"):
        raise ValueError("component arithmetic mismatch")
    return {
        "issuer": "sz000667",
        "issuer_name": "名流置业集团股份有限公司",
        "scope": "historical_actual_floating_holder_share_entitlement_only",
        "holder_entitlement_per_10_existing_floating_shares": {
            "capital_reserve_transfer_shares": "1.37",
            "surplus_reserve_transfer_shares": "2.50",
            "total_new_shares": "3.87",
            "arithmetic": "1.37 + 2.50 = 3.87",
            "eligible_holders": "all floating-share holders (including executive shares) registered on 2006-02-17",
            "record_date": "2006-02-17",
            "credited_date": "2006-02-20",
            "new_shares_first_listed_date": "2006-02-20",
        },
        "separate_cash_event": {
            "gross_cash_per_10_shares_yuan": "3.70",
            "record_date": "2006-01-16",
            "ex_date": "2006-01-17",
            "public_cash_transfer_date": "2006-01-17",
        },
        "quote_treatment_separate_from_holder_entitlement": {
            "resumption_date": "2006-02-20",
            "issuer_says_no_ex_rights_reference_price_calculated": True,
            "this_does_not_mean_zero_holder_share_entitlement": True,
        },
        "documents": [
            {"article_code": c, "format": d["receipt"]["document_format"],
             "publication_date": EXPECTED[c], "url": d["receipt"]["document_url"],
             "original_file": d["receipt"]["document_path"], "original_sha256": d["raw_sha256"],
             "extracted_text_sha256": d["text_sha256"]}
            for c, d in docs.items()
        ],
        "limitations": {
            "account_level_shares_or_fractional_rounding_certified": False,
            "individual_cash_receipt_certified": False,
            "full_historical_wealth_certified": False,
            "market_reference_or_price_adjustment_certified": False,
            "strategy_or_holdout_evaluation_performed": False,
        },
    }


def run(source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT) -> dict:
    if output.exists():
        raise FileExistsError(f"private output already exists: {output}")
    result = verify_source(source)
    output.mkdir(parents=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (output / "holder_entitlement.json").write_text(payload, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "scope": result["scope"],
        "source_manifest_sha256": sha256((source / "manifest.json").read_bytes()),
        "output_files": {"holder_entitlement.json": sha256(payload.encode("utf-8"))},
        "full_historical_wealth_certified": False,
        "strategy_test_state": "SEALED",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()
    result = run(args.source, args.output)
    print(json.dumps({"issuer": result["issuer"], "holder_shares_per_10": result["holder_entitlement_per_10_existing_floating_shares"], "files": len(result["documents"]), "wealth_certified": False}, ensure_ascii=False))
