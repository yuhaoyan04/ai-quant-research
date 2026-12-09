"""Synthetic public-test fixtures; never reads local historical evidence."""
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def synthetic_source(root: Path) -> Path:
    source = root / "source"
    (source / "original").mkdir(parents=True)
    (source / "text").mkdir()
    docs = {
        "CNI16360840": (
            "HTML", "2006-01-10", "股票代码：000667 每10股派发现金股利人民币3.70元 "
            "股权登记日为：2006年1月16日 除息日为2006年1月17日"),
        "CNI16448113": (
            "PDF", "2006-02-16", "股票代码：000667 流通股股东（含高管股）按每10 股转增3.87股 "
            "股份变更登记日：2006年2月17日 转增股份的股份到账日：2006年2月20日 "
            "流通股股东获转增股份上市交易日：2006年2月20日 "
            "股票将于2006年2月20日复牌，当日公司股票不计算除权参考价 "
            "全体流通股股东每10股转增1.37股 全体流通股股东每10股转增2.50股 "
            "合计向全体流通股股东每10股转增3.87股"),
    }
    receipts, files = [], {}
    for code, (fmt, day, text) in docs.items():
        raw = f"synthetic-original:{code}".encode()
        text_bytes = text.encode("utf-8")
        raw_name, text_name = f"original/{code}.bin", f"text/{code}.txt"
        (source / raw_name).write_bytes(raw)
        (source / text_name).write_bytes(text_bytes)
        raw_sha, text_sha = sha(raw), sha(text_bytes)
        files[raw_name], files[text_name] = raw_sha, text_sha
        receipts.append({
            "article_code": code, "status": "CAPTURED", "document_format": fmt,
            "document_path": raw_name,
            "document_url": f"https://example.invalid/{day}/{code}.{'html' if fmt == 'HTML' else 'PDF'}",
            "document_sha256": raw_sha, "text_sha256": text_sha,
            "pdf_url": f"https://example.invalid/{day}/{code}.PDF" if fmt == "PDF" else "",
            "pdf_sha256": raw_sha if fmt == "PDF" else "",
        })
    with (source / "document_receipts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(receipts[0]))
        writer.writeheader()
        writer.writerows(receipts)
    files["document_receipts.csv"] = sha((source / "document_receipts.csv").read_bytes())
    (source / "manifest.json").write_text(json.dumps({"files": files}, indent=2), encoding="utf-8")
    return source


def synthetic_decisions() -> pd.DataFrame:
    rows = [{"instrument_id": "sz.000667", "trade_date": "2006-02-20",
             "status": "CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS",
             "unambiguous_actual_bonus": None, "documents": 0,
             "cash_and_delivery_terms_still_required": True}]
    rows.extend({"instrument_id": f"sh.{600000+i:06d}", "trade_date": f"2006-03-{(i % 28)+1:02d}",
                 "status": "CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS",
                 "unambiguous_actual_bonus": None, "documents": 0,
                 "cash_and_delivery_terms_still_required": True} for i in range(188))
    return pd.DataFrame(rows)


def verified_proof(verifier, source: Path) -> dict:
    return verifier(source)
