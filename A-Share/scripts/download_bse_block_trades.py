"""Archive the public daily block-trade report for the Beijing session audit."""

from __future__ import annotations

import json
import time

import pandas as pd
import requests

from build_minute_qfq import BASE, save_json, save_parquet
from quant_research.experiment_registry import sha256_file
from quant_research.forward_data import exclusive_lock


RAW = BASE / "bse_session_reference_v1/block_trades"
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FILTER = "(TRADE_DATE>='2021-11-15')(TRADE_DATE<='2026-11-25')"
FIELDS = ["SECUCODE", "TRADE_DATE", "VOLUME", "DEAL_AMT", "AVERAGE_PRICE"]
PARAMS = {"reportName": "RPT_BLOCKTRADE_STA", "columns": ",".join(FIELDS), "filter": FILTER,
          "pageSize": 500, "sortColumns": "TRADE_DATE,SECUCODE", "sortTypes": "-1,1", "source": "WEB", "client": "WEB"}


def parse_page(info: dict) -> dict:
    result = info.get("result")
    if not info.get("success") or not result or not isinstance(result.get("data"), list):
        raise ValueError(f"The public report did not return a page: {info.get('message')}")
    return result


def download() -> None:
    files, tables = {}, []
    manifest = RAW / "progress.json"
    prior = json.loads(manifest.read_text()) if manifest.is_file() else {}
    if prior and prior["params"] != PARAMS:
        raise ValueError("The raw block-trade archive belongs to a different request")
    pages, total = 1, None
    page = 1
    with requests.Session() as session:
        while page <= pages:
            path = RAW / f"page_{page:03d}.json"
            try:
                if path.is_file():
                    recorded = prior.get("files", {}).get(path.name)
                    if recorded and sha256_file(path) != recorded["sha256"]:
                        raise ValueError(f"Cached report page changed: {path}")
                    info = json.loads(path.read_text())
                else:
                    time.sleep(2)
                    response = session.get(URL, params={**PARAMS, "pageNumber": page}, timeout=25)
                    if response.status_code in (429, 503):
                        time.sleep(45)
                    response.raise_for_status()
                    info = response.json()
                batch = parse_page(info)
                if total is None:
                    total, pages = int(batch["count"]), int(batch["pages"])
                if int(batch["count"]) != total or int(batch["pages"]) != pages:
                    raise ValueError("The source archive changed during pagination")
                table = pd.DataFrame(batch["data"], columns=FIELDS)
                expected_rows = min(PARAMS["pageSize"], total - (page - 1) * PARAMS["pageSize"])
                if table[FIELDS[:4]].isna().any().any() or len(table) != expected_rows:
                    raise ValueError("Unexpected row count or empty field in a block-trade page")
                if not path.is_file():
                    temporary = path.with_suffix(".tmp")
                    temporary.write_bytes(response.content)
                    temporary.replace(path)
                files[path.name] = {"sha256": sha256_file(path), "rows": len(table)}
                tables.append(table)
            except (OSError, requests.RequestException, ValueError, KeyError, TypeError) as error:
                save_json(manifest, {"state": "retrying", "url": URL, "params": PARAMS, "files": files,
                          "expected_pages": pages, "error": str(error), "pending_page": page})
                time.sleep(60)
                continue
            save_json(manifest, {"state": "running", "url": URL, "params": PARAMS,
                      "expected_pages": pages, "total_rows": total, "files": files})
            if page % 20 == 0 or page == pages:
                print(f"{page}/{pages} block-trade pages archived", flush=True)
            page += 1
    report = pd.concat(tables, ignore_index=True)
    if len(report) != total or report.duplicated(["SECUCODE", "TRADE_DATE"]).any():
        raise ValueError("The block-trade snapshot has ambiguous keys or missing pages")
    beijing = report.loc[report["SECUCODE"].str.endswith(".BJ")].rename(columns={"TRADE_DATE": "trade_date"}).copy()
    beijing["trade_date"] = pd.to_datetime(beijing["trade_date"]).dt.strftime("%Y-%m-%d")
    beijing["instrument_id"] = "bj." + beijing["SECUCODE"].str.slice(0, 6)
    beijing["block_shares"] = (beijing["VOLUME"] * 10_000).round().astype("int64")
    beijing["block_amount"] = (beijing["DEAL_AMT"] * 10_000).round(2)
    target = RAW / "beijing_block_trades.parquet"
    save_parquet(target, beijing)
    save_json(manifest, {"state": "complete", "url": URL, "params": PARAMS,
              "expected_pages": pages, "total_rows": total, "files": files,
              "beijing_rows": len(beijing), "beijing_sha256": sha256_file(target)})
    print(f"{len(beijing)} Beijing security-days with published block trades", flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(RAW / ".download.lock"):
        download()
