"""Independently verify the bound market-only retrospective price panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from index_paths import ENHANCEMENT, WORKSPACE


DATA = ENHANCEMENT / "data"
ANALYSIS = ENHANCEMENT / "analysis"
CANDIDATE = DATA / "full-history-candidate-20261209-v21"
RESERVE = DATA / "isolated-reserved-market-candidate-20261208-v4"
RELEASE = ANALYSIS / "full-history-data-20261209-v17"
RECONCILIATION = ANALYSIS / "000616-monthly-reconciliation-v1"
CONFLICT_RECEIPT = DATA / "pre2025-szse-000616-public-conflict-receipt-20261209-v1.json"
OFFICIAL = DATA / "pre2025-szse-archive-reference-certificates-20261209-v3/original"
KEY = ["instrument_id", "trade_date"]
QUOTES = ["open", "high", "low", "close"]
RAW = ["security_id", *KEY, "available_date", "observed_trade", "trade_status",
       "is_st", *QUOTES, "pre_close", "volume", "amount"]
PANEL_FIELDS = {*RAW, "mark_close", "execution_eligible", "modeled_volume_capacity", "price_treatment"}
YEARS = range(2006, 2027)
PINNED = {
    OFFICIAL / "sz.000616_2007-11-09.json": "df701e556a7aa563b11a11a5a0000c793cac9694633c08d8ae9578d23bbb6829",
    OFFICIAL / "sz.000616_2007-11-14.json": "51256d8885f32cd0caa50524c84bff78bf94e5cbc7a324e76ed11dba12e0985d",
    CONFLICT_RECEIPT: "38121e734e98721e03876d040ca4e805c05ad931f3d82133a2a66f27adfdf414",
    CANDIDATE / "manifest.json": "a8c00ffe7a094405ba740642dd2f8a33a928361bd25ad589cdd6adafc83ab711",
    RESERVE / "manifest.json": "29d4a405b169121dd988f7fcc7f63fb27b1bf3e1b95c7f3dcf70e01f64eaa60a",
    RELEASE / "manifest.json": "52ff11b362009e03d5dcdb5d78af601fb126e78dc068ef97e7ac5a3a51b45ed1",
    RELEASE / "decision.json": "0fdfc4dcd0f5fa84112e27a494db84d4b3ab522e019b77e710978504bccfd2fe",
    RECONCILIATION / "manifest.json": "698dea969ec0fa44fe6d5dd6f7c74cbb73a4badd6fc61a5066f3bc6065121922",
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_manifest(path):
    return json.loads(path.read_text())


def bind(path, expected, verified):
    actual = digest(path)
    require(actual == expected, f"SHA-256 mismatch for {path}")
    verified[path.relative_to(WORKSPACE).as_posix()] = actual


def bind_sources():
    verified = {}
    for path, expected in PINNED.items():
        bind(path, expected, verified)
    candidate = read_manifest(CANDIDATE / "manifest.json")
    release = read_manifest(RELEASE / "manifest.json")
    reserve = read_manifest(RESERVE / "manifest.json")
    decision = read_manifest(RELEASE / "decision.json")
    require(release["source_manifests"]["candidate"] == PINNED[CANDIDATE / "manifest.json"],
            "Release does not bind the audited candidate")
    require(decision["test_data_remain_sealed"] is True
            and decision["final_strategy_test_access_authorized"] is False
            and decision["complete_global_history_sealed"] is False,
            "Official release decision no longer matches this research-only audit")
    require(reserve["strategy_test_state"] == "SEALED"
            and reserve["factor_or_label_columns_decoded"] == 0
            and reserve["candidate_promoted"] is False,
            "Reserved candidate scope changed")
    raw_manifest = CANDIDATE / "raw_manifest.json"
    bind(raw_manifest, candidate["raw_manifest_sha256"], verified)
    history = CANDIDATE / "history.parquet"
    bind(history, read_manifest(raw_manifest)["history_sha256"], verified)
    reserved = {}
    for record in reserve["years"]:
        year = record["year"]
        reserved[year] = RESERVE / f"year={year}/data.parquet"
        bind(reserved[year], record["candidate_sha256"], verified)
    require(set(reserved) == {2025, 2026}, "Unexpected reserved partition years")
    market_reconciliation = RECONCILIATION / "reconciliation.json"
    bind(market_reconciliation,
         read_manifest(RECONCILIATION / "manifest.json")["files"]["reconciliation.json"], verified)
    verify_conflict_evidence(read_manifest(market_reconciliation))
    return verified, history, reserved


def verify_conflict_evidence(evidence):
    target = "2007-11-09"
    require(evidence["instrument_id"] == "sz.000616" and evidence["target_date"] == target,
            "Conflict evidence refers to a different market day")
    receipt = read_manifest(CONFLICT_RECEIPT)
    require(receipt["security"] == "sz.000616" and receipt["trade_date"] == target
            and receipt["status"] == "UNRESOLVED_PREDECESSOR_BAR_CONFLICT",
            "Quote conflict receipt is out of scope or has changed status")
    daily = {row["date"]: row for row in evidence["daily_rows"]}
    require(len(daily) == len(evidence["daily_rows"]) == 22, "Incomplete monthly evidence")
    target_row = daily.pop(target)
    monthly = evidence["monthly_display"]
    for field in ("volume", "amount"):
        total = sum(row["exchange_display"][field] for row in daily.values())
        rounding = monthly[f"{field}_quantum"] + sum(
            row["exchange_display"][f"{field}_quantum"] for row in daily.values()
        )
        upper = monthly[field] + rounding - total
        expected = evidence["assertions"][f"target_conservative_{field}_bound"][1]
        require(upper == expected and target_row["sina_projection"][field] > upper > 0,
                f"Disputed {field} does not exceed the rounded monthly residual")
    require(evidence["assertions"]["final_execution_status"] == "unknown",
            "Monthly evidence alone cannot establish cancellation or exact execution")
    official = {
        day: read_manifest(OFFICIAL / f"sz.000616_2007-11-{day}.json")[0]["data"][0]
        for day in ("09", "14")
    }
    require(float(official["09"]["ss"]) == float(official["14"]["qss"]) == 20.31,
            "SZSE disputed-day close or resumption reference differs")


def partition(source, year, development):
    filters = None
    if development:
        filters = [("trade_date", ">=", pd.Timestamp(year, 1, 1)),
                   ("trade_date", "<", pd.Timestamp(year + 1, 1, 1))]
    # The market allowlist excludes raw return, adjusted-price, factor and label columns.
    return pq.read_table(source, columns=RAW, filters=filters,
                         partitioning=None).to_pandas().sort_values(KEY).reset_index(drop=True)


def equality(actual, expected, fields):
    actual = actual[fields]
    expected = expected[fields]
    if "trade_status" in fields:
        actual = actual.assign(trade_status=actual.trade_status.astype("Int64"))
        expected = expected.assign(trade_status=expected.trade_status.astype("Int64"))
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)


def audited_year(panel, year, source, previous_marks, previous_instruments):
    require(len(panel) == len(source) and len(panel) > 0, f"{year}: source coverage changed")
    require(pd.MultiIndex.from_frame(panel[KEY]).is_monotonic_increasing, f"{year}: unsorted market keys")
    require(panel.trade_date.dt.year.eq(year).all(), f"{year}: dates outside partition")
    require(not panel[KEY].isna().any().any() and not panel.duplicated(KEY).any(),
            f"{year}: missing or duplicate market keys")
    require(not panel.security_id.isna().any() and not panel.duplicated(["security_id", "trade_date"]).any(),
            f"{year}: missing or duplicate security session IDs")
    require(panel.available_date.dropna().ge(panel.trade_date.loc[panel.available_date.notna()]).all(),
            f"{year}: availability precedes trading session")
    require(panel.is_st.isin([0, 1]).all(), f"{year}: invalid risk status")

    watch = panel.instrument_id.eq("sz.000616")
    conflict = watch & panel.trade_date.eq(pd.Timestamp("2007-11-09"))
    official_halt = watch & panel.trade_date.isin(pd.to_datetime(["2007-11-12", "2007-11-13"]))
    reopened = watch & panel.trade_date.eq(pd.Timestamp("2007-11-14"))
    cluster = conflict | official_halt
    equality(panel, source, ["security_id", *KEY, "available_date", "is_st"])
    if year == 2007:
        require((int(conflict.sum()), int(official_halt.sum()), int(reopened.sum())) == (1, 2, 1),
                "Missing 000616 dispute, halt or reopening sessions")
        require(panel.loc[conflict, "trade_status"].isna().all(), "000616 conflict must have unknown status")
        require(panel.loc[official_halt, "trade_status"].eq(0).all(), "000616 known halts lost their status")
        require(panel.loc[cluster, QUOTES].isna().all().all()
                and panel.loc[conflict, ["volume", "amount"]].isna().all().all()
                and panel.loc[official_halt, ["volume", "amount"]].eq(0).all().all(),
                "000616 conflict or halt has an observed trade field")
        require(panel.loc[cluster, "observed_trade"].eq(False).all(),
                "000616 conflict or halt claims observed trade")
        require(panel.loc[cluster, "mark_close"].eq(20.31).all(),
                "000616 cluster does not use the last undisputed close")
        require(panel.loc[reopened, "pre_close"].eq(20.31).all()
                and panel.loc[reopened, "execution_eligible"].eq(True).all(),
                "000616 reopening quote or eligibility differs")

    expected_treatments = {
        "disputed_no_fill": conflict,
        "disputed_mark_carry": official_halt,
        "official_resumption_reference": reopened,
    }
    for treatment, expected in expected_treatments.items():
        require(panel.price_treatment.eq(treatment).equals(expected),
                f"{year}: incorrect {treatment} provenance")
    return verify_prices(panel, source, cluster, reopened, previous_marks, previous_instruments)


def verify_prices(panel, source, cluster, reopened, previous_marks, previous_instruments):
    equality(panel.loc[~cluster], source.loc[~cluster], RAW)
    equality(panel.loc[cluster & panel.trade_status.eq(0).fillna(False)],
             source.loc[cluster & panel.trade_status.eq(0).fillna(False)], ["volume", "amount"])
    require(panel.loc[cluster, "pre_close"].eq(20.31).all(),
            "000616 disputed predecessor entered the effective reference")
    ohlc = panel[QUOTES]
    largest = ohlc.max(axis=1)
    smallest = ohlc.min(axis=1)
    valid_prices = (np.isfinite(ohlc).all(axis=1) & smallest.gt(0)
                    & panel.high.eq(largest) & panel.low.eq(smallest))
    valid_size = (np.isfinite(panel.volume) & panel.volume.gt(0)
                  & np.isfinite(panel.amount) & panel.amount.gt(0))
    valid_ref = np.isfinite(panel.pre_close) & panel.pre_close.gt(0)
    observed = panel.observed_trade.eq(True)
    active = panel.trade_status.eq(1).fillna(False)
    eligible = observed & active & valid_prices & valid_size
    require(panel.execution_eligible.notna().all()
            and np.array_equal(eligible, panel.execution_eligible),
            "Modeled execution eligibility differs from observed market evidence")
    require(panel.modeled_volume_capacity.eq(panel.volume.where(eligible, 0)).all(),
            "Modeled capacity includes unobserved trade volume or differs from observed volume")
    mark_inputs = panel.close.where(np.isfinite(panel.close) & panel.close.gt(0))
    expected_marks = mark_inputs.groupby(panel.instrument_id, sort=False).ffill()
    expected_marks = expected_marks.fillna(panel.instrument_id.map(previous_marks))
    require(np.array_equal(panel.mark_close, expected_marks, equal_nan=True),
            "Mark uses a missing, future, nonpositive or different-security quote")
    previous_marks.update(expected_marks.groupby(panel.instrument_id, sort=False).last().dropna().to_dict())
    ordinary = ~cluster & ~reopened
    labels = pd.Series("nontrading", index=panel.index)
    labels.loc[active & ~observed] = "active_without_observed_trade"
    labels.loc[observed] = "observed"
    labels.loc[observed & ~valid_ref] = "trade_without_reference"
    labels.loc[observed & ~eligible] = "invalid_trade_inputs"
    require(panel.price_treatment.loc[ordinary].equals(labels.loc[ordinary]),
            "Ordinary rows have invalid price provenance")
    first_instrument = ~panel.instrument_id.duplicated() & ~panel.instrument_id.isin(previous_instruments)
    previous_instruments.update(panel.instrument_id.unique())
    return {
        "rows": len(panel),
        "sessions": int(panel.trade_date.nunique()),
        "securities": int(panel.security_id.nunique()),
        "first_session": panel.trade_date.min().date().isoformat(),
        "last_session": panel.trade_date.max().date().isoformat(),
        "execution_eligible_rows": int(eligible.sum()),
        "valuation_mark_rows": int(panel.mark_close.notna().sum()),
        "disputed_or_related_halt_rows": int(cluster.sum()),
        "observed_trade_rows": int(observed.sum()),
        "eligible_rows": int(eligible.sum()),
        "disputed_rows": int(panel.price_treatment.eq("disputed_no_fill").sum()),
        "disputed_carry_rows": int(panel.price_treatment.eq("disputed_mark_carry").sum()),
        "invalid_trade_ohlc": int((observed & ~valid_prices).sum()),
        "invalid_trade_size": int((observed & ~valid_size).sum()),
        "invalid_trade_reference": int((observed & ~valid_ref).sum()),
        "first_row_invalid_trade_reference": int((observed & ~valid_ref & first_instrument).sum()),
        "active_without_observed_trade": int((~observed & active).sum()),
        "missing_mark_rows": int(expected_marks.isna().sum()),
        "missing_st_rows": int(panel.is_st.isna().sum()),
    }


def run(panel_dir):
    verified, history, reserved = bind_sources()
    manifest_path = panel_dir / "manifest.json"
    manifest_sha = digest(manifest_path)
    manifest = read_manifest(manifest_path)
    require(manifest["protocol"] == "retrospective_quote_panel_v1",
            "Unexpected retrospective quote panel protocol")
    require(manifest["input_columns"] == RAW
            and len(manifest["output_columns"]) == len(PANEL_FIELDS)
            and set(manifest["output_columns"]) == PANEL_FIELDS,
            "Declared input or output market fields differ")
    for relative, expected in manifest["sources"].items():
        candidate_path = (DATA / relative).resolve()
        require(verified.get(candidate_path.relative_to(WORKSPACE).as_posix()) == expected,
                f"Panel claims an unexpected source or digest: {relative}")
    required_source_paths = [
        history, CANDIDATE / "raw_manifest.json", RESERVE / "manifest.json",
        *reserved.values(), CONFLICT_RECEIPT, OFFICIAL / "sz.000616_2007-11-09.json",
        OFFICIAL / "sz.000616_2007-11-14.json",
    ]
    for path in required_source_paths:
        require(path.relative_to(DATA).as_posix() in manifest["sources"],
                f"Panel manifest lacks required source {path.name}")
    require(manifest["computed_returns"] is False and manifest["reserved_strategy_test_open"] is False,
            "Panel manifest permits reserved outcomes")
    require(manifest["builder_sha256"] == digest(ENHANCEMENT / "scripts/build_retrospective_price_panel.py"),
            "Panel builder does not match manifest")
    require(manifest["yearly_sha256"] == digest(panel_dir / "yearly.csv"),
            "Panel yearly inventory does not match manifest")
    records = {entry["year"]: entry for entry in manifest["years"]}
    require(set(records) == set(YEARS) and len(manifest["years"]) == len(records),
            "Panel manifest has missing or duplicate partition years")
    actual_paths = {path.relative_to(panel_dir).as_posix() for path in panel_dir.rglob("*.parquet")}
    require(actual_paths == {f"year={year}/data.parquet" for year in YEARS},
            "Panel has missing or unexpected Parquet partitions")

    previous_marks = {}
    previous_instruments = set()
    yearly = []
    inventory = pd.read_csv(panel_dir / "yearly.csv")
    pd.testing.assert_frame_equal(inventory, pd.DataFrame(manifest["years"]), check_dtype=False)
    for year in YEARS:
        path = panel_dir / f"year={year}/data.parquet"
        record = records[year]
        actual_sha = digest(path)
        require(actual_sha == record["sha256"], f"{year}: panel partition hash mismatch")
        schema = pq.read_schema(path)
        require(set(schema.names) == PANEL_FIELDS and len(schema.names) == len(PANEL_FIELDS),
                f"{year}: unexpected schema in market-only audit")
        panel = pq.read_table(path, columns=sorted(PANEL_FIELDS), partitioning=None).to_pandas()
        require(len(panel) == record["rows"], f"{year}: manifest row count differs")
        source = partition(reserved.get(year, history), year, year not in reserved)
        counts = audited_year(panel, year, source, previous_marks, previous_instruments)
        for key, value in counts.items():
            if key in record:
                require(record[key] == value, f"{year}: panel manifest metric differs: {key}")
        require(record["first_date"] == counts["first_session"]
                and record["last_date"] == counts["last_session"],
                f"{year}: panel manifest session endpoints differ")
        yearly.append({"year": year, "sha256": actual_sha, **counts})
        print(f"{year}: verified {len(panel):,} market rows", flush=True)

    for key, value in manifest["totals"].items():
        require(sum(entry[key] for entry in yearly) == value,
                f"Panel manifest total differs from audited yearly counts: {key}")
    require(digest(manifest_path) == manifest_sha, "Panel manifest changed during audit")
    return {
        "protocol": "independent_retrospective_price_panel_audit_v1",
        "overall_passed": True,
        "panel_manifest_sha256": manifest_sha,
        "verified_input_sha256": verified,
        "source_code_sha256": digest(Path(__file__)),
        "checks": dict.fromkeys([
            "source_and_release_hashes", "exact_source_key_coverage", "chronology",
            "unmodified_market_fields", "disputed_000616_and_reopening_treatment",
            "forward_only_valuation_marks", "observed_execution_and_capacity", "market_only_schema",
        ], True),
        "yearly": yearly,
        "reserved_factor_or_label_values_decoded": 0,
        "reserved_stock_or_portfolio_returns_computed": 0,
        "strategy_outcomes_evaluated": 0,
        "new_fits": 0,
        "new_backtests": 0,
        "strategy_test_state": "SEALED",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = run(args.panel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
