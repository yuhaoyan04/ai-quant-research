"""Audit the frozen research data through 2024 without reading held-out returns."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from build_minute_qfq import save_json
from stage_close1d_research_replay import DATA, load_json
from quant_research.daily_pit import checked_hash
from quant_research.experiment_registry import sha256_file
from quant_research.ingest import ROOT


RAW = DATA / "a_share_daily_20100104_20261125_v1"
FILLED = DATA / "a_share_daily_20100104_20261125_median_v2"
X = DATA / "a_share_close1d_research_inputs_v1"
QFQ = DATA / "daily_qfq_amount_verified_v1"
PIT = DATA / "daily_pit_amount_verified_v1"
FACTORS = DATA / "daily_factors_amount_verified_v1"
MINUTES = DATA / "a_share_research_20060104_20261125_v1/five_minute"
OUTPUT = DATA / "a_share_data_foundation_audit_v1"
BEGIN, LAST = 2010, 2024
END = np.datetime64("2025-01-01")
KEY = ["security_id", "trade_date"]
META = [*KEY, "instrument_id", "available_date", "observed_trade"]


def file(root, receipt):
    path = root / receipt["path"]
    checked_hash(path, receipt["sha256"])
    return path


def relative(year):
    return f"daily/year={year}/data.parquet"


def table(root, manifest, year, columns=None):
    part = relative(year)
    return pq.ParquetFile(file(root, {"path": part, **manifest["partitions"][part]})).read(columns=columns)


def calendar():
    path = ROOT / "data/a_share_full/calendar.parquet"
    dates = pq.read_table(path, columns=["cal_date"], filters=[("is_open", "=", "1"),
                                                           ("cal_date", "<", str(END))])["cal_date"]
    dates = np.sort(np.asarray(dates.to_pylist(), dtype="datetime64[D]"))
    if len(dates) != len(np.unique(dates)):
        raise ValueError("Duplicate trading sessions")
    return dates


def equal(got, want, hint, *, atol=0, rtol=0):
    if not np.array_equal(got, want, equal_nan=True):
        matches = np.isclose(got, want, atol=atol, rtol=rtol, equal_nan=True)
        if not matches.all():
            first = np.argwhere(~matches)[0]
            raise ValueError(f"{hint}: {int((~matches).sum())} differences, first {tuple(first)} "
                             f"actual={got[tuple(first)]!r}, expected={want[tuple(first)]!r}")


def audit_preprocessing(year):
    raw_manifest, filled_manifest, input_manifest = (load_json(p / "manifest.json") for p in (RAW, FILLED, X))
    if (input_manifest["holdout_materialized"] or input_manifest["holdout_start_inclusive"] != str(END)
            or input_manifest["source_manifest_sha256"] != sha256_file(FILLED / "manifest.json")
            or filled_manifest["preprocessing_source_panel"]["manifest_sha256"] != sha256_file(RAW / "manifest.json")):
        raise ValueError("Broken preprocessing lineage")
    names = input_manifest["factor_columns"]
    if names != raw_manifest["factor_columns"] or names != filled_manifest["factor_columns"]:
        raise ValueError("Factor allowlists differ")
    inputs = input_manifest["partitions"][str(year)]["files"]
    # Closing the label day range before loading outcome columns excludes holdout-derived labels.
    days = calendar()
    bound = days[-4].astype(object)
    metadata = ["entry_date", "exit1d_date", "label1d_known_date"]
    model_targets = pq.ParquetFile(file(X, inputs["targets"])).read()
    raw_path = file(RAW, {"path": relative(year), **raw_manifest["partitions"][relative(year)]})
    filled_path = file(FILLED, {"path": relative(year), **filled_manifest["partitions"][relative(year)]})
    raw_price_cols = set(pq.read_schema(raw_path).names) - set(names) - set(raw_manifest["target_columns"])
    # Restrict signal, factor and metadata fields to the same annual partition.
    basal = sorted(raw_price_cols)
    raw = pq.ParquetFile(raw_path).read(columns=[*basal, *names])
    imputed = pq.ParquetFile(filled_path).read(columns=[*basal, *names])
    if not raw.select(basal).equals(imputed.select(basal)) or not raw.select(KEY).equals(model_targets.select(KEY)):
        raise ValueError(f"The fill step altered nonfactor fields or signal keys in {year}")
    for transform in ("rankx", "zscore"):
        features = pq.ParquetFile(file(X, inputs[transform])).read()
        if (features.column_names != [*META, *names] or not features.select(META).equals(raw.select(META))):
            raise ValueError(f"Feature fields or signal keys disagree in {year}: {transform}")
        matrix = np.column_stack([features[name].to_numpy() for name in names])
        if transform == "rankx":
            rankx = matrix
        else:
            zscore = matrix
    x0, x1 = (np.column_stack([t[name].to_numpy() for name in names]) for t in (raw, imputed))
    timing = raw["trade_date"].to_numpy()
    if (not np.all(timing.astype("datetime64[Y]") == np.datetime64(str(year)))
            or np.any(timing[1:] < timing[:-1]) or not pc.all(raw["canonical_security_day"]).as_py()
            or raw.select(KEY).to_pandas().duplicated().any()):
        raise ValueError(f"Unexpected research dates or keys: {year}")
    active = np.isfinite(x0)
    n_missing = np.isnan(x0)
    filled_zero = 0
    max_zscore_error = 0.
    cuts = np.r_[0, np.flatnonzero(timing[1:] != timing[:-1]) + 1, len(timing)]
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        src, dst, finite, missing = (v[a:b] for v in (x0, x1, active, n_missing))
        expected = src.copy()
        donor_rows = finite.any(axis=0)
        donors = np.zeros(len(names))
        donors[donor_rows] = np.nanmedian(np.where(finite[:, donor_rows], src[:, donor_rows], np.nan), axis=0)
        np.copyto(expected, donors, where=missing)
        equal(dst, expected, f"{year} {timing[a]} imputation")
        filled_zero += int(missing[:, ~donor_rows].sum())
        labels = pd.DataFrame(expected).rank(method="average").to_numpy()
        ideal_rank = 2 * (labels - 1) / (b - a - 1) - 1 if b - a > 1 else np.zeros_like(expected)
        equal(rankx[a:b], ideal_rank, f"{year} {timing[a]} RankX", atol=5e-15)
        finite = np.isfinite(expected)
        values = np.where(finite, expected, np.nan)
        populated = finite.any(axis=0)
        origin = np.where(populated, expected[np.argmax(finite, axis=0), np.arange(len(names))], 0.)
        values -= origin
        mean, sd = np.zeros(len(names)), np.zeros(len(names))
        mean[populated] = np.nanmean(values[:, populated], axis=0)
        sd[populated] = np.nanstd(values[:, populated], axis=0, ddof=0)
        centered = np.divide(values - mean, sd, where=finite & (sd > 0), out=np.zeros_like(expected))
        bound_z = 1 + np.max(np.abs(centered), axis=0)
        np.copyto(centered, bound_z, where=np.isposinf(expected))
        np.copyto(centered, -bound_z, where=np.isneginf(expected))
        max_zscore_error = max(max_zscore_error, float(np.max(np.abs(zscore[a:b] - centered))))
        equal(zscore[a:b], centered, f"{year} {timing[a]} z-score", atol=2e-7, rtol=1e-9)

    ys = [raw_path, filled_path]
    eligible_labels = [pq.read_table(path, columns=[*KEY, *metadata, "close1d"],
                                     filters=[("trade_date", "<=", bound)]) for path in ys]
    if not eligible_labels[0].equals(eligible_labels[1]):
        raise ValueError(f"Imputation changed close1d labels: {year}")
    settled = eligible_labels[0]
    n = len(settled)
    if not settled.select([*KEY, *metadata]).equals(model_targets.slice(0, n).select([*KEY, *metadata])):
        raise ValueError(f"Model labels changed eligible date keys: {year}")
    y = np.full(len(raw), np.nan)
    y[:n] = settled["close1d"].to_numpy()
    equal(model_targets["close1d"].to_numpy(), y, f"{year} model target")
    score = np.isfinite(y)
    if not np.array_equal(score, model_targets["score_eligible"].to_numpy()):
        raise ValueError(f"Incorrect score eligibility: {year}")
    train = {}
    for fold in input_manifest["folds"]:
        flag = f"train_{fold}_eligible"
        if flag not in model_targets.column_names:
            if year < int(fold):
                raise ValueError(f"Missing training mask: {year} {fold}")
            continue
        known = model_targets["label1d_known_date"].to_numpy()
        use = score & (timing < np.datetime64(f"{fold}-01-01")) & (known < np.datetime64(f"{fold}-01-01"))
        if not np.array_equal(use, model_targets[flag].to_numpy()):
            raise ValueError(f"Incorrect training boundary: {year} {fold}")
        train[fold] = int(use.sum())
    result = {"year": year, "rows": len(y), "dates": len(cuts) - 1, "factor_cells": int(x0.size),
              "missing_cells": int(n_missing.sum()), "zero_fills": filled_zero, "infinities": int(np.isinf(x0).sum()),
              "max_zscore_error": max_zscore_error, "score_eligible": int(score.sum()), "train_eligible": train}
    print(f"Preprocessing verified: {result}", flush=True)
    return result


LABELS = {f"{name}{h}d": (a, 1, b, h + 1, h + 2)
          for h in (1, 5) for name, a, b in (
              ("open", "open", "open"), ("official_close", "close", "close"),
              ("open_to_close", "open", "close"), ("daily_vwap", "vwap", "vwap"),
              ("close", "near", "near"), ("vwap", "tail", "tail"), ("auction", "auction", "auction"))}
LABELS.update(signal_close1d=("close", 0, "close", 1, 2), overnight_to_entry=("close", 0, "open", 1, 2),
              intraday_t1=("open", 1, "close", 1, 2))


def audit_labels():
    days = calendar()
    manifest = load_json(RAW / "manifest.json")
    minute = load_json(MINUTES / "manifest.json")
    if (set(manifest["target_columns"]) != LABELS.keys() or manifest["upstream"]["minute_endpoints"] != minute["sha256"]
            or manifest["upstream"]["daily"] != sha256_file(QFQ / "manifest.json")):
        raise ValueError("Label sources differ from the frozen inputs")
    index_path = MINUTES / minute["security_days"]
    quotes = pd.read_parquet(index_path, columns=["instrument_id", "trade_date", "preclose1455", "tail_vwap"],
                             filters=[("trade_date", ">=", pd.Timestamp(f"{BEGIN}-01-01")),
                                      ("trade_date", "<", pd.Timestamp(str(END)))])
    quotes["trade_date"] = pd.to_datetime(quotes["trade_date"])
    source = load_json(QFQ / "manifest.json")
    cols = [*KEY, "instrument_id", "session_id", "available_date", "observed_trade", "canonical_security_day",
            "open", "close", "volume", "amount", "qfq_segment_start_session", "qfq_log_scale"]
    frames = []
    for year in range(BEGIN, LAST + 1):
        frame = table(QFQ, source, year, cols)
        frames.append(frame.filter(frame["canonical_security_day"]).to_pandas(date_as_object=False))
    price = pd.concat(frames, ignore_index=True)
    price["trade_date"] = pd.to_datetime(price["trade_date"])
    price = price.merge(quotes, on=["instrument_id", "trade_date"], how="left", validate="one_to_one")
    sessions = price.session_id.to_numpy()
    known = sessions + 1 < len(days)
    if (not np.array_equal(days[sessions], price.trade_date.to_numpy(dtype="datetime64[D]"))
            or not np.array_equal(days[sessions[known] + 1],
                                  price.available_date.to_numpy(dtype="datetime64[D]")[known])):
        raise ValueError("Price identity does not agree with the trading calendar")
    stable = pd.MultiIndex.from_frame(price[["security_id", "session_id"]])
    if not stable.is_unique:
        raise ValueError("Multiple canonical prices for a security and session")
    traded, segment, log_scale = (price[name].to_numpy() for name in
                                  ("observed_trade", "qfq_segment_start_session", "qfq_log_scale"))
    # The separately captured auction sample has no research-period rows; enforce null labels here.
    fields = {"open": price.open.to_numpy(), "close": price.close.to_numpy(),
              "vwap": (price.amount / price.volume.where(price.volume.gt(0))).to_numpy(),
              "near": price.preclose1455.to_numpy(), "tail": price.tail_vwap.to_numpy()}
    report = {name: {"rows": 0, "coverage": 0, "max_abs_error": 0., "abs_over_30pct": 0,
                    "examples": []} for name in LABELS}
    by_year = {}
    missing_reasons = {}
    for year in range(BEGIN, LAST + 1):
        part = relative(year)
        path = RAW / part
        expected = np.flatnonzero(price.trade_date.dt.year.eq(year))
        base = pq.ParquetFile(path).read(columns=[*KEY, "session_id", "available_date", "observed_trade"])
        if not (np.array_equal(price.security_id.iloc[expected].to_numpy(), base["security_id"].to_numpy())
                and np.array_equal(sessions[expected], base["session_id"].to_numpy())
                and np.array_equal(price.trade_date.iloc[expected].to_numpy(dtype="datetime64[D]"), base["trade_date"].to_numpy())
                and np.array_equal(traded[expected], base["observed_trade"].to_numpy())
                and np.array_equal(price.available_date.iloc[expected].to_numpy(dtype="datetime64[D]"), base["available_date"].to_numpy())):
            raise ValueError(f"Frozen label signal keys differ from daily prices: {year}")
        codes = price.security_id.iloc[expected]
        seq = sessions[expected]
        lookup = {i: stable.get_indexer(pd.MultiIndex.from_arrays([codes, seq + i])) for i in (1, 2, 6)}
        lookup[0] = expected
        present = {i: (ix >= 0) & traded[ix] for i, ix in lookup.items()}
        by_year[year] = {}
        for horizon in (2, 3, 7):
            names = [name for name, rule in LABELS.items() if rule[-1] == horizon]
            known = "diagnostic_known_date" if horizon == 2 else f"label{1 if horizon == 3 else 5}d_known_date"
            exit_date = "exit5d_date" if horizon == 7 else "exit1d_date"
            field = ["entry_date", "entry_bar_observed", known]
            if horizon != 2:
                field.extend((exit_date, exit_date.replace("_date", "_bar_observed")))
            last_signal = days[-1 - horizon].astype(object)
            read_cols = [*KEY, *field, *names]
            saved = pq.read_table(path, columns=read_cols, filters=[("trade_date", "<=", last_signal)])
            filled = pq.read_table(FILLED / part, columns=read_cols, filters=[("trade_date", "<=", last_signal)])
            if not saved.equals(filled):
                raise ValueError(f"Imputation changed label rows: {year}, {horizon}")
            n = len(saved)
            present_dates = seq[:n]
            if (not saved.select(KEY).equals(base.slice(0, n).select(KEY))
                    or not np.array_equal(saved[known].to_numpy(), days[present_dates + horizon])
                    or not np.array_equal(saved["entry_date"].to_numpy(), days[present_dates + 1])
                    or not np.array_equal(saved["entry_bar_observed"].to_numpy(), present[1][:n])):
                raise ValueError(f"Label availability or entry alignment differ: {year}, {horizon}")
            if horizon != 2 and (not np.array_equal(saved[exit_date].to_numpy(), days[present_dates + horizon - 1])
                                 or not np.array_equal(saved[field[-1]].to_numpy(), present[horizon - 1][:n])):
                raise ValueError(f"Label exit alignment differs: {year}, {horizon}")
            for name in names:
                buy, begin, sell, end, _ = LABELS[name]
                a, b = lookup[begin][:n], lookup[end][:n]
                desired = np.full(n, np.nan)
                if buy != "auction":
                    p0, p1 = fields[buy][a], fields[sell][b]
                    ok = (traded[expected[:n]] & present[begin][:n] & present[end][:n]
                          & (segment[a] == segment[b]) & (p0 > 0) & (p1 > 0))
                    ratio = np.log(p1[ok]) - np.log(p0[ok])
                    if buy not in ("near", "tail"):
                        ratio += log_scale[b[ok]] - log_scale[a[ok]]
                    desired[ok] = np.expm1(ratio)
                got = saved[name].to_numpy()
                equal(got, desired, f"{year} {name}", atol=2e-12, rtol=1e-10)
                valid = np.isfinite(got)
                if name == "close1d":
                    cause = np.select([~traded[expected[:n]], ~present[begin][:n], ~present[end][:n],
                                       segment[a] != segment[b], ~valid],
                                      ["signal_no_trade", "entry_no_trade_or_missing", "exit_no_trade_or_missing",
                                       "different_adjustment_segment", "minute_endpoint_unavailable"], default="valid")
                    counts = pd.Series(cause).value_counts().to_dict()
                    if int(counts["valid"]) != valid.sum():
                        raise ValueError(f"Missing-label reasons do not reconcile: {year}")
                    missing_reasons[year] = counts
                stat = report[name]
                stat["rows"] += n
                stat["coverage"] += int(valid.sum())
                stat["max_abs_error"] = max(stat["max_abs_error"], float(np.max(np.abs(got[valid]-desired[valid]), initial=0)))
                stat["abs_over_30pct"] += int((np.abs(got) > .30).sum())
                ex = np.argsort(np.nan_to_num(np.abs(got), nan=-1))[-3:][::-1]
                stat["examples"].extend({"security_id": str(codes.iloc[i]), "signal_date": str(days[seq[i]]),
                                         "value": float(got[i])} for i in ex if abs(got[i]) > .30)
                by_year[year][name] = int(valid.sum())
        print(f"Labels verified: {year}, {by_year[year]['close1d']:,} valid close1d", flush=True)
    for stat in report.values():
        stat["examples"] = sorted(stat["examples"], key=lambda x: -abs(x["value"]))[:5]
    save_json(OUTPUT / "labels.json", {"holdout_accessed": False, "labels": report, "by_year": by_year,
                                     "close1d_missing_reasons": missing_reasons})


def audit_label_quality():
    """Keep settlement-time label quality separate from the feature tape."""
    days = calendar()
    mix = pd.read_parquet(OUTPUT / "endpoint_quality_flags.parquet")
    if not mix.trade_date.lt(pd.Timestamp(str(END))).all():
        raise ValueError("Minute diagnostics include unexpected dates")
    names = [*KEY, "instrument_id"]
    rows = [pq.ParquetFile(RAW / relative(year)).read(columns=names).to_pandas(date_as_object=False)
            for year in range(BEGIN, LAST + 1)]
    ids = pd.concat(rows, ignore_index=True).merge(mix, on=["instrument_id", "trade_date"], how="inner",
                                                  validate="one_to_one")
    if len(ids) != len(mix):
        raise ValueError("Minute flags do not resolve to the frozen security-day identity")
    ids["no_trade_in_window"] = ids.near_zero_shares | ids.near_invalid_volume
    ids = ids.set_index(KEY)
    qualities = {"close": ["no_trade_in_window", "near_outside_daily_range"], "vwap": ["tail_outside_daily_range"]}
    results, quarantined = {}, []
    for horizon in (1, 5):
        safe = days[-1 - horizon - 2].astype(object)
        entry, exit_ = "entry_date", f"exit{horizon}d_date"
        targets = [f"{prefix}{horizon}d" for prefix in qualities]
        current = pd.concat([pq.read_table(RAW / relative(year), columns=[*KEY, entry, exit_, *targets],
                                           filters=[("trade_date", "<=", safe)]).to_pandas(date_as_object=False)
                             for year in range(BEGIN, LAST + 1)], ignore_index=True)
        for prefix, qcols in qualities.items():
            name = f"{prefix}{horizon}d"
            part = current.loc[current[name].notna(), [*KEY, entry, exit_, name]].copy()
            flagged = [ids[qcols].reindex(pd.MultiIndex.from_frame(part[["security_id", day]].rename(columns={day: "trade_date"})),
                                          fill_value=False).set_axis(part.index) for day in (entry, exit_)]
            affected = pd.concat([flagged[0].add_prefix("entry_"), flagged[1].add_prefix("exit_")], axis=1)
            any_quality = affected.any(axis=1)
            flagged_counts = {c: int((flagged[0][c] | flagged[1][c]).sum()) for c in qcols}
            record = {"valid": len(part), "flagged": int(any_quality.sum()), **flagged_counts,
                      "max_return_all": float(part[name].max())}
            if prefix == "close":
                zero = flagged[0]["no_trade_in_window"] | flagged[1]["no_trade_in_window"]
                record.update(max_return_verified_window=float(part.loc[~zero, name].max()),
                              verified_window_count=int((~zero).sum()))
            results[name] = record
            selected = part.loc[any_quality].rename(columns={name: "original_return", exit_: "exit_date"}).assign(target=name)
            quarantined.append(selected.join(affected.loc[any_quality]))
    audit = pd.concat(quarantined, ignore_index=True).sort_values([*KEY, "target"])
    audit.to_parquet(OUTPUT / "label_quality_overlay.parquet", index=False)
    save_json(OUTPUT / "label_quality.json", {"holdout_accessed": False, "targets": results,
                                            "use": "Only for label validation; fields can depend on entry and exit information."})
    print(results, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--step", choices=("preprocessing", "labels", "label-quality"), default="preprocessing")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    if args.step == "labels":
        audit_labels()
        return
    if args.step == "label-quality":
        audit_label_quality()
        return
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        results = list(workers.map(audit_preprocessing, range(BEGIN, LAST + 1)))
    save_json(OUTPUT / "preprocessing.json", {"holdout_accessed": False, "years": results})


if __name__ == "__main__":
    main()
