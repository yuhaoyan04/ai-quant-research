"""Research-only feature extension with preheat, repaired lineage and independent audit."""

import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import assert_research_dates
from quant_research.feature_expansion import (
    NAMES,
    FAMILIES,
    calculate_segment,
    reference_segment,
)

OUTPUT = ROOT / "data/processed/a_share_feature_expansion_v28"
GROUPS = None


def chunk(job):
    i, indices = job
    path = OUTPUT / "chunks" / f"{i:04d}.parquet"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if sha256_file(path) != old["sha256"]:
            raise ValueError(path)
        return old
    pieces = []
    checked = 0
    errors = []
    for position in indices:
        frame = GROUPS[position]
        for _, segment in frame.groupby("qfq_segment_start_session", sort=False):
            segment = segment.reset_index(drop=True)
            if len(segment) < 20:
                continue
            values = calculate_segment(segment)
            if position == indices[0] and len(segment) >= 80:
                ref = reference_segment(segment.iloc[:160])
                actual = values.iloc[:160].to_numpy()
                expected = ref.to_numpy()
                # Pandas rolling covariance has rounding noise for near-flat input.
                if not np.allclose(
                    actual, expected, rtol=1e-5, atol=2e-7, equal_nan=True
                ):
                    errors.append(str(segment.security_id.iloc[0]))
                checked += int(np.isfinite(expected).sum())
            pieces.append(
                pd.concat(
                    [
                        segment[["security_id", "trade_date"]].reset_index(drop=True),
                        values,
                    ],
                    axis=1,
                )
            )
    if errors:
        raise ValueError(f"Independent formula check failed: {errors}")
    result = pd.concat(pieces, ignore_index=True)
    result = result.loc[pd.to_datetime(result.trade_date).ge("2010-01-01")]
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(path, index=False)
    out = {
        "path": str(path.relative_to(OUTPUT)),
        "sha256": sha256_file(path),
        "rows": len(result),
        "independent_cells": checked,
    }
    receipt.write_text(json.dumps(out, indent=2) + "\n")
    return out


def run():
    global GROUPS
    if (OUTPUT / "manifest.json").exists():
        return
    source = ROOT / "data/processed/daily_qfq_amount_verified_v1"
    m = json.loads((source / "manifest.json").read_text())
    pieces = []
    hashes = {}
    columns = [
        "security_id",
        "trade_date",
        "session_id",
        "qfq_segment_start_session",
        "qfq_log_scale",
        "open",
        "high",
        "low",
        "close",
        "pre_close",
        "amount",
        "canonical_security_day",
        "observed_trade",
    ]
    for year in range(2006, 2025):
        rel = f"daily/year={year}/data.parquet"
        p = source / rel
        assert sha256_file(p) == m["partitions"][rel]["sha256"]
        hashes[rel] = m["partitions"][rel]["sha256"]
        pieces.append(pq.ParquetFile(p).read(columns=columns).to_pandas())
    frame = pd.concat(pieces, ignore_index=True)
    del pieces
    patch = (
        ROOT
        / "data/processed/a_share_repaired_research_v24/provenance/security_after_qfq.parquet"
    )
    fixed = pq.ParquetFile(patch).read(columns=columns).to_pandas()
    frame = pd.concat(
        [frame.loc[~frame.security_id.eq("sz.000018")], fixed], ignore_index=True
    )
    frame = frame.loc[
        frame.canonical_security_day
        & frame.observed_trade
        & frame.qfq_segment_start_session.notna()
    ].copy()
    assert_research_dates(frame.trade_date)
    frame = frame.sort_values(["security_id", "trade_date"])
    assert not frame.duplicated(["security_id", "trade_date"]).any()
    GROUPS = [
        g.reset_index(drop=True) for _, g in frame.groupby("security_id", sort=False)
    ]
    del frame
    jobs = [
        (i, list(range(j, min(j + 48, len(GROUPS)))))
        for i, j in enumerate(range(0, len(GROUPS), 48))
    ]
    print("Causal feature groups", len(GROUPS), "chunks", len(jobs), flush=True)
    with ProcessPoolExecutor(
        max_workers=12, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        receipts = []
        for result in pool.map(chunk, jobs):
            receipts.append(result)
            if len(receipts) % 10 == 0:
                print("Feature chunks", len(receipts), "/", len(jobs), flush=True)
    dataset = ds.dataset([str(OUTPUT / r["path"]) for r in receipts], format="parquet")
    partitions = {}
    audits = []
    prepared = ROOT / "data/processed/a_share_seasoned_inputs_repaired_v24"
    pm = json.loads((prepared / "manifest.json").read_text())
    for year in range(2010, 2025):
        raw = dataset.to_table(
            filter=(ds.field("trade_date") >= pd.Timestamp(f"{year}-01-01"))
            & (ds.field("trade_date") < pd.Timestamp(f"{year+1}-01-01"))
        ).to_pandas()
        keys = (
            pq.ParquetFile(
                prepared / pm["partitions"][str(year)]["files"]["rankx"]["path"]
            )
            .read(columns=["security_id", "trade_date"])
            .to_pandas()
        )
        raw = keys.merge(
            raw, on=["security_id", "trade_date"], how="left", validate="one_to_one"
        )
        assert len(raw) == len(keys)
        x = raw[NAMES].to_numpy()
        for j, name in enumerate(NAMES):
            audits.append(
                dict(
                    year=year,
                    factor=name,
                    rows=len(raw),
                    finite=int(np.isfinite(x[:, j]).sum()),
                    missing=int(np.isnan(x[:, j]).sum()),
                    infinite=int(np.isinf(x[:, j]).sum()),
                )
            )
        path = OUTPUT / f"raw/year={year}/data.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(path, index=False)
        partitions[str(year)] = {
            "path": str(path.relative_to(OUTPUT)),
            "sha256": sha256_file(path),
            "rows": len(raw),
        }
        print("Aligned raw features", year, len(raw), flush=True)
    qc = pd.DataFrame(audits)
    qc.to_csv(OUTPUT / "coverage.csv", index=False)
    assert qc.infinite.sum() == 0
    totals = qc.groupby("factor")[["finite", "rows"]].sum()
    coverage = totals.finite / totals.rows
    if (coverage < 0.60).any():
        raise ValueError(f"Coverage gate failed {coverage[coverage<.60]}")
    result = {
        "protocol": "feature_expansion_v28",
        "holdout_accessed": False,
        "research_end_exclusive": "2025-01-01",
        "factor_columns": NAMES,
        "families": FAMILIES,
        "partitions": partitions,
        "source_hashes": hashes,
        "repair_sha256": sha256_file(patch),
        "prepared_manifest_sha256": sha256_file(prepared / "manifest.json"),
        "raw_missing_policy": "Preserve in raw; same-day median/all-missing zero at model input only",
        "minimum_coverage": float(coverage.min()),
        "independently_verified_cells": sum(r["independent_cells"] for r in receipts),
        "chunks": receipts,
        "builder_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
