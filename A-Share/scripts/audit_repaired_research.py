"""Audit the repaired primary chain and all screened daily factor transformations."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.research_boundary import (
    assert_research_manifest,
    assert_research_dates,
)
from build_repaired_research import DEST, LABELS, INPUTS, SID, END, load, save, relative


def audit_year(year):
    data_manifest = load(DEST / "manifest.json")
    prepared = load(INPUTS / "manifest.json")
    record = prepared["partitions"][str(year)]
    raw_path = DEST / relative(year)
    assert (
        sha256_file(raw_path)
        == record["source_sha256"]
        == data_manifest["partitions"][relative(year)]["sha256"]
    )
    factors = prepared["factor_columns"]
    raw = (
        pq.ParquetFile(raw_path)
        .read(columns=["security_id", "trade_date", *factors])
        .to_pandas(date_as_object=False)
    )
    features = {}
    for name in ["rankx", "zscore"]:
        rec = record["files"][name]
        path = INPUTS / rec["path"]
        assert sha256_file(path) == rec["sha256"]
        features[name] = pq.ParquetFile(path).read().to_pandas(date_as_object=False)
    x = features["rankx"]
    z = features["zscore"]
    assert_research_dates(x.trade_date)
    keys = pd.MultiIndex.from_frame(x[["security_id", "trade_date"]])
    source = raw.set_index(["security_id", "trade_date"]).reindex(keys)
    assert len(source) == len(x)
    dates = x.trade_date.to_numpy()
    cuts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(x)]
    changed_cells = 0
    for a, b in zip(cuts[:-1], cuts[1:]):
        values = source.iloc[a:b][factors].to_numpy(copy=True)
        missing = np.isnan(values)
        donors = np.isfinite(values)
        medians = np.zeros(len(factors))
        present = donors.any(0)
        medians[present] = np.nanmedian(
            np.where(donors[:, present], values[:, present], np.nan), axis=0
        )
        np.copyto(values, medians, where=missing)
        rank = pd.DataFrame(values).rank(method="average").to_numpy()
        rank = 2 * (rank - 1) / (b - a - 1) - 1 if b - a > 1 else np.zeros_like(values)
        np.testing.assert_allclose(x.iloc[a:b][factors], rank, atol=5e-15, rtol=0)
        # Independent, translation-stable finite population moments.
        assert np.isfinite(values).all()
        shifted = values - values[0]
        sd = shifted.std(axis=0, ddof=0)
        expected = np.divide(
            shifted - shifted.mean(0), sd, out=np.zeros_like(shifted), where=sd > 0
        )
        np.testing.assert_allclose(z.iloc[a:b][factors], expected, atol=2e-7, rtol=1e-9)
        changed_cells += int(missing.sum())
    rec = record["files"]["targets"]
    assert sha256_file(INPUTS / rec["path"]) == rec["sha256"]
    targets = pd.read_parquet(INPUTS / rec["path"])
    for fold in prepared["folds"]:
        if f"train_{fold}_eligible" in targets:
            mask = targets[f"train_{fold}_eligible"]
            assert_research_dates(
                targets.loc[mask, "label1d_known_date"], end=f"{fold}-01-01"
            )
    for field in data_manifest["target_columns"]:
        known = (
            "diagnostic_known_date"
            if field in {"signal_close1d", "overnight_to_entry", "intraday_t1"}
            else (
                "label5d_known_date" if field.endswith("5d") else "label1d_known_date"
            )
        )
        bad = pq.read_table(raw_path, columns=[field], filters=[(known, ">=", END)])
        assert not np.isfinite(bad[field].to_numpy()).any(), (year, field)
    return dict(
        year=year,
        rows=len(x),
        factor_cells=len(x) * len(factors),
        imputed_cells=changed_cells,
        dates=len(cuts) - 1,
    )


def run():
    for root in [DEST, INPUTS, LABELS]:
        assert_research_manifest(load(root / "manifest.json"))
    # The historical witness is the expected economic correction, not a newly fitted rule.
    frame = pd.concat(
        [
            pd.read_parquet(DEST / relative(year), filters=[("security_id", "=", SID)])
            for year in range(2010, 2025)
        ],
        ignore_index=True,
    )
    frame.trade_date = pd.to_datetime(frame.trade_date)
    selected = frame.loc[frame.trade_date.eq("2013-06-21")].iloc[0]
    np.testing.assert_allclose(
        [selected.open, selected.high, selected.low, selected.close],
        [10.04, 10.37, 9.80, 10.03],
        atol=0,
        rtol=0,
    )
    nxt = frame.loc[frame.trade_date.eq("2013-06-24")].iloc[0]
    assert nxt.qfq_history_multiplier == 1
    expected = pq.read_table(
        ROOT
        / "data/processed/a_share_verified_daily_repair_impact_v1/label_changes.parquet"
    ).to_pandas()
    reference = frame.set_index("trade_date")
    for r in expected.itertuples():
        np.testing.assert_allclose(
            reference.at[pd.Timestamp(r.trade_date), r.field],
            r.after,
            atol=2e-12,
            rtol=1e-10,
        )
    bars = pd.read_parquet(DEST / "five_minute/replacements.parquet")
    daily = pd.read_parquet(DEST / "provenance/security_after_qfq.parquet")
    scale = pd.Series(
        daily.qfq_log_scale.to_numpy(), index=pd.to_datetime(daily.trade_date)
    )
    multiplier = np.exp(
        scale.reindex(pd.to_datetime(bars.trade_date)).to_numpy()
        - scale.reindex(pd.to_datetime(bars.anchor_date)).to_numpy()
    )
    np.testing.assert_allclose(bars.qfq_multiplier, multiplier, rtol=1e-13, atol=1e-13)
    for col in ["open", "high", "low", "close"]:
        np.testing.assert_allclose(
            bars["qfq_" + col], bars[col] * multiplier, rtol=1e-13, atol=1e-13
        )
    assert_research_dates(bars.trade_date)
    # Recheck all dates and securities, including other stocks affected by changed cross-sectional ranks.
    with ProcessPoolExecutor(max_workers=3) as pool:
        stats = list(pool.map(audit_year, range(2010, 2025)))
    result = dict(
        security_id=SID,
        repaired_ohlc=[10.04, 10.37, 9.80, 10.03],
        next_history_multiplier=float(nxt.qfq_history_multiplier),
        verified_material_label_changes=len(expected),
        minute_bars=len(bars),
        factor_cells=sum(s["factor_cells"] for s in stats),
        screened_rows=sum(s["rows"] for s in stats),
        partitions=stats,
        holdout_outcomes_used=False,
        daily_manifest_sha256=sha256_file(DEST / "manifest.json"),
        prepared_manifest_sha256=sha256_file(INPUTS / "manifest.json"),
        labels_manifest_sha256=sha256_file(LABELS / "manifest.json"),
        runner_sha256=sha256_file(Path(__file__)),
    )
    save(DEST / "audit.json", result)
    print({k: v for k, v in result.items() if k != "partitions"}, flush=True)


if __name__ == "__main__":
    run()
