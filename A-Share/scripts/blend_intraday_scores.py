"""Blend the current daily anchor with observable pre-trade path models."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file
from quant_research.close1d_baselines import Study, score_output
from build_close5d_sharpe_scores import ranks
from stage_close1d_research_replay import load_json

OUTPUT = ROOT / "data/processed/a_share_path_blend_scores_v20"


def run():
    if (OUTPUT / "manifest.json").exists():
        return
    parent = ROOT / "data/processed/a_share_execution_window_scores_v8"
    rec = load_json(parent / "manifest.json")
    path = parent / rec["scores"]["path"]
    assert not rec["holdout_accessed"] and sha256_file(path) == rec["scores"]["sha256"]
    fields = ["security_id", "trade_date", "instrument_id", "available_date"]
    book = pq.read_table(path, columns=[*fields, "old_defensive_score"])
    keys = book.select(fields)
    dates = keys["trade_date"].to_numpy()
    assert dates.max() < np.datetime64("2025-01-01")
    anchor = ranks(book["old_defensive_score"].to_numpy(), dates)
    predictions = {}
    evidence = {}
    factor_columns = set(rec["factor_columns"])
    for name in [
        "a_share_pretrade_path_scores_v18",
        "a_share_pretrade_path_rank_scores_v19",
    ]:
        root = ROOT / "data/processed" / name
        m = load_json(root / "manifest.json")
        source = root / m["scores"]["path"]
        assert (
            not m["holdout_accessed"]
            and m["pretrade_feature_time"] == "14:45"
            and sha256_file(source) == m["scores"]["sha256"]
        )
        factor_columns.update(m["factor_columns"])
        heads = [c for c in m["strategies"].values() if c.endswith("_defensive_score")]
        table = pq.read_table(source, columns=[*fields, *heads])
        assert table.select(fields).equals(keys)
        for column in heads:
            branch = column.removesuffix("_defensive_score")
            fresh = ranks(table[column].to_numpy(), dates)
            for weight in [0.5, 0.75]:
                predictions[f"{branch}_old{round(weight*100)}"] = (
                    weight * anchor + (1 - weight) * fresh
                )
        evidence[name] = sha256_file(root / "manifest.json")
    labels = ROOT / "data/processed/a_share_execution_window_labels_v8"
    m = load_json(labels / "manifest.json")
    parts = []
    for year in range(2020, 2025):
        p = m["partitions"][str(year)]
        source = labels / p["path"]
        assert sha256_file(source) == p["sha256"]
        parts.append(
            pq.read_table(
                source,
                columns=["security_id", "trade_date", "vwap5d", "label5d_known_date"],
                filters=[("label5d_known_date", "<", pd.Timestamp("2025-01-01"))],
            ).to_pandas(date_as_object=False)
        )
    joined = keys.to_pandas(date_as_object=False).merge(
        pd.concat(parts, ignore_index=True),
        on=["security_id", "trade_date"],
        how="left",
        validate="one_to_one",
    )
    study = Study(
        np.empty((0, 0)),
        joined.vwap5d.to_numpy(),
        dates,
        joined.label5d_known_date.to_numpy(),
        keys,
        {},
    )
    expected = {"rows": len(joined), "eligible_rows": int(np.isfinite(study.y).sum())}
    result = score_output(OUTPUT, Path("fitted"), predictions, study, 0, expected, 30)
    metadata = {
        key: rec[key]
        for key in [
            "holdout_accessed",
            "target",
            "fold",
            "transform",
            "minimum_listing_age_days",
            "listing_age_source_sha256",
            "listing_notices_sha256",
            "prepared_manifest_sha256",
            "factor_columns",
        ]
        if key in rec
    }
    receipt = {
        **metadata,
        **result,
        "factor_columns": sorted(factor_columns),
        "strategies": {
            f"rankx_pathblend_{name}_vwap5d": f"{name}_score" for name in predictions
        },
        "pretrade_feature_time": "14:45",
        "prediction_available_time": "14:45",
        "prediction_supported_available_end_exclusive": "2025-01-01",
        "order_submission": "14:49",
        "label_window": ["14:50", "14:55"],
        "anchor_manifest_sha256": sha256_file(parent / "manifest.json"),
        "evidence": evidence,
        "training": "No additional fitting. All component models are pre-2020; fixed weights .5/.75 chosen as research comparisons.",
        "runner_sha256": sha256_file(Path(__file__)),
    }
    (OUTPUT / "manifest.partial").write_text(json.dumps(receipt, indent=2) + "\n")
    (OUTPUT / "manifest.partial").replace(OUTPUT / "manifest.json")


if __name__ == "__main__":
    run()
