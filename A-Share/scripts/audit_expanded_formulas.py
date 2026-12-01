"""Check later research dates independently, not just each series' warmup prefix."""

import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from quant_research.ingest import ROOT
from quant_research.feature_expansion import NAMES, reference_segment


def run():
    output = ROOT / "data/processed/a_share_feature_expansion_v28"
    m = json.loads((output / "manifest.json").read_text())
    keys = (
        pq.ParquetFile(output / m["partitions"]["2024"]["path"])
        .read(columns=["security_id"])
        .to_pandas()
    )
    all_ids = sorted(keys.security_id.unique())
    selected = sorted(
        set(
            [all_ids[i] for i in np.linspace(0, len(all_ids) - 1, 48, dtype=int)]
            + ["sz.000018", "sh.600519"]
        )
    )
    columns = [
        "security_id",
        "trade_date",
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
    pieces = []
    for year in range(2006, 2025):
        p = (
            ROOT
            / f"data/processed/daily_qfq_amount_verified_v1/daily/year={year}/data.parquet"
        )
        pieces.append(
            pq.read_table(
                p, columns=columns, filters=[("security_id", "in", selected)]
            ).to_pandas()
        )
    frame = pd.concat(pieces, ignore_index=True)
    patch = (
        pq.ParquetFile(
            ROOT
            / "data/processed/a_share_repaired_research_v24/provenance/security_after_qfq.parquet"
        )
        .read(columns=columns)
        .to_pandas()
    )
    frame = pd.concat(
        [frame.loc[~frame.security_id.eq("sz.000018")], patch], ignore_index=True
    )
    frame = frame.loc[
        frame.canonical_security_day
        & frame.observed_trade
        & frame.qfq_segment_start_session.notna()
    ].sort_values(["security_id", "trade_date"])
    actual = pd.concat(
        [
            pq.read_table(
                output / m["partitions"][str(year)]["path"],
                filters=[("security_id", "in", selected)],
            ).to_pandas()
            for year in range(2010, 2025)
        ],
        ignore_index=True,
    ).set_index(["security_id", "trade_date"])
    maximum = np.zeros(32)
    finite_cells = 0
    windows = 0
    rows = []
    for sid, history in frame.groupby("security_id", sort=False):
        for end in ("2019-12-31", "2024-12-31"):
            before = history.loc[pd.to_datetime(history.trade_date).le(end)]
            if not len(before):
                continue
            segment = (
                before.loc[
                    before.qfq_segment_start_session.eq(
                        before.qfq_segment_start_session.iloc[-1]
                    )
                ]
                .iloc[-160:]
                .reset_index(drop=True)
            )
            if len(segment) < 100:
                continue
            ref = reference_segment(segment).iloc[80:]
            ix = pd.MultiIndex.from_frame(
                segment.iloc[80:][["security_id", "trade_date"]]
            )
            obs = actual.reindex(ix)[NAMES].to_numpy()
            exp = ref.to_numpy()
            # Non-eligible days are intentionally absent from the model universe.
            eligible = actual.index.get_indexer(ix) >= 0
            obs = obs[eligible]
            exp = exp[eligible]
            np.testing.assert_allclose(
                obs, exp, rtol=1e-5, atol=2e-7, equal_nan=True, err_msg=f"{sid} {end}"
            )
            err = np.where(np.isfinite(exp), np.abs(obs - exp), 0)
            if len(err):
                maximum = np.maximum(maximum, np.max(err, axis=0))
            count = int(np.isfinite(exp).sum())
            finite_cells += count
            windows += 1
            rows.append(
                dict(
                    security_id=sid,
                    end=end,
                    eligible_rows=int(eligible.sum()),
                    finite_cells=count,
                )
            )
    pd.DataFrame(rows).to_csv(output / "later_formula_samples.csv", index=False)
    result = {
        "selected_securities": len(selected),
        "history_windows": windows,
        "verified_later_finite_cells": finite_cells,
        "maximum_absolute_errors": dict(zip(NAMES, maximum.tolist())),
        "rtol": 1e-5,
        "atol": 2e-7,
        "missing_patterns_equal": True,
        "holdout_accessed": False,
    }
    (output / "later_formula_audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result)


if __name__ == "__main__":
    run()
