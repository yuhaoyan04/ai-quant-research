"""Audit uncertainty and gain concentration on the frozen 2020–2024 return archives."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import pandas as pd

from index_build.paired_evidence import paired_sensitivity
from index_build.weekly_enhancement import WEEKLY
from index_paths import ENHANCEMENT


SOURCE = ENHANCEMENT / "analysis/csi1000-frozen-scores-turnover-v3"
WINDOWS = {"2022–2024": ("2022-01-01", "2024-12-31"), "2024": ("2024-01-01", "2024-12-31")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence, lineage = [], {}
    for bp in (10, 20):
        payload = (SOURCE / f"cost-{bp}/daily.csv").read_bytes()
        lineage[f"cost-{bp}/daily.csv"] = sha256(payload).hexdigest()
        rows = pd.read_csv(BytesIO(payload), usecols=["trade_date", "strategy", "net_return"], dtype={"trade_date": str})
        if rows.empty or not rows.trade_date.between("2020-01-01", "2024-12-31").all():
            raise ValueError("This audit only accepts the previously observed 2020–2024 archive")
        books = rows.loc[rows.strategy.isin([WEEKLY.primary_strategy, WEEKLY.passive_control])]
        returns = books.pivot(index="trade_date", columns="strategy", values="net_return")
        for window, (start, end) in WINDOWS.items():
            sample = returns.loc[start:end]
            result = paired_sensitivity(sample[WEEKLY.primary_strategy], sample[WEEKLY.passive_control])
            evidence.append(result.assign(window=window, start=sample.index[0], end=sample.index[-1], fee_bp=bp))
    args.output.mkdir(parents=True)
    pd.concat(evidence, ignore_index=True).to_csv(args.output / "paired_sensitivity.csv", index=False, float_format="%.10f")
    (args.output / "manifest.json").write_text(json.dumps({
        "scope": "previously_observed_return_archive", "strategy": WEEKLY.primary_strategy,
        "benchmark": WEEKLY.passive_control, "input_sha256": lineage, "candidate_selection": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
