"""Quantify repairs on common raw keys; do not attribute strategy PnL to one bug."""

import pandas as pd
import numpy as np
from quant_research.ingest import ROOT

P = ROOT / "data/processed/a_share_audited_research_v49"
OLD = ROOT / "data/processed/a_share_repaired_research_v24"


def run():
    rows = []
    for year in range(2010, 2025):
        fields = ["security_id", "trade_date", "close1d", "close5d", "vwap5d"]
        # The old daily `vwap5d` was a broader closing window. The actual
        # frozen model target was `execution_vwap5d` (14:50–14:55). Compare
        # that identical definition; never count a definition change as repair.
        old = pd.read_parquet(
            OLD / f"daily/year={year}/data.parquet",
            columns=[*fields[:-1], "execution_vwap5d"],
        ).rename(columns={"execution_vwap5d": "vwap5d"})
        new = pd.read_parquet(P / f"daily/year={year}/data.parquet", columns=fields)
        old.trade_date = pd.to_datetime(old.trade_date).astype("datetime64[ns]")
        f = new.merge(
            old, on=fields[:2], validate="one_to_one", suffixes=("_new", "_old")
        )
        assert len(f) == len(old) == len(new)
        for name in fields[2:]:
            a, b = f[name + "_old"].to_numpy(), f[name + "_new"].to_numpy()
            both = np.isfinite(a) & np.isfinite(b)
            rows.append(
                dict(
                    year=year,
                    label=name,
                    rows=len(f),
                    both_valid=int(both.sum()),
                    became_valid=int((~np.isfinite(a) & np.isfinite(b)).sum()),
                    became_missing=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                    changed_common=int(
                        (both & ~np.isclose(a, b, atol=1e-10, rtol=1e-8)).sum()
                    ),
                )
            )
    pd.DataFrame(rows).to_csv(P / "label_repair_impact.csv", index=False)


if __name__ == "__main__":
    run()
