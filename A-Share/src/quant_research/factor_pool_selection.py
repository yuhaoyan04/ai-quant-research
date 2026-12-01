"""Outcome-free family/coverage and training RankX correlation selection."""

from collections import Counter
import json
from pathlib import Path
import numpy as np


def read_pool_year(root, year, factors=None, eligible_only=True):
    """Read only selected raw X columns. Targets and sealed years are unavailable here."""
    if not 2010 <= int(year) < 2025:
        raise PermissionError(
            "Only 2010-2024 raw research factor partitions are available"
        )
    import pyarrow.parquet as pq
    from quant_research.experiment_registry import sha256_file

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest["holdout_accessed"]
        or manifest["research_end_exclusive"] != "2025-01-01"
    ):
        raise ValueError("Unexpected factor-pool boundary")
    names = manifest["factor_columns"] if factors is None else list(factors)
    if len(set(names)) != len(names) or set(names) - set(manifest["factor_columns"]):
        raise ValueError(
            "Unknown/duplicate factor, pending statement field or target requested"
        )
    part = manifest["partitions"][str(year)]
    path = root / part["path"]
    if sha256_file(path) != part["sha256"]:
        raise ValueError("Factor partition changed")
    frame = pq.read_table(
        path,
        columns=[
            "security_id",
            "trade_date",
            "instrument_id",
            "available_date",
            "research_eligible",
            *names,
        ],
        filters=[("research_eligible", "=", True)] if eligible_only else None,
    ).to_pandas()
    frame.attrs["raw_imputation"] = False
    frame.attrs["selection_uses_outcomes"] = False
    frame.attrs["cross_section_note"] = (
        "Six stored cross-sectional terms use the existing research_eligible universe; recompute them if the pool definition changes."
    )
    return frame


def select(
    catalog,
    coverage,
    names,
    correlation,
    *,
    families=None,
    minimum_coverage=0.8,
    maximum_correlation=0.98,
    max_per_family=None,
):
    if (
        not 0 <= minimum_coverage <= 1
        or maximum_correlation is not None
        and not 0 <= maximum_correlation <= 1
    ):
        raise ValueError("Invalid coverage/correlation bound")
    if max_per_family is not None and max_per_family < 1:
        raise ValueError("Family cap must be positive")
    available = {m["name"]: m for m in catalog if m["status"] == "computed"}
    if len(available) != len(catalog):
        raise ValueError("Pending definitions cannot be selected as data")
    if set(names) != set(available) or correlation.shape != (len(names), len(names)):
        raise ValueError("Correlation catalog mismatch")
    if families is not None and set(families) - {m["family"] for m in catalog}:
        raise ValueError("Unknown family")
    index = {name: i for i, name in enumerate(names)}
    kept = []
    reasons = {}
    counts = Counter()
    # No IC or performance ordering: prefer coverage, then shorter declared warmup, then stable name order.
    ordered = sorted(
        names,
        key=lambda n: (
            -coverage[n],
            available[n].get("lookback_observations") or 100000,
            n,
        ),
    )
    for name in ordered:
        m = available[name]
        family = m["family"]
        if families is not None and family not in families:
            reasons[name] = "family_not_requested"
            continue
        if coverage[name] < minimum_coverage:
            reasons[name] = "training_coverage_below_threshold"
            continue
        if not np.isfinite(correlation[index[name], index[name]]):
            reasons[name] = "constant_or_undefined_in_training_rankx_sample"
            continue
        if max_per_family is not None and counts[family] >= max_per_family:
            reasons[name] = "family_budget"
            continue
        if kept and maximum_correlation is not None:
            correlations = np.abs(correlation[index[name], [index[k] for k in kept]])
            if np.any(correlations >= maximum_correlation):
                other = kept[int(np.nanargmax(correlations))]
                reasons[name] = f"rankx_redundant_with:{other}"
                continue
        kept.append(name)
        counts[family] += 1
    return {
        "selected": kept,
        "excluded": reasons,
        "family_counts": dict(counts),
        "minimum_coverage": minimum_coverage,
        "maximum_absolute_training_rankx_correlation": maximum_correlation,
        "correlation_scope": "RankX only; log/level need not be equivalent for raw or z-score inputs",
        "uses_outcomes": False,
    }
