"""Training-only factor group directions for decile portfolio comparisons."""

import numpy as np


def weight_matrix(membership, factor_names: list[str], label: str) -> np.ndarray:
    """Build signed, equal-within-bin factor weights from training ICs.

    Each factor receives sign(training_ic) / number of factors in its bin.
    Rows follow ``factor_names`` and columns correspond to bins 1 through 10.
    """
    required = {"label", "bin", "factor", "training_ic"}
    if not hasattr(membership, "columns") or not required.issubset(membership.columns):
        raise ValueError("membership must contain label, bin, factor, and training_ic columns")
    if not isinstance(factor_names, list) or not factor_names:
        raise ValueError("factor_names must be a nonempty list")
    if len(set(factor_names)) != len(factor_names):
        raise ValueError("factor_names must be unique")
    selected = membership.loc[membership["label"] == label, ["bin", "factor", "training_ic"]]
    if selected.empty:
        raise ValueError("No membership rows for label")
    if selected["factor"].isna().any() or selected["factor"].duplicated().any():
        raise ValueError("Each factor must occur exactly once per label")
    if not set(selected["factor"]).issubset(factor_names):
        raise ValueError("Unknown factor in membership")
    try:
        bins = selected["bin"].to_numpy(dtype=np.float64)
        ics = selected["training_ic"].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Bin and training_ic values must be numeric") from exc
    expected = np.arange(1, 11, dtype=np.float64)
    if not np.isfinite(bins).all() or not np.isin(bins, expected).all():
        raise ValueError("Bins must be integers 1 through 10")
    if not np.isfinite(ics).all():
        raise ValueError("training_ic values must be finite")
    counts = np.bincount(bins.astype(int), minlength=11)
    if any(counts[group] == 0 for group in range(1, 11)):
        raise ValueError("Every bin 1 through 10 must be nonempty")
    result = np.zeros((len(factor_names), 10), dtype=np.float64)
    positions = {name: i for i, name in enumerate(factor_names)}
    for bin_value, factor, ic in zip(bins, selected["factor"], ics):
        result[positions[factor], int(bin_value) - 1] = np.sign(ic) / counts[int(bin_value)]
    return result


def score_groups(rank_values, weights) -> np.ndarray:
    """Apply fixed training-derived factor weights to ranked factor values."""
    ranks = np.asarray(rank_values)
    matrix = np.asarray(weights)
    if ranks.ndim != 2 or matrix.ndim != 2 or ranks.shape[1] != matrix.shape[0]:
        raise ValueError("rank_values and weights must be compatible 2D arrays")
    if not np.isfinite(ranks).all() or not np.isfinite(matrix).all():
        raise ValueError("rank_values and weights must be finite")
    return ranks.astype(np.float64) @ matrix.astype(np.float64)
