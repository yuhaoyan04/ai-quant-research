from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_physical_matrix_v58 import METRICS, paired_comparisons, summarize


def case(**changes):
    return (
        dict(
            id="base",
            group="core",
            model="ridge",
            label="close5d",
            cut="2020-01-01",
            **{m: 1.0 for m in METRICS}
        )
        | changes
    )


def test_pairing_never_borrows_a_different_label_or_model_as_control():
    candidate = case(id="candidate", group="x", x="raw")
    assert (
        paired_comparisons(pd.DataFrame([case(), candidate])).delta_sharpe.iloc[0] == 0
    )
    for change in ({"label": "open5d"}, {"model": "xgb"}, {"cut": "2021-01-01"}):
        with pytest.raises(ValueError, match="Missing same-label"):
            paired_comparisons(pd.DataFrame([case(), candidate | change]))


def test_identical_portfolio_control_must_have_identical_account_results():
    duplicate = case(id="duplicate", group="portfolio", weights="equal", risk=0.0)
    paired_comparisons(pd.DataFrame([case(), duplicate]))
    with pytest.raises(ValueError, match="Duplicate equal-weight"):
        paired_comparisons(pd.DataFrame([case(), duplicate | {"sharpe": 1.1}]))


def test_summary_keeps_every_cut_and_does_not_silently_skip_undefined_metrics():
    rows = pd.DataFrame([case(sharpe=3), case(cut="2021-01-01", sharpe=-1)])
    g = summarize(rows, ["label", "model"], ["sharpe"]).iloc[0]
    assert (g.folds, g.sharpe_median, g.sharpe_min, g.sharpe_max) == (2, 1, -1, 3)
    with pytest.raises(ValueError, match="Repeated cut"):
        summarize(pd.concat([rows, rows.iloc[[0]]]), ["label", "model"], ["sharpe"])
    rows.loc[0, "sharpe"] = float("nan")
    with pytest.raises(ValueError, match="Undefined metrics"):
        summarize(rows, ["label", "model"], ["sharpe"])
