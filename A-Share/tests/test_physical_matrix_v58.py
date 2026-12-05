from copy import deepcopy
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_physical_matrix_v58 import PASSED, complete_journal, terminal_stock_marks


def objects():
    plan = dict(
        specs=[dict(id="a"), dict(id="b")],
        holdout_accessed=False,
        primary_performance_accepted=False,
        failed_accounts_excluded_from_leaderboards=False,
    )
    journal = dict(
        planned=2,
        finished=2,
        results=[dict(id=i, status=PASSED) for i in ("a", "b")],
        status_counts={PASSED: 2},
        holdout_accessed=False,
        primary_performance_accepted=False,
    )
    return plan, journal


@pytest.mark.parametrize("change", ["omit", "duplicate", "replace", "failed", "counts"])
def test_matrix_gate_rejects_survivor_selection_or_inconsistent_results(change):
    plan, journal = objects()
    assert set(complete_journal(journal, plan)) == {"a", "b"}
    if change == "omit":
        journal["results"].pop()
        journal["finished"] = 1
    elif change == "duplicate":
        journal["results"][1]["id"] = "a"
    elif change == "replace":
        journal["results"][1]["id"] = "foreign_old_account"
    elif change == "failed":
        journal["results"][1]["status"] = "REQUIRES_REVIEW_NO_PERFORMANCE"
        journal["status_counts"] = {PASSED: 1, "REQUIRES_REVIEW_NO_PERFORMANCE": 1}
    else:
        journal["status_counts"] = {PASSED: 3}
    with pytest.raises(ValueError):
        complete_journal(journal, plan)


@pytest.mark.parametrize("key", ["holdout_accessed", "primary_performance_accepted"])
def test_matrix_gate_rejects_unsafe_declarations(key):
    plan, journal = objects()
    for target in ("plan", "journal"):
        p, j = deepcopy(plan), deepcopy(journal)
        (p if target == "plan" else j)[key] = True
        with pytest.raises(ValueError):
            complete_journal(j, p)


def test_terminal_review_preserves_cash_claim_but_rejects_stale_stock_claim():
    cutoffs = pd.Series({"sz.300090": pd.Timestamp("2020-08-26")})
    frame = pd.DataFrame(
        [
            dict(
                security_id="sz.300090", trade_date="2020-08-25", stock_claim=10, mark=4
            ),
            dict(
                security_id="sz.300090", trade_date="2020-08-26", stock_claim=0, mark=4
            ),
            dict(
                security_id="sz.300090", trade_date="2020-08-26", stock_claim=10, mark=0
            ),
        ]
    )
    assert terminal_stock_marks(frame, cutoffs, "stock_claim") == 1
    frame.loc[2, "mark"] = 4
    with pytest.raises(ValueError, match="stock claim"):
        terminal_stock_marks(frame, cutoffs, "stock_claim")
