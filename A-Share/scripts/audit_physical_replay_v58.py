"""Base arithmetic plus an independent known-closure terminal-value check."""

from datetime import date
import json
from pathlib import Path

import pandas as pd

from audit_physical_replay_v57 import audit as arithmetic_audit
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


def audit(path):
    path = Path(path)
    result = arithmetic_audit(path)
    closures = pd.read_csv(path.parent.parent / "inputs/closure_notices.csv")
    positions = pd.read_parquet(path / "positions.parquet")
    checks = 0
    for e in closures.itertuples():
        day = pd.to_datetime(positions.trade_date)
        # Date-only notices become usable the following session; never infer
        # public availability from a vendor's unverified ingestion timestamp.
        selected = positions.loc[
            positions.security_id.eq(e.security_id)
            & day.gt(pd.Timestamp(e.published_on))
            & day.ge(pd.Timestamp(e.closed_on))
            & positions.shares.gt(0)
        ]
        assert selected.mark.eq(0).all() and selected.value.eq(0).all(), e.security_id
        checks += len(selected)
    result = dict(
        result,
        source_sha256=digest(__file__),
        base_arithmetic_source_sha256=result["source_sha256"],
        terminal_position_rows_checked=checks,
        known_financial_delisting_values_checked=True,
        primary_performance_accepted=False,
    )
    write_json(path / "physical_accounting_acceptance.json", result)
    return result
