from datetime import date

import pandas as pd

from quant_research.financial_timing import releases_asof


def test_reports_wait_until_next_open_and_revisions_do_not_backfill():
    sessions = pd.DatetimeIndex(["2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01"])
    rows = pd.DataFrame([
        {"security_id": "sh.600000", "report_period": "2026-09-30", "announcement_date": "2026-11-25", "revision": 0, "earnings": 10},
        {"security_id": "sh.600000", "report_period": "2026-09-30", "announcement_date": "2026-11-27", "revision": 1, "earnings": 12},
        {"security_id": "sh.600000", "report_period": "2026-06-30", "announcement_date": "2026-11-28", "revision": 0, "earnings": 8},
        {"security_id": "sh.600001", "report_period": "2026-09-30", "announcement_date": None, "revision": 0, "earnings": 99},
    ])
    assert releases_asof(rows, sessions, date(2026, 11, 25)).empty
    november_26 = releases_asof(rows, sessions, date(2026, 11, 26))
    assert november_26["earnings"].tolist() == [10]
    assert november_26["financial_available_date"].dt.date.tolist() == [date(2026, 11, 26)]
    assert releases_asof(rows, sessions, date(2026, 11, 27))["earnings"].tolist() == [10]
    assert releases_asof(rows, sessions, date(2026, 11, 30))["earnings"].tolist() == [8, 12]
