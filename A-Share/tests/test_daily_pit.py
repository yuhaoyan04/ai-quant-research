from datetime import date

import pandas as pd

from quant_research.daily_pit import match_reference, prepare_bars, reference_dates, reference_exchanges


def daily_row(code, trade_date, available_date, **fields):
    row = {
        "instrument_id": code, "security_id": "sz.300114", "trade_date": trade_date,
        "available_date": available_date, "adjustflag": "3", "trade_status": 1,
        "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100,
        "amount": 1050.0, "turn": 2.0, "pre_close": 10.0, "pct_chg": 5.0,
    }
    return {**row, **fields}


def test_timeline_preserves_alias_rows_and_counts_gaps_across_partitions():
    sessions = ["2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06"]
    session_ids = {day: index for index, day in enumerate(sessions)}
    next_open = dict(zip(sessions[:-1], sessions[1:], strict=True))
    state = {}
    old = daily_row("sz.300114", sessions[0], sessions[1])
    old_alias = daily_row("sz.300114", sessions[2], sessions[3], trade_status=0, volume=0)
    new_alias = daily_row("sz.302132", sessions[2], sessions[3], pct_chg=5.06)
    next_day = daily_row("sz.302132", sessions[3], sessions[4], pre_close=None)

    first = prepare_bars(pd.DataFrame([old]), "2024", session_ids, next_open, state)
    second = prepare_bars(pd.DataFrame([next_day, new_alias, old_alias]), "2025", session_ids, next_open, state)

    assert first["missing_sessions_since_prev_observation"].isna().all()
    assert second["canonical_security_day"].tolist() == [False, True, True]
    assert pd.isna(second.loc[0, "missing_sessions_since_prev_observation"])
    assert second.loc[1:, "missing_sessions_since_prev_observation"].tolist() == [1, 0]
    assert second["return_1d"].isna().all()
    assert not second.loc[1, "return_reference_consistent"]
    assert pd.isna(second.loc[2, "return_reference_consistent"])
    assert second.loc[1, "turnover_ratio"] == 0.02


def test_effective_code_change_keeps_the_listed_code_if_vendor_backfills_both():
    days = ["2018-12-20", "2018-12-21", "2018-12-24", "2018-12-25", "2018-12-26", "2018-12-27"]
    old, new = "sz.000022", "sz.001872"
    rows = [daily_row(code, day, available, security_id=code)
            for code in (old, new) for day, available in ((days[0], days[1]), (days[4], days[5]))]

    result = prepare_bars(pd.DataFrame(rows), "2018", dict(zip(days, range(len(days)), strict=True)),
                          dict(zip(days[:-1], days[1:], strict=True)), {}, code_changes=((old, new, days[4]),))

    assert result["observed_trade"].all()
    assert result["security_id"].eq(old).all()
    canonical = result[result["canonical_security_day"]]
    assert canonical["instrument_id"].tolist() == [old, new]
    assert canonical["missing_sessions_since_prev_observation"].iloc[-1] == 3


def test_reference_matching_uses_global_snapshot_without_future_or_stale_membership():
    days = [date(2025, 1, number).isoformat() for number in range(2, 6)]
    reference = pd.DataFrame({
        "asof_date": [days[1], days[2]],
        "instrument_id": ["sh.600000", "sh.600001"],
        "in_snapshot": [True, True],
    })
    bars = pd.DataFrame({
        "trade_date": days + [days[2]],
        "instrument_id": ["sh.600000"] * 4 + ["bj.920001"],
        "exchange": ["sh"] * 4 + ["bj"],
    })

    matched = match_reference(
        bars, reference, reference_dates(reference, days), reference_exchanges(reference), "snapshot_date"
    )

    assert pd.isna(matched.loc[0, "snapshot_date"])
    assert matched.loc[1, "in_snapshot"]
    assert matched.loc[2:3, "snapshot_date"].tolist() == [days[2], days[2]]
    assert matched.loc[2:3, "in_snapshot"].isna().all()
    assert pd.isna(matched.loc[4, "snapshot_date"])
