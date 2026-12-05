"""Resolve an action's issuer id at its record date, not by current ticker alone."""


def resolve_at(intervals, instrument_id, asof):
    candidates = {
        sid
        for sid, start, end in intervals.get(instrument_id, ())
        if start <= asof <= end
    }
    if len(candidates) != 1:
        raise ValueError("ambiguous_or_missing_record_date_identity")
    return next(iter(candidates))


def intervals_from_history(history):
    grouped = history.groupby(["instrument_id", "security_id"]).trade_date.agg(
        ["min", "max"]
    )
    result = {}
    for (code, sid), row in grouped.iterrows():
        result.setdefault(code, []).append(
            (sid, str(row["min"])[:10], str(row["max"])[:10])
        )
    return result
