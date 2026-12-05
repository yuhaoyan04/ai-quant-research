from datetime import date
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quant_research.listing_status import ListingNotice, ListingRestrictions
from quant_research.intraday_backtest import load_settings
import replay_physical_v58 as overlay


def test_closure_overlay_preserves_all_no_buy_dates_and_never_backdates_information():
    sid = "sz.300090"
    days = [date(2020, 8, d) for d in (24, 25, 26)]
    old = {d: ListingRestrictions(frozenset({sid}), frozenset()) for d in days}
    notices = (
        ListingNotice(sid, days[1], "https://issuer.example/notice.pdf", days[1]),
    )
    changed = overlay.merged_restrictions(days, old, notices)
    assert all(changed[d].no_buy == old[d].no_buy for d in days)
    assert not changed[days[0]].closed and not changed[days[1]].closed
    assert changed[days[2]].closed == {sid}


def test_new_no_buy_information_cannot_silently_reuse_old_cross_section_preprocessing():
    day = date(2020, 8, 26)
    notice = ListingNotice(
        "sz.300090",
        date(2020, 8, 25),
        "https://issuer.example/n.pdf",
        date(2020, 8, 25),
    )
    with pytest.raises(ValueError, match="signal universe"):
        overlay.merged_restrictions([day], {day: ListingRestrictions()}, (notice,))


@pytest.mark.parametrize("shares, expected", [(100, 9000), (-100, 11000)])
def test_known_terminal_long_cannot_inflate_planning_nav_but_short_liability_survives(
    monkeypatch, shares, expected
):
    sid, day = "sz.300090", date(2020, 8, 26)
    monkeypatch.setattr(
        overlay.physical,
        "CTX",
        {
            "restrictions": {
                day: ListingRestrictions(frozenset({sid}), frozenset({sid}))
            }
        },
    )
    a = overlay.KnownTerminalAccount(
        load_settings(slippage="vwap_with_impact"), distributions=[], capital=10000
    )
    a.begin(day)
    a.cash, a.positions[sid], a.prices[sid] = 9000 if shares > 0 else 12000, shares, 10
    assert a.net_asset_value() == expected
    # A stale price source cannot resurrect the long while building targets.
    if shares > 0:
        assert a.net_asset_value({sid: 20}) == expected
        assert a.close({sid: 10}, {sid})["nav"] == expected
    else:
        assert a.close({sid: 10}, {sid})["nav"] == expected
