from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from annotate_factor_library_clocks import window_clock


def test_legacy_and_new_momentum_do_not_claim_the_same_window():
    old = dict(name="momentum_120d", origin="existing_93", family="momentum")
    new = dict(name="log_momentum_126d", origin="new", family="momentum")
    assert "consecutive_exchange_sessions" in window_clock(old)
    assert window_clock(new) == "valid_trade_observations_within_qfq_segment"


def test_point_values_and_paired_returns_have_explicit_clock_types():
    assert (
        window_clock(
            dict(name="roe_proxy", origin="existing_93", family="quality_proxy")
        )
        == "point_in_time_no_rolling_window"
    )
    assert "all_return_links_single_exchange_session" in window_clock(
        dict(name="calendar_aligned_beta_20d", origin="new", family="market_relation")
    )
