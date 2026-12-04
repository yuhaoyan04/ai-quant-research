import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_raw_windows_v49 import derive
from collect_action_supplements_v49 import parse_html


def test_missing_execution_observation_does_not_backfill_lower_ranked_stock():
    from replay_audited_models_v48 import selected_names
    from types import SimpleNamespace

    names = np.array(["sz.000001", "sz.000002", "sz.000003"])
    quotes = {
        "sz.000002": SimpleNamespace(no_buy=True),
        "sz.000003": SimpleNamespace(no_buy=False),
    }
    assert selected_names(names, np.array([3.0, 2.0, 1.0]), quotes, limit=1) == [
        "sz.000001"
    ]


def test_decision_prefix_does_not_see_future_execution_volume():
    f = pd.DataFrame(
        [
            dict(
                security_id="sz.000001",
                instrument_id="sz.000001",
                trade_date=pd.Timestamp("2024-01-03"),
                timestamp=pd.Timestamp("2024-01-03 " + clock),
                open=10.0,
                high=10.0,
                low=10.0,
                close=10.0,
                shares=shares,
                amount=shares * 10,
                quote_valid=True,
                trades_valid=True,
            )
            for clock, shares in [("14:40", 0), ("14:45", 0), ("14:55", 1000)]
        ]
    )
    out = derive(f)
    assert len(out) == 1 and bool(out.prefix_zero.iloc[0])
    assert out.shares.iloc[0] == 1000 and out.decision_quote.iloc[0] == 10


def test_bad_execution_ratio_is_flagged_without_changing_the_quote():
    f = pd.DataFrame(
        [
            dict(
                security_id="bj.920198",
                instrument_id="bj.920198",
                trade_date=pd.Timestamp("2023-04-12"),
                timestamp=pd.Timestamp("2023-04-12 " + clock),
                open=4.60,
                high=4.60,
                low=4.60,
                close=4.60,
                shares=100,
                amount=368.0,
                quote_valid=True,
                trades_valid=True,
            )
            for clock in ["14:45", "14:55"]
        ]
    )
    out = derive(f)
    assert not bool(out.trades_valid.iloc[0])
    assert out.close.iloc[0] == 4.60 and bool(out.quote_valid.iloc[0])


def test_action_parser_retains_only_implemented_historical_terms():
    html = """<table id="sharebonus_1"><tr><th>公告</th><th>送</th><th>转</th><th>现金</th><th>状态</th><th>除权</th><th>登记</th></tr>
    <tr><td>2023-12-14</td><td>0</td><td>0</td><td>191.06</td><td>实施</td><td>2023-12-20</td><td>2023-12-19</td></tr>
    <tr><td>2025-01-02</td><td>0</td><td>0</td><td>100</td><td>实施</td><td>2025-01-10</td><td>2025-01-09</td></tr></table>"""
    rows = parse_html(html, "sh.600519")
    assert len(rows) == 1 and rows[0]["effective_date"] == "2023-12-20"
    assert abs(rows[0]["cash"] - 19.106) < 1e-10
