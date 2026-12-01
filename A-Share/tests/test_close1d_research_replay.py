from datetime import date, time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_close1d_research_replay as research
from build_research_listing_notices import decision_title, removal_date
from quant_research.close1d_allocation import PortfolioPolicy, retain_ranked, target_weights
from quant_research.intraday_backtest import AccountMark
from quant_research.listing_status import ListingNotice, ListingRestrictions, mark_delisted_positions, restrictions_at


def test_corporate_action_proxy_preserves_previous_marked_value():
    action = research.proxy_action(date(2023, 8, 25), "sh.600000", 1_000,
                                   Decimal("10.00"), Decimal("9.80"))
    assert action.shares_delta == 20
    assert action.cash == Decimal("4.00")
    assert (1_000 + action.shares_delta) * Decimal("9.80") + action.cash == Decimal("10000.00")


def test_research_replay_replaces_unfilled_order_from_actual_holdings(tmp_path, monkeypatch):
    sessions = [date(2023, 8, 24), date(2023, 8, 25), date(2023, 8, 28)]
    first, second = "sh.600000", "sh.600001"
    market = {
        day: {sid: SimpleNamespace(security_id=sid, instrument_id=sid, trade_date=day,
                                   pre_close=100.0, close=100.0, decision_quote=100.0,
                                   low=99.0, high=101.0, amount=1_000_000.0, shares=10_000,
                                   first_trade_date=date(2000, 1, 1), is_st=0, observed_trade=True,
                                   prefix_zero=False, quote_valid=True, trades_valid=True)
              for sid in (first, second)}
        for day in sessions
    }
    config = {"execution": {"participation": .05, "slippage": "adverse", "fees": "historical"},
              "allocation": {"top_k": 1, "target_weight": .01, "price_protection_bps": 100}}
    targets = {"candidate": {sessions[1]: (sessions[0], (first, second)),
                             sessions[2]: (sessions[1], (second, first))}}
    monkeypatch.setattr(research, "CONTEXT", {"market": market, "config": config, "sessions": sessions,
                                            "targets": targets, "output": tmp_path})

    research.run_one("candidate")
    orders = pd.read_parquet(tmp_path / "candidate/orders.parquet")
    original = orders[orders.trade_date == sessions[1]].iloc[0]
    assert (original.requested_shares, original.filled_shares, original.remaining_shares) == (1_000, 500, 500)
    updated = orders[(orders.trade_date == sessions[2]) & (orders.security_id == first)]
    assert updated[["side", "requested_shares", "filled_shares"]].values.tolist() == [["sell", 500, 500]]
    positions = pd.read_parquet(tmp_path / "candidate/positions.parquet")
    assert positions.loc[positions.trade_date == sessions[2], "security_id"].tolist() == [second]


def test_rank_buffer_keeps_actual_holdings_and_weights_stay_long_only():
    assert retain_ranked(["a", "b", "c", "d"], {"c": 100, "old": 100}, 2) == ["a", "c"]
    weights = target_weights(3, "rank")
    assert weights[0] > weights[1] > weights[2] > 0
    assert abs(sum(weights) - 1) < Decimal("1e-26")


def test_scheduled_refresh_still_exits_a_newly_restricted_holding(tmp_path, monkeypatch):
    sessions = [date(2023, 8, k) for k in (21, 22, 23, 24)]
    first, second = "sh.600000", "sh.600001"
    market = {day: {sid: SimpleNamespace(security_id=sid, instrument_id=sid, trade_date=day,
                                         pre_close=100., close=100., decision_quote=100., low=99., high=101.,
                                         shares=10000, amount=1000000., first_trade_date=date(2000, 1, 1),
                                         is_st=0, observed_trade=True, prefix_zero=False,
                                         quote_valid=True, trades_valid=True) for sid in (first, second)}
              for day in sessions}
    config = {"execution": {"participation": .05, "slippage": "adverse", "fees": "historical"},
              "allocation": {"top_k": 1, "target_weight": .01, "price_protection_bps": 100}}
    schedule = dict(zip(sessions[1:], [(sessions[0], (first, second)), (sessions[1], (second, first)),
                                      (sessions[2], (second, first))], strict=True))
    restrictions = {d: ListingRestrictions(frozenset({first})) for d in sessions[2:]}
    monkeypatch.setattr(research, "CONTEXT", {"market": market, "config": config, "sessions": sessions,
                                          "targets": {"candidate": schedule}, "output": tmp_path,
                                          "portfolios": {"weekly": PortfolioPolicy("candidate", top_k=1, rebalance_every=2)},
                                          "restrictions": restrictions})
    research.run_one("weekly")
    orders = pd.read_parquet(tmp_path / "weekly/orders.parquet")
    assert orders[["trade_date", "security_id", "side"]].values.tolist() == [
        [sessions[1], first, "buy"], [sessions[2], first, "sell"], [sessions[3], second, "buy"],
    ]


def test_recent_listing_uses_venue_band_without_a_30_day_sell_block():
    first, early, sixth = date(2023, 4, 10), date(2023, 4, 11), date(2023, 4, 17)
    ordinals = {first: 0, early: 1, sixth: 5}
    row = SimpleNamespace(instrument_id="sh.601001", security_id="sh.601001", trade_date=early,
                          first_trade_date=first, pre_close=10., is_st=0, quote_valid=True,
                          trades_valid=True, low=10., high=10., shares=10_000, amount=100_000.)
    assert research.band(row, None) is None
    early_bar = research.observed_bar(row, None, time(14, 55), session_ordinals=ordinals)
    assert early_bar.limits_known and early_bar.lower_limit is None and early_bar.upper_limit is None
    row.trade_date = sixth
    row.is_st = 1
    st_bar = research.observed_bar(row, None, time(14, 55), session_ordinals=ordinals)
    assert (st_bar.lower_limit, st_bar.upper_limit, st_bar.is_st) == (9.5, 10.5, True)


def test_listing_restriction_uses_notice_date_and_effective_closure():
    sid = "sz.000662"
    published, trading, effective = date(2021, 2, 18), date(2021, 2, 19), date(2021, 4, 12)
    notice = ListingNotice(sid, published, "https://example.com/notice", effective)
    assert not restrictions_at((notice,), published).no_buy
    risk = restrictions_at((notice,), trading)
    assert risk.no_buy == {sid} and not risk.closed
    assert research.select_portfolio((sid, "sz.000001"), {}, {}, 1, risk.no_buy) == ["sz.000001"]
    assert restrictions_at((notice,), effective).closed == {sid}


def test_late_notice_does_not_backdate_a_market_closure():
    sid = "sz.000662"
    notice = ListingNotice(sid, date(2021, 4, 13), "https://example.com/notice", date(2021, 4, 12))
    assert not restrictions_at((notice,), date(2021, 4, 13)).closed
    assert restrictions_at((notice,), date(2021, 4, 14)).closed == {sid}


def test_confirmed_delisting_marks_inventory_without_cash_or_sale():
    sid = "sz.000662"
    notice = ListingNotice(sid, date(2021, 2, 18), "https://example.com/notice", date(2021, 4, 12))
    positions, prices = {sid: 100}, {sid: Decimal("2.00")}
    for day, expected in [(date(2021, 4, 9), "700.00"), (date(2021, 4, 12), "500.00")]:
        original = AccountMark(day, Decimal("700.00"), Decimal("500.00"), Decimal("200.00"), (sid,))
        status = restrictions_at((notice,), day)
        same, _ = mark_delisted_positions(original, positions, prices, status, "carry_last")
        marked, last_value = mark_delisted_positions(original, positions, prices, status, "zero")
        assert same == original
        assert marked.nav == Decimal(expected) == marked.cash + marked.market_value
        assert marked.cash == original.cash
        assert last_value == original.nav - marked.nav
        assert positions == {sid: 100} and prices == {sid: Decimal("2.00")}


def test_listing_archive_distinguishes_a_share_decision_and_notice_date():
    assert decision_title("关于公司股票终止上市并摘牌的公告")
    assert decision_title("关于公司股票及可转换公司债券终止上市暨摘牌的公告")
    assert not decision_title("关于公司可转换公司债券终止上市暨摘牌的公告")
    assert not decision_title("关于公司股票可能终止上市的第四次风险提示性公告")
    assert not decision_title("关于公司B股股票终止上市的公告")
    assert removal_date("公司股票将于2021年4月12日被深交所摘牌。", date(2021, 4, 9)) == date(2021, 4, 12)


def test_daily_risk_overlay_retries_partial_reduction_without_repeated_scaling():
    from quant_research.close1d_sleeves import SleeveBook
    book = SleeveBook(Decimal('20000'), 2)
    for sleeve in book.sleeves:
        sleeve.cash = Decimal(0)
        sleeve.positions = {'a': 1000}
        sleeve.members = ['a']
    replay = SimpleNamespace(prices={'a': Decimal(10)}, positions={'a': 2000})
    today = {'a': SimpleNamespace(decision_quote=10., pre_close=10.)}
    status = ListingRestrictions(frozenset())
    policy = PortfolioPolicy('signal', top_k=1, sleeves=2, exposure_mode='dual_cash', daily_risk_overlay=True)

    def targets(exposure):
        return research.rolling_targets(book, replay, None, ('a',), policy, (Decimal(1),), today, {}, status, None,
                                        target_exposure=Decimal(exposure))[0]

    assert targets('.5') == [{'a': 500}, {'a': 500}]
    # Only 200 shares were actually sold in each sleeve.
    for sleeve in book.sleeves:
        sleeve.positions['a'] = 800
        sleeve.cash = Decimal(2000)
    assert targets('.5') == [{'a': 500}, {'a': 500}]
    for sleeve in book.sleeves:
        sleeve.positions['a'] = 500
        sleeve.cash = Decimal(5000)
    assert targets('.5') == [{'a': 500}, {'a': 500}]
    assert targets('1') == [{'a': 500}, {'a': 500}]


def test_morning_orders_use_the_completed_morning_quote_before_the_cutoff(tmp_path, monkeypatch):
    sessions = [date(2023, 8, 24), date(2023, 8, 25), date(2023, 8, 28)]
    sid = 'sh.600000'
    market = {day: {sid: SimpleNamespace(security_id=sid, instrument_id=sid, trade_date=day,
        pre_close=10., close=10.5 if i else 10., decision_quote=10., decision_time='09:35:00',
        low=9.99, high=10.01, shares=10000, amount=100000., first_trade_date=date(2000,1,1),
        is_st=0, observed_trade=True, prefix_zero=False, quote_valid=True, trades_valid=True)}
        for i,day in enumerate(sessions)}
    config={'execution':{'participation':.05,'slippage':'vwap_with_impact','fees':'historical'},
            'allocation':{'top_k':1,'target_weight':.01,'price_protection_bps':100}}
    targets={sessions[i]:(sessions[i-1],(sid,)) for i in (1,2)}
    policy=PortfolioPolicy('signal',top_k=1,sleeves=2,initial_cash_cny=100000,morning_window=True,max_participation=.05)
    monkeypatch.setattr(research,'CONTEXT',{'market':market,'config':config,'sessions':sessions,
        'targets':{'signal':targets},'output':tmp_path,'portfolios':{'morning':policy}})
    research.run_one('morning')
    orders=pd.read_parquet(tmp_path/'morning/orders.parquet')
    assert orders.reference_at.dt.time.eq(time(9,35)).all()
    assert orders.submitted_at.dt.time.eq(time(9,39)).all()
    assert orders.iloc[0].requested_shares==5000
    assert orders.iloc[0].filled_shares==500
