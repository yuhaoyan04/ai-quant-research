"""Public-only reconciliation of the single frozen historical evaluation."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from .research import fee_rates
from .statistics import metrics, bootstrap
from .ingestion import digest


def validate(root):
    folder = Path(root) / "results/research_evaluation"
    if not folder.exists():
        return dict(evaluation_rows=0)
    q = pd.read_csv(folder / "daily.csv", float_precision="round_trip")
    assert len(q) == 918 and not q.duplicated(["trade_date", "strategy"]).any()
    assert sorted(q.strategy.unique()) == ["hgb_mean_fee_only", "passive_fee_only"]
    assert q.trade_date.min() == "2025-01-02" and q.trade_date.max() == "2026-11-25"
    residual = []
    for _, g in q.groupby("strategy"):
        g = g.sort_values("trade_date").reset_index(drop=True)
        previous = g.prior_stock_cny + g.prior_cash_cny
        np.testing.assert_allclose(
            previous.iloc[1:], g.nav.iloc[:-1], rtol=0, atol=1e-5
        )
        residual.extend(
            abs(
                g.nav - previous - g.overnight_pnl_cny - g.intraday_pnl_cny + g.fees_cny
            )
        )
        residual.extend(
            abs(g.post_trade_stock_cny - g.opening_stock_cny - g.buy_cny + g.sell_cny)
        )
        residual.extend(
            abs(
                g.post_trade_cash_cny
                - g.prior_cash_cny
                - g.sell_cny
                + g.buy_cny
                + g.fees_cny
            )
        )
        np.testing.assert_allclose(
            g.net_return, g.nav / previous - 1, rtol=1e-12, atol=1e-14
        )
        rates = np.array([fee_rates(d) for d in g.trade_date])
        np.testing.assert_allclose(
            g.fees_cny,
            g.buy_cny * rates[:, 0] + g.sell_cny * rates[:, 1],
            rtol=1e-12,
            atol=1e-5,
        )
    assert max(residual) < 1e-5
    table = pd.read_csv(folder / "metrics.csv", float_precision="round_trip")
    assert len(table) == 3
    for _, row in table.iterrows():
        part = q.loc[q.trade_date.between(row["first"], row["last"])]
        s = part.loc[part.strategy.eq("hgb_mean_fee_only")].sort_values("trade_date")
        b = part.loc[part.strategy.eq("passive_fee_only")].sort_values("trade_date")
        assert list(s.trade_date) == list(b.trade_date)
        for name, value in metrics(s, b).items():
            if name in row and isinstance(value, (float, int)) and pd.notna(row[name]):
                assert np.isclose(value, row[name], rtol=1e-10, atol=1e-10), (
                    row["window"],
                    name,
                )
    s = q.loc[q.strategy.eq("hgb_mean_fee_only")].sort_values("trade_date")
    b = q.loc[q.strategy.eq("passive_fee_only")].sort_values("trade_date")
    for proof in json.loads((folder / "inference.json").read_text()):
        actual = bootstrap(s, b, proof["block"])
        assert proof["block"] in (20, 60)
        for name in [
            "geometric_net_active_ci95",
            "active_ir_ci95",
            "net_positive_centered_one_sided_p",
        ]:
            np.testing.assert_allclose(
                actual[name], proof[name], rtol=1e-12, atol=1e-12
            )
    seal = json.loads((folder / "seal.json").read_text())
    assert seal["legacy_test_exposure"] and not seal["pristine_independent_holdout"]
    assert (
        not seal["test_based_reselection_or_tuning"] and seal["economic_attempts"] == 1
    )
    assert digest(folder / "daily.csv") == seal["daily_sha256"]
    attempt = json.loads((folder / "attempt.json").read_text())
    assert (
        attempt["registered_before_execution"]
        and not attempt["test_based_tuning_allowed"]
    )
    assert (
        attempt["protocol_sha256"]
        == digest(folder / "protocol.json")
        == seal["protocol_sha256"]
    )
    assert digest(folder / "attempt.json") == seal["attempt_sha256"]
    warmup = json.loads((folder / "warmup_check.json").read_text())
    assert (
        warmup["passed"]
        and warmup["check_before_evaluation"]
        and warmup["account_rows"] == 2424
    )
    a = s.net_return.to_numpy() - b.net_return.to_numpy()
    assert np.isclose(
        pd.Series(a).rolling(252).std(ddof=1).max() * np.sqrt(252),
        seal["maximum_complete252_te"],
    )
    decisions = pd.read_csv(folder / "decisions.csv")
    assert len(decisions) == 98 and decisions.trade_date.min() > "2025-01-02"
    assert (
        decisions.signal_date.lt(decisions.trade_date).all()
        and decisions.risk_date.lt(decisions.trade_date).all()
    )
    assert decisions.forecast_te.le(0.0064 + 1e-6).all()
    assert (
        decisions.primal_residual.le(1e-7).all()
        and decisions.dual_residual.le(1e-7).all()
    )
    return dict(
        evaluation_rows=len(q),
        evaluation_sessions=len(s),
        evaluation_decisions=len(decisions),
        evaluation_maximum_ledger_residual_cny=float(max(residual)),
    )
