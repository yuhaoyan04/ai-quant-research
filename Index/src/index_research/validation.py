"""Read-only verification of the final public distribution and account summaries."""

import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .statistics import metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(root):
    root = Path(root)
    manifest = json.loads((root / "results/manifest.json").read_text())
    for name, pin in manifest["files_sha256"].items():
        path = root / name
        if path.resolve().is_relative_to(root.resolve()) is False:
            raise ValueError("Path escape")
        if digest(path) != pin:
            raise ValueError("Changed release file: " + name)
    lineage = json.loads((root / "results/code-lineage.json").read_text())
    for item in lineage["functions"]:
        tree = ast.parse((root / "src/index_research" / item["module"]).read_text())
        node = next(
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            and n.name == item["symbol"]
        )
        assert (
            hashlib.sha256(
                ast.dump(node, include_attributes=False).encode()
            ).hexdigest()
            == item["ast_sha256"]
        ), item["symbol"]
    daily = pd.read_csv(
        root / "results/strategy/daily.csv",
        float_precision="round_trip",
        dtype={"trade_date": str},
    )
    assert len(daily) == 3342 and not daily.duplicated(["trade_date", "strategy"]).any()
    assert set(daily.strategy) == {"hgb_mean_fast20", "passive_weekly"}
    wide = daily.pivot(index="trade_date", columns="strategy", values="net_return")
    assert len(wide) == 1671 and np.isfinite(wide).all(axis=None)
    residuals = []
    for strategy, q in daily.groupby("strategy"):
        q = q.sort_values("trade_date")
        previous = q.prior_stock_cny + q.prior_cash_cny
        residuals.extend(abs(q.nav - q.close_stock_cny - q.post_trade_cash_cny))
        residuals.extend(
            abs(
                q.post_trade_cash_cny
                - (q.prior_cash_cny + q.sell_cny - q.buy_cny - q.fees_cny)
            )
        )
        residuals.extend(
            abs(q.post_trade_stock_cny - (q.opening_stock_cny + q.buy_cny - q.sell_cny))
        )
        residuals.extend(
            abs(
                q.nav
                - (previous + q.overnight_pnl_cny + q.intraday_pnl_cny - q.fees_cny)
            )
        )
        np.testing.assert_allclose(
            q.net_return, q.nav / previous - 1, atol=1e-14, rtol=1e-12
        )
        np.testing.assert_allclose(
            previous.iloc[1:], q.nav.iloc[:-1], atol=1e-5, rtol=0
        )
    assert max(residuals) < 1e-5
    published = pd.read_csv(
        root / "results/strategy/metrics.csv", float_precision="round_trip"
    )
    for _, row in published.iterrows():
        q = daily.loc[daily.trade_date.between(row["first"], row["last"])]
        s = q.loc[q.strategy.eq("hgb_mean_fast20")].sort_values("trade_date")
        b = q.loc[q.strategy.eq("passive_weekly")].sort_values("trade_date")
        assert list(s.trade_date) == list(b.trade_date)
        actual = metrics(s, b)
        for name, value in actual.items():
            if name in row and isinstance(value, (int, float)) and pd.notna(row[name]):
                assert np.isclose(value, row[name], rtol=1e-10, atol=1e-10), (
                    row["window"],
                    name,
                    value,
                    row[name],
                )
    index_windows = 0
    for daily_name, metric_name in [
        ("development_daily.csv", "development_metrics.csv"),
        ("evaluation.csv", "evaluation_metrics.csv"),
    ]:
        q = pd.read_csv(
            root / "results/replication" / daily_name, float_precision="round_trip"
        )
        published_index = pd.read_csv(
            root / "results/replication" / metric_name, float_precision="round_trip"
        )
        for _, row in published_index.iterrows():
            part = q.loc[q.variant.eq(row["variant"])] if "variant" in row else q
            a = (
                part[row["basis"] + "_return"]
                - part["official_" + row["basis"] + "_return"]
            )
            a = a.dropna()
            assert np.isclose(
                a.std(ddof=1) * np.sqrt(252), row.annual_tracking_error, atol=1e-13
            )
            index_windows += 1
    research_rows = validate_research(root)
    model_rows = validate_model_study(root)
    seal = json.loads((root / "results/strategy/seal.json").read_text())
    assert seal["research_conclusion_sealed"] and seal["economic_attempts"] == 1
    assert (
        seal["strategy_target_validated"] is False
        and seal["test_based_reselection_or_tuning"] is False
    )
    report = (root / "PROJECT.md").read_text()
    for doc in [
        root / "PROJECT.md",
        root / "README.md",
        *list((root / "docs").glob("*.md")),
        root / "results/README.md",
        root / "diagrams/README.md",
    ]:
        for name in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if "://" in name or name.startswith("#"):
                continue
            assert (doc.parent / name.split("#")[0]).exists(), (str(doc), name)
    assert "diagrams/overview.drawio.svg" in report and "*流程图A｜" in report
    assert "operatorname" not in report and r"\begin{aligned}" not in report
    # The exact expressions were checked with GitHub GFM, MathJax and both Markdown orders.
    from .report_math import extract_formulas

    formulas = extract_formulas(report)
    formula_payload = json.dumps(
        [(f.display, f.latex) for f in formulas],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    proof = json.loads((root / "results/report-validation.json").read_text())
    assert (
        len(formulas) == proof["math_formulas"] > 0
        and hashlib.sha256(formula_payload.encode()).hexdigest()
        == proof["formula_sha256"]
    )
    assert digest(root / "PROJECT.md") == proof["report_sha256"]
    assert proof["github_math_nodes"] == len(formulas) and proof["mathjax_errors"] == 0
    return dict(
        status="passed",
        public_files=len(manifest["files_sha256"]),
        original_function_bodies=len(lineage["functions"]),
        account_rows=len(daily),
        metric_windows=len(published),
        index_metric_windows=index_windows,
        maximum_ledger_residual_cny=float(max(residuals)),
        math_formulas=len(formulas),
        research_account_rows=research_rows,
        model_study_account_rows=model_rows,
        private_inputs_opened=0,
        economic_runs_started=0,
    )


def validate_research(root):
    """Independently reconcile the published fee-only accounts and every window."""
    folder = Path(root) / "results/research_v2"
    daily = pd.read_csv(folder / "daily.csv", float_precision="round_trip")
    assert len(daily) == 4848 and not daily.duplicated(["trade_date", "strategy"]).any()
    spec = json.loads((folder / "spec.json").read_text())
    assert set(daily.strategy) == set(spec["arms"]) and daily.trade_date.max() < "2025"
    buy = pd.Series(0.0003887, index=daily.index)
    buy.loc[daily.trade_date.ge("2022-04-29")] = 0.0003787
    buy.loc[daily.trade_date.ge("2023-08-28")] = 0.0003641
    sell = buy + np.where(daily.trade_date.lt("2023-08-28"), 0.001, 0.0005)
    np.testing.assert_allclose(
        daily.fees_cny,
        daily.buy_cny * buy + daily.sell_cny * sell,
        atol=1e-5,
        rtol=1e-12,
    )
    residuals = []
    for _, q in daily.groupby("strategy"):
        q = q.sort_values("trade_date")
        prior = q.prior_stock_cny + q.prior_cash_cny
        residuals.extend(abs(q.nav - q.close_stock_cny - q.post_trade_cash_cny))
        residuals.extend(
            abs(
                q.post_trade_cash_cny
                - (q.prior_cash_cny + q.sell_cny - q.buy_cny - q.fees_cny)
            )
        )
        residuals.extend(
            abs(q.post_trade_stock_cny - (q.opening_stock_cny + q.buy_cny - q.sell_cny))
        )
        residuals.extend(
            abs(q.nav - prior - q.overnight_pnl_cny - q.intraday_pnl_cny + q.fees_cny)
        )
        np.testing.assert_allclose(prior.iloc[1:], q.nav.iloc[:-1], atol=1e-5, rtol=0)
        np.testing.assert_allclose(
            q.net_return, q.nav / prior - 1, atol=1e-14, rtol=1e-12
        )
    assert max(residuals) < 1e-5
    for _, row in pd.read_csv(
        folder / "metrics.csv", float_precision="round_trip"
    ).iterrows():
        q = daily.loc[daily.trade_date.between(row["first"], row["last"])]
        actual = metrics(
            q.loc[q.strategy.eq(row.strategy)], q.loc[q.strategy.eq("passive_fee_only")]
        )
        for name, value in actual.items():
            if name in row and isinstance(value, (int, float)) and pd.notna(row[name]):
                assert np.isclose(value, row[name], rtol=1e-10, atol=1e-10), (
                    row.strategy,
                    row.window,
                    name,
                )
    decisions = pd.read_csv(folder / "decisions.csv")
    assert (
        len(decisions) == 514 and decisions.execution_model.eq("ideal_fee_only").all()
    )
    assert (decisions.forecast_te <= 0.0064 + 1e-6).all()
    assert (
        decisions.risk_date.lt(decisions.trade_date).all()
        and decisions.signal_date.lt(decisions.trade_date).all()
    )
    assert max(decisions.primal_residual.max(), decisions.dual_residual.max()) <= 1e-7
    prices = json.loads((folder / "prices_manifest.json").read_text())
    assert prices["rows"] == 16424251 and prices["max_return_identity_error"] < 1e-9
    assert sum(p["rows"] for p in prices["partitions"]) == prices["rows"]
    return len(daily)


def validate_model_study(root):
    folder = Path(root) / "results/research_v3"
    daily = pd.read_csv(folder / "model_daily.csv", float_precision="round_trip")
    old = pd.read_csv(
        Path(root) / "results/research_v2/daily.csv", float_precision="round_trip"
    )
    base = old.loc[old.strategy.eq("hgb_mean_fee_only")].reset_index(drop=True)
    passive = old.loc[old.strategy.eq("passive_fee_only")].reset_index(drop=True)
    assert (
        len(daily) == 3636
        and daily.trade_date.max() < "2025"
        and not daily.duplicated(["strategy", "trade_date"]).any()
    )
    sources = {"frozen_hgb_baseline": base}
    for name, part in daily.groupby("strategy"):
        q = part.sort_values("trade_date").reset_index(drop=True)
        sources[name] = q
        prior = q.prior_stock_cny + q.prior_cash_cny
        np.testing.assert_allclose(prior.iloc[1:], q.nav.iloc[:-1], atol=1e-5, rtol=0)
        np.testing.assert_allclose(
            q.nav,
            prior + q.overnight_pnl_cny + q.intraday_pnl_cny - q.fees_cny,
            atol=1e-5,
            rtol=0,
        )
        np.testing.assert_allclose(
            q.nav, q.close_stock_cny + q.post_trade_cash_cny, atol=1e-5, rtol=0
        )
        np.testing.assert_allclose(
            q.net_return, q.nav / prior - 1, atol=1e-14, rtol=1e-12
        )
        np.testing.assert_allclose(
            q.post_trade_cash_cny,
            q.prior_cash_cny + q.sell_cny - q.buy_cny - q.fees_cny,
            atol=1e-5,
            rtol=0,
        )
        buy = np.where(
            q.trade_date.lt("2022-04-29"),
            0.0003887,
            np.where(q.trade_date.lt("2023-08-28"), 0.0003787, 0.0003641),
        )
        sell = buy + np.where(q.trade_date.lt("2023-08-28"), 0.001, 0.0005)
        np.testing.assert_allclose(
            q.fees_cny, q.buy_cny * buy + q.sell_cny * sell, atol=1e-5, rtol=1e-12
        )
    table = pd.read_csv(folder / "model_metrics.csv", float_precision="round_trip")
    assert len(table) == 12
    for row in table.itertuples(index=False):
        q = sources[row.candidate]
        take = q.trade_date.between(row.first, row.last)
        actual = metrics(q.loc[take], passive.loc[take])
        for key, value in actual.items():
            reported = getattr(row, key, None)
            if isinstance(value, (int, float)) and isinstance(reported, (int, float)):
                assert np.isclose(value, reported, rtol=1e-10, atol=1e-10), (
                    row.candidate,
                    row.window,
                    key,
                )
    ic = pd.read_csv(folder / "model_rank_ic.csv")
    observed = pd.read_csv(folder / "model_rank_ic_daily.csv")
    for row in ic.itertuples(index=False):
        lo, hi = {
            "development": ("2020", "2025"),
            "early_development": ("2020", "2023"),
            "later_development": ("2023", "2025"),
        }[row.window]
        q = observed.loc[
            observed.candidate.eq(row.candidate)
            & observed.trade_date.ge(lo)
            & observed.trade_date.lt(hi)
        ]
        assert len(q) == row.dates and np.isclose(
            q.rank_ic.mean(), row.mean_rank_ic, atol=1e-14
        )
    receipt = json.loads((folder / "training_receipt.json").read_text())
    assert receipt["models_fitted"] == 10 and receipt["holdout_opened"] is False
    assert all(x["last_label_known"] < x["fit_date"] for x in receipt["folds"])
    comparison = json.loads((folder / "model_comparison.json").read_text())
    assert comparison["baseline_retained"] and not comparison["holdout_opened"]
    for item in comparison["comparisons"]:
        assert item["replace_baseline"] is False
        actual = metrics(sources[item["candidate"]], base)["geometric_net_active"]
        assert np.isclose(actual, item["incremental_net_annual"], atol=1e-13)
    cover = json.loads((folder / "snapshot_coverage.json").read_text())
    assert cover["snapshot_row_coverage"] == 1 and cover["missing_codes"] == []
    lifetime = json.loads((folder / "daily_coverage.json").read_text())
    assert (
        lifetime["unexplained_days"] == 0
        and lifetime["missing_quote_days"] == lifetime["explained_no_trade_days"] == 432
    )
    quality = json.loads((folder / "data_quality.json").read_text())
    assert quality["observed_bad_ohlc"] == 0 and quality["duplicate_security_days"] == 0
    assert (
        quality["independent_every_bar_truth_verified"] is False
        and quality["special_valuation_assumptions"] == 1
    )
    seal = json.loads((folder / "research_seal.json").read_text())
    assert (
        seal["manifest_sha256"] == digest(folder / "dataset_manifest.json")
        and seal["research_data_sealed"]
    )
    return len(daily)
