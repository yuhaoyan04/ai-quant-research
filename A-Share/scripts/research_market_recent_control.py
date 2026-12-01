"""Same dates as OOF calibration, but use full-training fitted predictions."""

from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
import json
import multiprocessing
import joblib
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.experiment_registry import sha256_file as sha
from quant_research.market_allocation import quartile_exposure
from research_market_allocation import CFG, P, PARENT
from fit_rich_factor_study import write_json
import run_close1d_research_replay as replay
import analyze_execution_operations as operations


def one(year):
    root = P / f"recent_control/fold_{year}"
    root.mkdir(parents=True, exist_ok=True)
    if (root / "runs/manifest.json").exists():
        return
    marketroot = ROOT / "data/processed/a_share_market_exposure_scores_repaired_v24"
    m = json.loads((marketroot / "manifest.json").read_text())
    frame = pd.read_parquet(marketroot / "audit_context.parquet")[m["context_columns"]]
    fit = joblib.load(P / f"fold_{year}/ridge_market.joblib")
    x = ((frame.fillna(fit["medians"]) - fit["means"]) / fit["scales"]).clip(-8, 8)
    predictions = pd.Series(fit["model"].predict(x.to_numpy()), index=frame.index)
    cal = pd.read_parquet(P / f"fold_{year}/ridge_oof.parquet")
    dates = pd.DatetimeIndex(cal.trade_date)
    assert cal.known.max() < pd.Timestamp(
        f"{year}-01-01"
    ) and dates.max() < pd.Timestamp(f"{year}-01-01")
    test = frame.index >= pd.Timestamp(f"{year}-01-01")
    exp = quartile_exposure(predictions.loc[test], predictions.loc[dates])
    controller = root / "controller"
    controller.mkdir(exist_ok=True)
    pd.DataFrame(dict(trade_date=frame.index[test], external_ridge=exp)).to_parquet(
        controller / "exposures.parquet", index=False
    )
    write_json(
        controller / "manifest.json",
        dict(
            holdout_accessed=False,
            research_end_exclusive="2025-01-01",
            training_cutoff_exclusive=f"{year}-01-01",
            last_label_known=str(cal.known.max().date()),
            exposure=dict(
                path="exposures.parquet", sha256=sha(controller / "exposures.parquet")
            ),
            calibration_dates_sha256=sha(P / f"fold_{year}/ridge_oof.parquet"),
            source_model_sha256=sha(P / f"fold_{year}/ridge_market.joblib"),
        ),
    )
    ref = yaml.safe_load(
        (ROOT / "config/close5d_framework_transfer_repaired_v24.yaml").read_text()
    )
    common = {**ref["base"], **ref["buffer_on"]}
    common.update(
        volatility_weight_power=1,
        exposure_mode="external_ridge",
        fee_scope="child",
        expire_window_orders=True,
        execution_cash_mode="window_start",
        average_fill_price=True,
        half_spread_tick_floor=0.5,
    )
    policies = {
        f"v33_{year}_{model}__ridge_recent": dict(
            source=f"fold{year}_{model}", **common
        )
        for model in CFG["models"]
    }
    (root / "policies.yaml").write_text(yaml.safe_dump(policies, sort_keys=False))
    receipt = json.loads(
        (PARENT / f"fold_{year}/backtest/market/manifest.json").read_text()
    )
    config = yaml.safe_load(replay.CONFIG.read_text())
    config.update(
        first_mark=date.fromisoformat(receipt["first_session"]), fold=str(year)
    )
    (root / "replay.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    replay.DAILY = ROOT / "data/processed/a_share_repaired_research_v24"
    replay.run(
        PARENT / f"fold_{year}/backtest/market",
        root / "runs",
        2,
        ROOT / ref["execution"]["listing_notices"],
        slippage="vwap_with_impact",
        st_exit_discount_bps=50,
        portfolio_config=root / "policies.yaml",
        external_exposure=controller,
        replay_config=root / "replay.yaml",
        planning_market=ROOT
        / "data/processed/a_share_platform_study_v28/backtest_full_v2/batch_00/market/market.parquet",
    )


def run():
    recipe = ROOT / "config/market_allocation_v33_controls.yaml"
    require_sealed_research_policy(yaml.safe_load(recipe.read_text()))
    fingerprint = dict(
        config_sha256=sha(recipe),
        runner_sha256=sha(Path(__file__)),
        holdout_accessed=False,
    )
    path = P / "recent_control_protocol.json"
    if path.exists():
        assert (
            json.loads(path.read_text())["config_sha256"]
            == fingerprint["config_sha256"]
        ), "New control settings require a new version"
    else:
        write_json(path, fingerprint)
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(one, CFG["folds"]))
    tables = []
    audits = []
    for y in CFG["folds"]:
        root = P / f"recent_control/fold_{y}"
        m = json.loads((root / "runs/manifest.json").read_text())
        t = pd.read_csv(root / "runs/summary.csv")
        t["fold"] = y
        t["variant"] = "ridge_recent"
        t["model"] = t.strategy.str.replace(f"v33_{y}_", "", regex=False).str.replace(
            "__ridge_recent", "", regex=False
        )
        tables.append(t)
        operations.P = root
        operations.POLICIES = m["portfolios"]
        operations.SPREAD_STUDY = False
        for r in t.to_dict("records"):
            audits.append(
                operations.audit_case({**r, "expected_sessions": m["sessions"]})
            )
    pd.concat(tables, ignore_index=True).to_csv(
        P / "recent_control_results.csv", index=False
    )
    pd.DataFrame(audits).to_csv(P / "recent_control_audits.csv", index=False)
    write_json(
        P / "recent_control_audit.json",
        dict(
            holdout_accessed=False,
            cases=len(pd.concat(tables)),
            same_calibration_dates_as_oof=True,
            orders=sum(a["orders"] for a in audits),
            fills=sum(a["fills"] for a in audits),
        ),
    )


if __name__ == "__main__":
    run()
