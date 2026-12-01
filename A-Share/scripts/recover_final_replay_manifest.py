"""Finish receipts after the legacy plot rejected newly named strategies.

Only charts/receipts are generated here. Completed trades and NAV are untouched.
The exact executed engine is saved and hashed separately from the plot fix.
"""

import json
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from fit_final_multifold import CFG, P
from fit_rich_factor_study import write_json
import run_close1d_research_replay as replay


def recover(root, controller, walk=False):
    out = root / "runs"
    if (out / "manifest.json").exists():
        return
    summary = pd.read_csv(out / "summary.csv")
    r = json.loads((root / "market/manifest.json").read_text())
    policies = yaml.safe_load((root / "policies.yaml").read_text())
    assert set(summary.strategy) == set(policies) and len(summary) == (
        3 if walk else 19
    )
    curves = pd.read_parquet(out / "nav_curves.parquet")
    curves.trade_date = pd.to_datetime(curves.trade_date)
    for s in policies:
        nav = pd.read_parquet(out / s / "nav.parquet")
        assert len(nav) == len(r["sessions"])
        for n in [
            "orders",
            "fills",
            "positions",
            "sleeves",
            "order_events",
            "proxy_actions",
        ]:
            assert (out / s / f"{n}.parquet").exists()
    replay.plot_curves(curves, summary, out / "nav_curves.png")
    paths = [
        x
        for x in out.rglob("*")
        if x.is_file() and x.suffix in {".csv", ".png", ".parquet"}
    ]
    c = yaml.safe_load((replay.CONFIG if walk else root / "replay.yaml").read_text())
    c["execution"].update(slippage="vwap_with_impact", st_exit_discount_bps=50.0)
    write_json(
        out / "manifest.json",
        dict(
            protocol=c["protocol"],
            holdout_accessed=False,
            sessions=len(r["sessions"]),
            first_mark=r["first_session"],
            last_mark=r["last_session"],
            strategy_count=len(summary),
            market_sha256=sha(root / "market/manifest.json"),
            portfolio_config_sha256=sha(root / "policies.yaml"),
            portfolios=policies,
            replay_config_sha256=sha(replay.CONFIG if walk else root / "replay.yaml"),
            execution=c["execution"],
            executed_runner_sha256=sha(P / "executed_replay_before_plot_fix.py"),
            plot_fixed_runner_sha256=sha(Path(replay.__file__)),
            external_exposure_source_sha256=sha(controller / "manifest.json"),
            planning_market_sha256=sha(ROOT / CFG["reuse_market"] / "market.parquet"),
            recovery="Only plot and receipt completion after unknown naming prefix; ledgers and summary were not recomputed or modified.",
            results={r["strategy"]: r for r in summary.to_dict("records")},
            files={str(x.relative_to(out)): sha(x) for x in paths},
        ),
    )
    print("Recovered completed ledger receipt", root, flush=True)


if __name__ == "__main__":
    for y in CFG["folds"]:
        recover(P / f"fold_{y}" / "backtest", P / f"fold_{y}" / "controller")
    recover(P / "walkforward", P / "walkforward/controller", True)
