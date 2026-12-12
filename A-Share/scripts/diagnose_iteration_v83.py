"""Observed cost/risk diagnostics; no zero-cost counterfactual or order fill-rate fiction."""
import json
import numpy as np
import pandas as pd
from quant_research.strict_integrity import require, sha256
from quant_research.research_review import freeze_plan
from research_iteration_v83 import B, save


def main():
    freeze_plan(B / "diagnostic_plan.json", dict(source_sha256=sha256(__file__),
        plan_sha256=sha256(B / "plan.json"), excluded_from_selection=True,
        cost="Annualized observed (fees+realized adverse slippage)/previous NAV; not a zero-cost replay.",
        risk="Optimizer beta-cap binding and known target/inventory gap; actual mean names and maximum NAV concentration.",
        capacity="Aggregate filled shares/window shares, not filled/requested shares; no order fill-rate claim.", holdout_accessed=False))
    accepted = json.loads((B / "accounts_acceptance.json").read_text())
    require(accepted["status"] == "PASS", "Accounts incomplete")
    rows = []
    for s in json.loads((B / "plan.json").read_text())["specs"]:
        folder = B / "physical/accounts" / s["id"]
        nav = pd.read_parquet(folder / "nav.parquet")
        diag = pd.read_parquet(folder / "portfolio_diagnostics.parquet")
        pos = pd.read_parquet(folder / "positions.parquet")
        fills = pd.read_parquet(folder / "fills.parquet")
        prior = np.r_[1e8, nav.nav.to_numpy()[:-1]]
        cost = (nav.fees.to_numpy()+nav.slippage.to_numpy())/prior
        eligible = nav.trade_date.iloc[20:]
        counts = pos.loc[pos.shares.gt(0)].groupby("trade_date").security_id.nunique().reindex(eligible, fill_value=0)
        maxweight = pos.groupby("trade_date").value.max()/nav.set_index("trade_date").nav
        capacity = fills.groupby(["trade_date", "security_id"]).agg(shares=("shares", "sum"), volume=("window_volume", "first"))
        rows.append(dict(variant=s["variant83"], label=s["label"], cut=s["cut"],
            annual_observed_cost_bps=float(cost.mean()*252*1e4), mean_names=float(counts.mean()),
            max_name_weight=float(maxweight.reindex(eligible).max()),
            beta_binding_fraction=float(diag.eta_beta.gt(1e-7).mean()),
            beta_relaxation_fraction=float(diag.beta_cap_relaxed.mean()),
            mean_inventory_target_gap=float(diag.target_reference_gap_l1.mean()),
            mean_filled_window_participation=float((capacity.shares/capacity.volume).mean()) if len(capacity) else 0.))
    pd.DataFrame(rows).to_csv(B / "execution_diagnostics.csv", index=False)
    save(B / "diagnostic_acceptance.json", dict(status="PASS", checked=len(rows), source_sha256=sha256(__file__), holdout_accessed=False))


if __name__ == "__main__": main()
