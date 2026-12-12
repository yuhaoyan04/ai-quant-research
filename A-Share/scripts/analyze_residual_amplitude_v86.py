"""Complete paired training-alignment comparisons, using the frozen V83 economic gate."""
import json
import numpy as np
import pandas as pd
from quant_research.strict_integrity import require, sha256
from quant_research.strategy_iteration_v83 import admission
from research_residual_amplitude_v86 import B, CONTROL as PARENT, save


def main():
    accepted = json.loads((B / "accounts_acceptance.json").read_text())
    plan = json.loads((B / "plan.json").read_text())
    require(accepted["status"] == "PASS" and accepted["checked"] == len(plan["specs"]), "Incomplete paired accounts")
    require(sha256(__file__) == plan["implementation_and_forecast_files"]["scripts/analyze_residual_amplitude_v86.py"], "Registered analysis changed")
    byid = {s["id"]: s for s in plan["specs"]}; rows = []; annual = []; returns = {}
    for a in accepted["rows"]:
        s = byid[a["id"]]
        require(sha256(B / "physical/accounts" / s["id"] / "receipt.json") == a["receipt_sha256"], "Audited account changed")
        rows.append(dict(a["result"], variant86=s["variant86"]))
        f = pd.read_parquet(B / "physical/accounts" / s["id"] / "nav.parquet")
        dates = pd.to_datetime(f.trade_date)
        for year in sorted(dates.dt.year.unique()):
            ix = np.flatnonzero(dates.dt.year.eq(year)); g = f.iloc[ix]
            opening = 1e8 if ix[0] == 0 else f.nav.iloc[ix[0]-1]
            r = g["return"].to_numpy()
            annual.append(dict(variant=s["variant86"], label=s["label"], cut=s["cut"], year=int(year),
                               total_return=float(g.nav.iloc[-1]/opening-1),
                               sharpe=float(r.mean()/r.std(ddof=1)*np.sqrt(252)) if r.std(ddof=1)>0 else 0.))
        if s["cut"] == "2020-01-01":
            returns[(s["label"], s["variant86"])] = pd.Series(f["return"].to_numpy(), index=pd.DatetimeIndex(dates))
    full = pd.DataFrame(rows); full.to_csv(B / "accounts.csv", index=False)
    pd.DataFrame(annual).to_csv(B / "annual_results.csv", index=False)
    summaries = []; gates = []
    for (label, variant), g in full.groupby(["label", "variant86"]):
        b = full.loc[full.label.eq(label) & full.variant86.eq("control")]
        gate_control = admission(g, b)
        reference = full.loc[full.label.eq(label) & full.variant86.eq("reference_full")]
        gate_ref = admission(g, reference)
        gate = dict(gate_control, passed=gate_control["passed"] and gate_ref["passed"])
        gates.append(dict(label=label, variant=variant, passed=gate["passed"], vs_control=gate_control, vs_reference=gate_ref))
        item = dict(label=label, variant=variant, wins=gate["wins"],
                    median_sharpe_gain=gate["median_sharpe_gain"],
                    paired_median_sharpe_gain=gate["paired_median_sharpe_gain"], passed=gate["passed"])
        for key in ["sharpe", "cagr", "max_drawdown", "calmar", "mean_gross", "annual_turnover"]:
            for stat in ["median", "min", "max"]:
                item[key+"_"+stat] = float(getattr(g[key], stat)())
        summaries.append(item)
    summary = pd.DataFrame(summaries); summary.to_csv(B / "paired_summary.csv", index=False)
    winners = []
    for variant, g in summary.groupby("variant"):
        if variant != "control" and len(g) == 2 and g.passed.all():
            winners.append(dict(variant=variant, minimum_label_median_sharpe=float(g.sharpe_median.min())))
    winners.sort(key=lambda r: (-r["minimum_label_median_sharpe"], r["variant"]))
    selected = winners[0]["variant"] if winners else "control"
    common = returns[("close5d", "control")].index
    require(all(r.index.equals(common) for r in returns.values()), "Bootstrap calendars differ")
    keys = sorted(k for k in returns if k[1] != "control")
    delta = np.column_stack([(returns[k]-returns[(k[0], "reference_full")]).to_numpy() for k in keys])
    mean = delta.mean(0); centered = delta-mean
    rng = np.random.default_rng(86); n = len(common); draws = 2000; block = 20
    counts = np.empty((draws, n), float)
    for i in range(draws):
        starts = rng.integers(0, n, int(np.ceil(n/block)))
        ix = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
        counts[i] = np.bincount(ix, minlength=n)/n
    boot = counts @ centered; se = boot.std(0, ddof=1); valid = se > 1e-15
    stat = np.divide(mean, se, out=np.zeros_like(mean), where=valid)
    null = np.divide(boot, se, out=np.zeros_like(boot), where=valid)
    maxstat = null[:, valid].max(1) if valid.any() else np.zeros(draws)
    padj = (1+(maxstat[:, None] >= stat).sum(0))/(draws+1)
    pd.DataFrame(dict(label=[k[0] for k in keys], variant=[k[1] for k in keys],
        mean_daily_excess=mean, block_se=se, statistic=stat, p_familywise=padj,
        degenerate_difference=~valid)).to_csv(B / "multiplicity_diagnostic.csv", index=False)
    challengers={}
    for label in ["close5d","open5d"]:
        allowed=summary.loc[summary.label.eq(label)&summary.passed]
        challengers[label]=allowed.sort_values(["sharpe_median","variant"],ascending=[False,True]).variant.tolist()
    save(B / "selection.json", dict(clock_challengers=challengers, statistical_reference="reference_full", selected=selected, selected_parent_variant="full_catboost", admitted=winners,
        gates=gates, research_only=True, no_independent_alpha_claim=True, holdout_accessed=False,
        analysis_source_sha256=sha256(__file__), plan_sha256=sha256(B / "plan.json")))
    save(B / "analysis_acceptance.json", dict(status="PASS", accounts=len(full), variants=full.variant86.nunique(),
        source_sha256=sha256(__file__), selected=selected, holdout_accessed=False))
    print("Research-only selection", selected, "admitted", len(winners), flush=True)


if __name__ == "__main__": main()
