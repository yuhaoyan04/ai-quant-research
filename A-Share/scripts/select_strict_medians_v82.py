"""Tighten the frozen selector to the written requirement: actual median Sharpe improves."""
import json,shutil
import pandas as pd
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from build_factors_v82 import B,ROOT,save

def register():
    freeze_plan(B/"selection_gate_clarification_plan.json",dict(source_sha256=sha256(__file__),
        original_analyzer_sha256=sha256(ROOT/"scripts/analyze_modular_v82.py"),
        original_analysis_plan_sha256=sha256(B/"analysis_plan.json"),
        discovery="Original selector checks median paired Sharpe difference, which need not equal difference of Sharpe medians.",
        correction="Require BOTH original paired gate AND candidate Sharpe median > control Sharpe median per label. Keep original objective, candidates and tie-break; only exclude additional cases.",
        timing="Before final all-case analysis/selection; some completed linear/account outcomes were already visible. This is a transparent consistency correction, not a blind new preregistration.",
        original_outputs_retained=True,holdout_accessed=False))

def eligible(summary):
    candidates=[]
    for variant,g in summary.groupby("variant"):
        if variant=="control":continue
        control=summary.loc[summary.variant.eq("control")].set_index("label")
        gg=g.set_index("label").reindex(control.index)
        if (len(g)==2 and (gg.delta_sharpe_median>0).all() and (gg.wins>=4).all() and
            gg.worst_drawdown_not_worse.all() and (gg.sharpe_median>control.sharpe_median).all()):
            candidates.append(dict(variant=variant,minimum_label_median_sharpe=float(g.sharpe_median.min()),
                mean_label_median_sharpe=float(g.sharpe_median.mean())))
    return sorted(candidates,key=lambda r:(-r["minimum_label_median_sharpe"],r["variant"]))

def main():
    register();original=json.loads((B/"selection.json").read_text())
    require("clarification_plan_sha256" not in original,"Strict selection already applied")
    shutil.copyfile(B/"selection.json",B/"selection_original_formula.json")
    summary=pd.read_csv(B/"paired_summary.csv");winners=eligible(summary)
    original_admitted={r["variant"] for r in original["admitted"]}
    require({r["variant"] for r in winners}<=original_admitted,"Correction must never admit a rejected candidate")
    selected=winners[0]["variant"] if winners else "control"
    save(B/"selection.json",dict(original,selected=selected,admitted=winners,
        gate="Both labels: actual Sharpe median improves AND original median paired delta >0, >=4/5 cut wins, and worst drawdown not worse.",
        clarification_plan_sha256=sha256(B/"selection_gate_clarification_plan.json")))
    save(B/"selection_clarification_acceptance.json",dict(status="PASS",selected=selected,original_selected=original["selected"],
        removed=sorted(original_admitted-{r["variant"] for r in winners}),original_output_sha256=sha256(B/"selection_original_formula.json"),
        source_sha256=sha256(__file__),holdout_accessed=False))
    print("Strict median gate selected",selected,"removed",len(original_admitted)-len(winners),flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--register-only",action="store_true")
    a=p.parse_args();register() if a.register_only else main()
