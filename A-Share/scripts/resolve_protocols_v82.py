"""Readable effective account metadata; numerical artifacts remain immutable."""
import argparse,json
import pandas as pd
from quant_research.research_recipe_v82 import resolve
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from train_modular_v82 import identifier
from replay_modular_v82 import adaptive_task
from build_factors_v82 import B,P,ROOT,save

def register():
    freeze_plan(B/"protocol_resolution_plan.json",dict(source_sha256=sha256(__file__),
        helper_sha256=sha256(ROOT/"src/quant_research/research_recipe_v82.py"),
        physical_plan_sha256=sha256(B/"physical_plan.json"),
        reason="Inherited template and initial audit display defaults can mislabel adaptive accounts as base61/no model. Resolve the actual frozen prediction branch: new defaults Ridge/prune90, control RF+ET/base61.",
        numerical_sources_and_outputs_unchanged=True,holdout_accessed=False))

def main():
    register();require(json.loads((B/"audit_accounts_acceptance.json").read_text())["status"]=="PASS","Accounts not independently audited")
    rows=[];metadata=[]
    for s in json.loads((B/"physical_plan.json").read_text())["specs"]:
        actual=resolve(s)
        if actual["signal_source"]=="new":
            if actual["training_policy"]!="static":
                tasks=[adaptive_task(s["label"],pd.Timestamp(s["cut"]),actual["training_policy"],actual["test_months"])]
            else:
                tasks=[dict(label=s["label"],cut=int(s["cut"][:4]),pool=actual["factor_pool"],model=m,
                    x=actual["fit_task_input"],y=actual["target"],stage=actual["fit_stage"]) for m in actual["model_families"]]
            for t in tasks:
                r=json.loads((B/"fits"/identifier(t)/"receipt.json").read_text())
                require(r["task"]==t,"Effective model metadata does not identify the fitted model")
        rows.append(dict(id=s["id"],resolved_protocol=actual))
        r=json.loads((B/"physical/accounts"/s["id"]/"receipt.json").read_text())
        metadata.append(dict(r["result"],id=s["id"],label=s["label"],cut=s["cut"],variant82=s["variant82"],
            effective_factor_pool=actual["factor_pool"],effective_models="+".join(actual["model_families"]),
            effective_x=actual["input"],effective_y=actual["target"],effective_allocation=actual["allocation"],
            effective_training_policy=actual["training_policy"]))
    save(B/"resolved_account_protocols.json",dict(status="PASS",accounts=rows,authoritative_effective_fields=True,originals_retained=True))
    pd.DataFrame(metadata).to_csv(B/"accounts_resolved.csv",index=False)
    save(B/"protocol_resolution_acceptance.json",dict(status="PASS",checked=len(rows),source_sha256=sha256(__file__),
        helper_sha256=sha256(ROOT/"src/quant_research/research_recipe_v82.py"),holdout_accessed=False))
    print("Resolved effective protocols",len(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--register-only",action="store_true")
    a=p.parse_args();register() if a.register_only else main()
