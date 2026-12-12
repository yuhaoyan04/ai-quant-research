"""Seal every registered candidate, data, model, ledger, audit and current publication."""
import json,re,shutil,sys,platform
from pathlib import Path
from importlib.metadata import version
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,source_migrations,verify_files,verify_release
from quant_research.release_contracts_v82 import merge_contract_files,add_uncontracted
from build_factors_v82 import B,P,save

def main():
    require(not (B/"delivery_release.json").exists(),"Already sealed")
    stages=["factor","daily","statistics","linear","adaptive","tree","industry","warmup_join","factor_decile",
            "model_contracts","audit_models","audit_accounts","scalar_factor_v2","analysis","selection_clarification","protocol_resolution","attribution","execution_stress","publication","public_export","physical_linear","physical_adaptive","physical_tree","smoke"]
    for stage in stages:
        require(json.loads((B/f"{stage}_acceptance.json").read_text())["status"]=="PASS","Incomplete "+stage)
    require(json.loads((B/"benchmark_total_return/acceptance.json").read_text())["status"]=="PASS","Official total-return benchmark incomplete")
    modelaudit=json.loads((B/"audit_models_acceptance.json").read_text())
    accountaudit=json.loads((B/"audit_accounts_acceptance.json").read_text())
    require(modelaudit["checked"]==850 and accountaudit["checked"]==630,"Registered inventory not complete")
    fits=json.loads((B/"fit_plan.json").read_text())
    physical=json.loads((B/"physical_plan.json").read_text())
    require(len(fits["tasks"])==850 and len(physical["specs"])==630,"Changed registered protocol")
    require(fits["source_sha256"]==sha256(ROOT/"scripts/train_modular_v82.py") and
            physical["source_sha256"]==sha256(ROOT/"scripts/replay_modular_v82.py"),"Frozen study source changed")
    require(fits["factor_receipt_sha256"]==sha256(B/"factor_acceptance.json") and
            fits["protocol_sha256"]==sha256(ROOT/"config/research_v82.yaml") and
            physical["fit_plan_sha256"]==sha256(B/"fit_plan.json"),"Original training/data/portfolio contract link changed")
    for name,entry in [("analysis_plan.json","scripts/analyze_modular_v82.py"),
                       ("attribution_plan.json","scripts/attribute_performance_v82.py"),
                       ("execution_stress_plan.json","scripts/stress_execution_v82.py"),
                       ("selection_gate_clarification_plan.json","scripts/select_strict_medians_v82.py"),
                       ("protocol_resolution_plan.json","scripts/resolve_protocols_v82.py"),
                       ("scalar_factor_audit_v2_plan.json","scripts/audit_factor_formulas_v82.py"),
                       ("independent_audit_plan.json","scripts/audit_modular_v82.py")]:
        require(json.loads((B/name).read_text())["source_sha256"]==sha256(ROOT/entry),"Registered source changed: "+entry)
    adapter=json.loads((B/"metadata_adapter_plan.json").read_text())
    for key,entry in [("adapter_sha256","src/quant_research/model_metadata_v82.py"),
                      ("safe_entry_sha256","scripts/train_metadata_safe_v82.py"),
                      ("recovery_source_sha256","scripts/recover_model_receipts_v82.py")]:
        require(adapter[key]==sha256(ROOT/entry),"Metadata-only recovery source changed")
    require(json.loads((B/"independent_audit_plan.json").read_text())["nonparametric_helper_sha256"]==
            sha256(ROOT/"src/quant_research/nonparametric_audit_v82.py"),"Independent IC certificate source changed")
    require(json.loads((B/"protocol_resolution_plan.json").read_text())["helper_sha256"]==
            sha256(ROOT/"src/quant_research/research_recipe_v82.py"),"Effective model schema source changed")
    require(json.loads((B/"publication_acceptance.json").read_text())["source_sha256"]==
            sha256(ROOT/"scripts/publish_modular_v82.py"),"Publication source changed after rendering")
    require(json.loads((B/"scalar_factor_audit_v2_plan.json").read_text())["reference_sha256"]==
            sha256(ROOT/"src/quant_research/factor_reference_v82.py"),"Independent scalar reference source changed")
    public=json.loads((B/"public_export_acceptance.json").read_text())
    require(public["report_sha256"]==sha256(ROOT/"PROJECT.md") and public["tests_passed"]>=1038 and
            public["exporter_sha256"]==sha256(ROOT/"scripts/export_public_v82.py"),"Public package is not current or tested")
    verify_files(ROOT,json.loads((B/"public_code_source_checksums.json").read_text())["files"])
    verify_files(ROOT,json.loads((B/"factor_plan.json").read_text())["files"])
    verify_files(ROOT,fits["implementation_sha256"])
    verify_files(ROOT,json.loads((B/"physical/snapshot.json").read_text())["implementation_sha256"])
    require(len(list((B/"fits").glob("*/receipt.json")))==850 and
            len(list((B/"physical/accounts").glob("*/receipt.json")))==630,"Unexpected/missing cases")
    tests=(B/"tests.log").read_text();match=re.search(r"(\d+) passed",tests)
    require(match and int(match[1])>=1038 and "FAILED" not in tests,"Full tests not accepted")
    parent=P/"delivery_release.json"
    require(sha256(parent)=="da08d16d59c6b61959320787a56c50b336d7b34ac3707f845890b37d6a123ade","Parent changed")
    original=json.loads(parent.read_text());moves=source_migrations(ROOT)
    live=set(original.get("publication",{}))
    for name,archive in original.get("publication",{}).items():
        require(name in {"PROJECT.md","README.md","config/current_research.yaml","docs/PROJECT.html"} and
                original["files"][archive]==original["files"][name],"Original publication archive differs")
    files={moves.get((n,h),n):h for n,h in original["files"].items() if n not in live}
    parent_files=files.copy()
    prefix=str(B.relative_to(ROOT))
    merge_contract_files(files,prefix,json.loads((B/"factor_acceptance.json").read_text())["files"])
    daily=json.loads((B/"daily_acceptance.json").read_text())
    for r in daily["partitions"]:
        require(r["source_sha256"]==sha256(ROOT/"scripts/integrate_daily_v82.py"),"Daily generation source changed")
        merge_contract_files(files,prefix,{f'daily/year={r["year"]}/data.parquet':r["sha256"],
            f'raw_factors/year={r["year"]}/data.parquet':r["factor_raw_sha256"]})
    for r in json.loads((B/"statistics_acceptance.json").read_text())["results"]:
        require(r["source_sha256"]==fits["source_sha256"],"Statistics source differs from trainer")
        merge_contract_files(files,prefix,{f'statistics/{r["x"]}_{r["label"]}.npz':r["sha256"]})
    industry=json.loads((B/"industry_acceptance.json").read_text())
    merge_contract_files(files,prefix,{"industry_keys.parquet":industry["output_sha256"]})
    for sidecar in (B/"factor_chunks").glob("*.json"):
        r=json.loads(sidecar.read_text());merge_contract_files(files,prefix,{r["path"]:r["sha256"]})
    from train_modular_v82 import identifier
    for a in modelaudit["results"]:
        folder=B/"fits"/identifier(a["task"]);r=json.loads((folder/"receipt.json").read_text())
        require(sha256(folder/"receipt.json")==a["receipt_sha256"] and r["selection_sha256"]==sha256(B/"selections.json"),"Model receipt changed after independent audit")
        merge_contract_files(files,str(folder.relative_to(ROOT)),dict(r["files"],**{"receipt.json":a["receipt_sha256"]}))
    for a in accountaudit["results"]:
        folder=B/"physical/accounts"/a["id"];r=json.loads((folder/"receipt.json").read_text())
        require(sha256(folder/"receipt.json")==a["receipt_sha256"] and r["snapshot_sha256"]==sha256(B/"physical/snapshot.json"),"Account receipt changed after independent audit")
        merge_contract_files(files,str(folder.relative_to(ROOT)),dict(r["files"],**{"receipt.json":a["receipt_sha256"]}))
    for a in json.loads((B/"execution_stress_acceptance.json").read_text())["rows"]:
        receipt=ROOT/a["receipt_path"];r=json.loads(receipt.read_text())
        require(sha256(receipt)==a["receipt_sha256"],"Stress receipt changed after audit")
        merge_contract_files(files,str(receipt.parent.relative_to(ROOT)),dict(r["files"],**{"receipt.json":a["receipt_sha256"]}))
    merge_contract_files(files,"",{"PROJECT.md":public["report_sha256"],
        "docs/PROJECT.html":json.loads((B/"render_validation.json").read_text())["html_sha256"]})
    contracted_files=len(files)
    files[str(parent.relative_to(ROOT))]=sha256(parent)
    publication={}
    for name in ["PROJECT.md","README.md","config/current_research.yaml","docs/PROJECT.html"]:
        archive=B/"publication"/name;archive.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,archive);publication[name]=str(archive.relative_to(ROOT))
    logdir=B/"logs";logdir.mkdir(exist_ok=True)
    for log in (ROOT/"run_logs").glob("*v82*.log"):shutil.copyfile(log,logdir/log.name)
    packages={}
    for name in ["numpy","pandas","pyarrow","scipy","scikit-learn","osqp","catboost","xgboost-cpu"]:
        try:packages[name]=version(name)
        except Exception:packages[name]="not_registered_under_this_distribution_name"
    save(B/"environment.json",dict(python=sys.version,platform=platform.platform(),packages=packages,
         cache="Disposable SHA256-addressed RAM copy; canonical files remain local workspace artifacts.",
         research_end_exclusive="2025-01-01",holdout_accessed=False))
    paths=[]
    for directory,pattern in [("scripts","*v82*"),("src/quant_research","*v82*"),("tests","*v82*"),("config","*v82*"),("docs/figures/research_v82","*")]:
        paths.extend((ROOT/directory).glob(pattern))
    paths.extend([ROOT/"src/quant_research/strict_integrity.py",ROOT/"scripts/run_current_research.py"])
    paths.extend(B.rglob("*"))
    for p in paths:
        if p.is_file() and "__pycache__" not in p.parts and p.suffix!=".pyc" and not p.name.startswith(".") and p.name!="delivery_release.json":
            name=str(p.relative_to(ROOT))
            add_uncontracted(files,name,lambda:sha256(p))
    for name,digest in parent_files.items():
        require(files[name]==digest,"Final graph overwrote an immutable parent artifact: "+name)
    checked=verify_files(ROOT,files)
    checked["original_contract_files_preserved"]=contracted_files
    checked_parent=dict(files_covered_by_final_verification=len(parent_files),parent_sha256=sha256(parent),
        exact_parent_graph_preserved=True,historical_publications_verified_in_archive=len(live),
        method="Single full final-graph checksum pass covers every exact parent artifact and its declared source/publication archives.")
    save(B/"delivery_release.json",dict(status="SEALED_MODULAR_RESEARCH_AWAITING_REVIEW",files=files,publication=publication,
          verification=checked,parent_verification=checked_parent,parent_sha256=sha256(parent),
          planned_models=850,planned_accounts=630,selected=json.loads((B/"selection.json").read_text())["selected"],
          holdout_accessed=False,pristine_independent_validation=False,production_approved=False))
    print("Sealed",checked,flush=True)
if __name__=="__main__":main()
