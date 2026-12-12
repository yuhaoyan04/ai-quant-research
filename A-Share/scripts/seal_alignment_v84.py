"""Seal original V82 contracts and every new account under a single verified graph."""
import json, re, shutil, sys
from pathlib import Path
from quant_research.strict_integrity import require, sha256, source_migrations, verify_files
from quant_research.release_contracts_v82 import merge_contract_files, add_uncontracted
from train_alignment_v84 import B, PARENT, PARENT_SHA, ROOT, save


def main():
    require(not (B / "delivery_release.json").exists(), "Already sealed")
    for stage in ["preparation", "preparation_audit", "fit", "model_audit", "accounts", "analysis", "diagnostic", "stress", "publication", "public_export"]:
        require(json.loads((B / f"{stage}_acceptance.json").read_text())["status"] == "PASS", "Incomplete " + stage)
    parent = PARENT / "delivery_release.json"
    require(sha256(parent) == PARENT_SHA, "Parent release changed")
    record = json.loads(parent.read_text()); moves = source_migrations(ROOT)
    aliases = record.get("publication", {})
    files = {moves.get((n, h), n): h for n, h in record["files"].items() if n not in aliases}
    original = files.copy()
    plan = json.loads((B / "plan.json").read_text())
    accepted = json.loads((B / "accounts_acceptance.json").read_text())
    require(len(plan["specs"]) == accepted["checked"] == len(accepted["rows"]) == 40 and
            {s["id"] for s in plan["specs"]} == {a["id"] for a in accepted["rows"]}, "Registered account inventory differs")
    controls = [a for a in accepted["rows"] if a["variant"] == "control"]
    require(len(controls) == 10 and all(a["control_max_error"] == 0 for a in controls), "Matched controls not reproduced")
    require(json.loads((B / "accounts_acceptance.json").read_text())["plan_sha256"] == sha256(B / "plan.json") and
            json.loads((B / "physical/snapshot.json").read_text())["plan_sha256"] == sha256(B / "plan.json"), "Original replay protocol changed")
    for receipt, source in [("model_audit_plan.json", "audit_alignment_v84.py"),
                            ("diagnostic_plan.json", "diagnose_alignment_v84.py"),
                            ("stress_plan.json", "stress_alignment_v84.py")]:
        require(json.loads((B / receipt).read_text())["source_sha256"] == sha256(ROOT / "scripts" / source), "Audited source changed: " + source)
    merge_contract_files(files, "", plan["implementation_and_forecast_files"])
    preparation = json.loads((B / "preparation_acceptance.json").read_text())
    merge_contract_files(files, str(B.relative_to(ROOT)), preparation["files"])
    audits = json.loads((B / "model_audit_acceptance.json").read_text())["results"]
    require(len(audits) == 30, "New model inventory incomplete")
    from train_alignment_v84 import task_id
    for a in audits:
        folder = B / "fits" / task_id(a["task"])
        require(sha256(folder / "receipt.json") == a["receipt_sha256"], "Audited model changed")
        r = json.loads((folder / "receipt.json").read_text())
        require(r["plan_sha256"] == sha256(B / "plan.json") and r["preparation_sha256"] == sha256(B / "preparation_acceptance.json"), "Fit data contract changed")
        merge_contract_files(files, str(folder.relative_to(ROOT)), dict(r["files"], **{"receipt.json": a["receipt_sha256"]}))
    merge_contract_files(files, "", json.loads((B / "model_bindings.json").read_text())["files"])
    for item in json.loads((B / "accounts_acceptance.json").read_text())["rows"]:
        folder = B / "physical/accounts" / item["id"]
        require(sha256(folder / "receipt.json") == item["receipt_sha256"], "Audited account changed")
        r = json.loads((folder / "receipt.json").read_text())
        require(r["snapshot_sha256"] == sha256(B / "physical/snapshot.json"), "Snapshot changed")
        merge_contract_files(files, str(folder.relative_to(ROOT)), dict(r["files"], **{"receipt.json": item["receipt_sha256"]}))
    for item in json.loads((B / "stress_acceptance.json").read_text())["rows"]:
        path = ROOT / item["receipt_path"]
        require(sha256(path) == item["receipt_sha256"], "Audited stress changed")
        r = json.loads(path.read_text())
        merge_contract_files(files, str(path.parent.relative_to(ROOT)), dict(r["files"], **{"receipt.json": item["receipt_sha256"]}))
    public = json.loads((B / "public_export_acceptance.json").read_text())
    require(public["tests_passed"] >= 1047 and public["report_sha256"] == sha256(ROOT / "PROJECT.md"), "Public package stale")
    tests = (B / "tests.log").read_text(); n = re.search(r"(\d+) passed", tests)
    require(n and int(n[1]) >= 1047 and "FAILED" not in tests, "Local tests incomplete")
    code = json.loads((B / "public_code_source_checksums.json").read_text())["files"]
    merge_contract_files(files, "", code)
    render = json.loads((B / "render_validation.json").read_text())
    merge_contract_files(files, "", {"PROJECT.md": public["report_sha256"], "docs/PROJECT.html": render["html_sha256"]})
    require(render["katex_errors"] == 0, "Formula rendering errors")
    files[str(parent.relative_to(ROOT))] = PARENT_SHA
    aliases = {}
    for name in ["PROJECT.md", "README.md", "config/current_research.yaml", "docs/PROJECT.html"]:
        p = B / "publication" / name; p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, p); aliases[name] = str(p.relative_to(ROOT))
    (B / "logs").mkdir(exist_ok=True)
    for p in (ROOT / "run_logs").glob("v84_*.log"): shutil.copyfile(p, B / "logs" / p.name)
    for p in B.rglob("*"):
        if p.is_file() and p.name != "delivery_release.json" and not p.name.startswith(".") and "__pycache__" not in p.parts:
            add_uncontracted(files, str(p.relative_to(ROOT)), lambda: sha256(p))
    for name, expected in original.items(): require(files[name] == expected, "Original parent contract overwritten")
    checked = verify_files(ROOT, files)
    selection = json.loads((B / "selection.json").read_text())
    save(B / "delivery_release.json", dict(status="SEALED_RESEARCH_ITERATION_AWAITING_REVIEW", files=files, publication=aliases,
        verification=checked, parent_sha256=PARENT_SHA, exact_parent_contract_graph_preserved=True,
        primary_accounts=40, stress_accounts=20, new_model_fits=30, selected=selection["selected"],
        effective_parent_strategy="full_catboost", holdout_accessed=False, pristine_independent_validation=False,
        production_approved=False, tests=int(n[1])))
    print("Sealed", checked, flush=True)


if __name__ == "__main__": main()
