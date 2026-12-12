"""Seal original V82 contracts and every new account under a single verified graph."""
import json, re, shutil, sys
from pathlib import Path
from quant_research.strict_integrity import require, sha256, source_migrations, verify_files
from quant_research.release_contracts_v82 import merge_contract_files, add_uncontracted
from research_residual_amplitude_v86 import B, PARENT, PARENT_SHA, ROOT, save


def main():
    require(not (B / "delivery_release.json").exists(), "Already sealed")
    for stage in ["accounts", "engineering", "analysis", "signal_audit", "diagnostic", "stress", "publication", "public_export"]:
        require(json.loads((B / f"{stage}_acceptance.json").read_text())["status"] == "PASS", "Incomplete " + stage)
    parent = PARENT / "delivery_release.json"
    require(sha256(parent) == PARENT_SHA, "Parent release changed")
    record = json.loads(parent.read_text()); moves = source_migrations(ROOT)
    aliases = record.get("publication", {})
    files = {moves.get((n, h), n): h for n, h in record["files"].items() if n not in aliases}
    original = files.copy()
    plan = json.loads((B / "plan.json").read_text())
    accepted = json.loads((B / "accounts_acceptance.json").read_text())
    require(len(plan["specs"]) == accepted["checked"] == len(accepted["rows"]) == 90 and
            {s["id"] for s in plan["specs"]} == {a["id"] for a in accepted["rows"]}, "Registered account inventory differs")
    controls = [a for a in accepted["rows"] if a["shadow_max_error"] is not None]
    require(len(controls) == 50 and all(a["shadow_max_error"] == 0 for a in controls), "Matched controls not reproduced")
    require(json.loads((B / "accounts_acceptance.json").read_text())["plan_sha256"] == sha256(B / "plan.json") and
            json.loads((B / "physical/snapshot.json").read_text())["plan_sha256"] == sha256(B / "plan.json"), "Original replay protocol changed")
    for receipt, source in [("engineering_audit_plan.json", "audit_replay_dispatch_v86.py"),
                            ("signal_audit_plan.json", "audit_residual_amplitude_v86.py"),
                            ("diagnostic_plan.json", "diagnose_residual_amplitude_v86.py"),
                            ("stress_plan.json", "stress_residual_amplitude_v86.py")]:
        require(json.loads((B / receipt).read_text())["source_sha256"] == sha256(ROOT / "scripts" / source), "Audited source changed: " + source)
    merge_contract_files(files, "", plan["implementation_and_forecast_files"])
    for item in json.loads((B / "accounts_acceptance.json").read_text())["rows"]:
        folder = B / "physical/accounts" / item["id"]
        require(sha256(folder / "receipt.json") == item["receipt_sha256"], "Audited account changed")
        r = json.loads((folder / "receipt.json").read_text())
        require(r["snapshot_sha256"] == sha256(B / "physical/snapshot.json"), "Snapshot changed")
        merge_contract_files(files, str(folder.relative_to(ROOT)), dict(r["files"], **{"receipt.json": item["receipt_sha256"]}))
    for item in sum([json.loads((B / "stress_acceptance.json").read_text())[k] for k in ["rows","clock_rows"]], []):
        path = ROOT / item["receipt_path"]
        require(sha256(path) == item["receipt_sha256"], "Audited stress changed")
        r = json.loads(path.read_text())
        merge_contract_files(files, str(path.parent.relative_to(ROOT)), dict(r["files"], **{"receipt.json": item["receipt_sha256"]}))
    public = json.loads((B / "public_export_acceptance.json").read_text())
    require(public["tests_passed"] >= 1059 and public["report_sha256"] == sha256(ROOT / "PROJECT.md"), "Public package stale")
    tests = (B / "tests.log").read_text(); n = re.search(r"(\d+) passed", tests)
    require(n and int(n[1]) >= 1059 and "FAILED" not in tests, "Local tests incomplete")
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
    for p in (ROOT / "run_logs").glob("v86_*.log"): shutil.copyfile(p, B / "logs" / p.name)
    for p in B.rglob("*"):
        if p.is_file() and p.name != "delivery_release.json" and not p.name.startswith(".") and "__pycache__" not in p.parts:
            add_uncontracted(files, str(p.relative_to(ROOT)), lambda: sha256(p))
    for name, expected in original.items(): require(files[name] == expected, "Original parent contract overwritten")
    checked = verify_files(ROOT, files)
    selection = json.loads((B / "selection.json").read_text())
    save(B / "delivery_release.json", dict(status="SEALED_RESEARCH_ITERATION_AWAITING_REVIEW", files=files, publication=aliases,
        verification=checked, parent_sha256=PARENT_SHA, exact_parent_contract_graph_preserved=True,
        primary_accounts=90, stress_accounts=40, new_model_fits=0, selected=selection["selected"],
        effective_parent_strategy="full_catboost", holdout_accessed=False, pristine_independent_validation=False,
        production_approved=False, tests=int(n[1])))
    print("Sealed", checked, flush=True)


if __name__ == "__main__": main()
