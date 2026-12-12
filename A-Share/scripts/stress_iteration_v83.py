"""Fixed selected-strategy execution pressures; never used for candidate admission."""
import json, multiprocessing, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from quant_research.strict_integrity import require, sha256
from quant_research.research_review import freeze_plan
import research_iteration_v83 as study
from build_factors_v82 import save

SCENARIOS = {"impact_double": {"impact_coefficient": 1.}, "capacity_one_percent": {"participation": .01}}


def one(s):
    from stress_execution_v82 import audit_case
    result = study.BOOK.one(s)
    require(result["status"] == "AUDITED", "Stress failure retained: " + str(result))
    return audit_case(s, study.BOOK.physical.P / "accounts" / s["id"])


def main():
    b = study.B; selection = json.loads((b / "selection.json").read_text())
    selected = selection["selected"]
    freeze_plan(b / "stress_plan.json", dict(selected=selected, scenarios=SCENARIOS,
        source_sha256=sha256(__file__), selection_sha256=sha256(b / "selection.json"),
        excluded_from_selection=True, holdout_accessed=False))
    if selected == "control":
        prior = json.loads((study.PARENT / "execution_stress_acceptance.json").read_text())
        require(prior["status"] == "PASS" and prior["selected"] == "full_catboost", "Missing selected control stresses")
        from stress_execution_v82 import audit_case
        rows = []
        for a in prior["rows"]:
            receipt = study.ROOT / a["receipt_path"]
            require(sha256(receipt) == a["receipt_sha256"], "Parent stress changed")
            s = json.loads(receipt.read_text())["spec"]
            rows.append(audit_case(s, receipt.parent))
    else:
        study.PLAN = json.loads((b / "plan.json").read_text()); study.setup()
        parent = study.BOOK.physical.P; dest = b / "execution_stress/physical"
        (dest / "inputs").mkdir(parents=True, exist_ok=True)
        for p in (parent / "inputs").iterdir():
            if p.is_file() and not (dest / "inputs" / p.name).exists(): shutil.copyfile(p, dest / "inputs" / p.name)
        if not (dest / "parent_snapshot.json").exists(): shutil.copyfile(parent / "snapshot.json", dest / "parent_snapshot.json")
        freeze_plan(dest / "snapshot.json", dict(parent_snapshot_path=str((parent / "snapshot.json").relative_to(study.ROOT)),
            parent_snapshot_archive="parent_snapshot.json", parent_snapshot_sha256=sha256(parent / "snapshot.json"),
            stress_plan_sha256=sha256(b / "stress_plan.json"), implementation_sha256={str(study.Path(__file__).relative_to(study.ROOT)): sha256(__file__)}, holdout_accessed=False))
        study.BOOK.physical.P = dest
        specs = [dict(s, **overrides, id=s["id"]+"__stress__"+name, execution_scenario=name)
                 for s in study.PLAN["specs"] if s["variant83"] == selected for name, overrides in SCENARIOS.items()]
        freeze_plan(b / "execution_stress/resolved_plan.json", dict(specs=specs))
        rows = []
        with ProcessPoolExecutor(max_workers=20, mp_context=multiprocessing.get_context("fork")) as pool:
            for f in as_completed([pool.submit(one, s) for s in specs]):
                rows.append(f.result()); print("Stress audited", len(rows), flush=True)
    require(len(rows) == 20, "Incomplete stress inventory")
    save(b / "stress_acceptance.json", dict(status="PASS", selected=selected, checked=20,
        mode="sealed_parent_reaudit" if selected=="control" else "new_raw_ledgers", rows=rows, holdout_accessed=False))


if __name__ == "__main__": main()
