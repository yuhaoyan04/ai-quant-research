"""Seal rebuilt research data, fresh fits, research ledgers, code and publication."""
import json
import re
import shutil
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, source_migrations, verify_files
from rebuild_research_v81 import B, save


def main():
    release = B / "delivery_release.json"
    require(not release.exists(), "Research revision already sealed")
    for name in ["data", "fit", "model_audit", "replay", "analysis"]:
        require(json.loads((B / f"{name}_acceptance.json").read_text())["status"] == "PASS",
                "Incomplete stage " + name)
    tests = (B / "tests.log").read_text()
    matched = re.search(r"(\d+) passed", tests)
    require(matched and int(matched.group(1)) >= 1000 and "FAILED" not in tests, "Tests must pass")
    parent = ROOT / "data/processed/a_share_final_replay_v78/delivery_release.json"
    require(sha256(parent) == "47725661ab483a253fdb634f286453c1f0367b96df189c6987a3a94f4d893c19",
            "Unexpected historical parent")
    moves = source_migrations(ROOT)
    files = {moves.get((name, digest), name): digest for name, digest in json.loads(parent.read_text())["files"].items()}
    files[str(parent.relative_to(ROOT))] = sha256(parent)
    publication = {}
    for name in ["PROJECT.md", "README.md", "config/current_research.yaml", "docs/PROJECT.html"]:
        archive = B / "publication" / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, archive)
        publication[name] = str(archive.relative_to(ROOT))
    paths = list((ROOT / "scripts").glob("*v81*")) + [
        ROOT / "src/quant_research/strict_integrity.py", ROOT / "scripts/run_current_research.py",
        ROOT / "config/research_v81.yaml", ROOT / "config/source_migrations_v81.yaml",
        ROOT / "config/execution_sensitivity_v81.yaml"]
    paths += [ROOT / name for name in publication]
    paths += list((ROOT / "docs/figures/research_v81").glob("*"))
    paths += list((ROOT / "src/quant_research").glob("*v81*"))
    paths += list((ROOT / "tests").glob("*v81*"))
    paths += list(B.rglob("*"))
    paths += list((ROOT / "data/processed/a_share_benchmark_repair_v80").glob("*"))
    for p in paths:
        if p.is_file() and not p.name.startswith(".") and p.name != "delivery_release.json":
            files[str(p.relative_to(ROOT))] = sha256(p)
    checked = verify_files(ROOT, files)
    save(release, dict(status="SEALED_RESEARCH_PERIOD_REPRODUCTION_AWAITING_REVIEW", files=files,
                       publication=publication, verification=checked, holdout_accessed=False,
                       selection="Preregistered research-period depth comparison", parent_sha256=sha256(parent)))
    print("Research-only revision sealed", checked, flush=True)


if __name__ == "__main__":
    main()
