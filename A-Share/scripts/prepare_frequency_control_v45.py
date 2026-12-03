"""Materialize identical, verified parent inputs for the cadence diagnostic."""

from pathlib import Path
import json
import shutil
import yaml
from quant_research.ingest import ROOT
from quant_research.research_review import checked_file, digest, verify_cached_bundle
from quant_research.research_boundary import require_sealed_research_policy
from fit_rich_factor_study import write_json


def run():
    main = yaml.safe_load((ROOT / "config/portfolio_decisions_v45.yaml").read_text())
    cfg = yaml.safe_load(
        (ROOT / "config/portfolio_frequency_control_v45.yaml").read_text()
    )
    require_sealed_research_policy(main)
    require_sealed_research_policy(cfg)
    source = ROOT / main["output"] / "inputs"
    target = ROOT / cfg["output"] / "inputs"
    files = [source / "persistence.json"]
    for label in ["continuous", *[f"fold_{y}" for y in cfg["folds"]]]:
        folder = source / label
        m = json.loads((folder / "manifest.json").read_text())
        verify_cached_bundle(folder, m)
        files.extend([folder / "manifest.json", *[folder / n for n in m["files"]]])
    hashes = {}
    for file in files:
        sha = digest(file)
        relative = file.relative_to(source)
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(file, dest)
        checked_file(dest, sha)
        hashes[str(relative)] = sha
    write_json(
        target / "parent_inputs.json",
        dict(
            holdout_accessed=False,
            parent=str(source.relative_to(ROOT)),
            files=hashes,
            source_sha256=digest(Path(__file__)),
        ),
    )
    print("Diagnostic inputs exactly match registered parent inputs", flush=True)


if __name__ == "__main__":
    run()
