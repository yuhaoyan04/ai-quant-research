"""Read-only V78 project review, with the known historical release as trust anchor."""
import json
import os
import subprocess
import sys

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_release

EXPECTED_RELEASE = "47725661ab483a253fdb634f286453c1f0367b96df189c6987a3a94f4d893c19"


def main():
    release = ROOT / "data/processed/a_share_final_replay_v78/delivery_release.json"
    require(sha256(release) == EXPECTED_RELEASE, "The V78 release manifest differs from its delivered fingerprint")
    verified = verify_release(ROOT, release, check_live=True)
    require(verified["manifest_sha256"] == EXPECTED_RELEASE, "Manifest changed during review")
    result = {"frozen_release": verified}
    env = dict(os.environ, PYTHONPATH="src:scripts", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for name in ["download", "factor", "models", "solver", "portfolio", "inventory", "benchmark"]:
        entry = ROOT / "scripts" / f"{name}_review_v79.py"
        print("Checking " + name, file=sys.stderr, flush=True)
        output = subprocess.check_output([sys.executable, str(entry)], cwd=ROOT, env=env, text=True)
        result[name] = json.loads(output)
    result["limitations"] = ["Benchmark gaps excluded", "Historical financial availability assumed",
                             "Opening capacity and impact modeled", "Previously viewed historical evaluation"]
    result["review_source_sha256"] = {p.name: sha256(p) for p in sorted((ROOT / "scripts").glob("*review_v79.py"))}
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
