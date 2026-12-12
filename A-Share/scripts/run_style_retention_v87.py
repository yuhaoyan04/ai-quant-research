"""Fixed-score research iteration; sealed releases are always read-only."""
import argparse, json, os, subprocess, sys
from quant_research.ingest import ROOT
from quant_research.strict_integrity import verify_release, require

B = ROOT / "data/processed/a_share_research_v87"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["all", "execution", "analysis", "audit", "verify"], default="audit")
    a = p.parse_args(); release = B / "delivery_release.json"
    if release.exists():
        print(json.dumps(verify_release(ROOT, release, check_live=True))); return
    require(a.phase != "verify", "Iteration is not sealed")
    require(__debug__, "Unsealed legacy execution requires assertions")
    env = dict(os.environ, PYTHONPATH="src:scripts", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def run(name): subprocess.run([sys.executable, str(ROOT / "scripts" / name)], cwd=ROOT, env=env, check=True)
    if a.phase == "execution": run("research_style_retention_v87.py"); return
    if a.phase == "all": run("research_style_retention_v87.py")
    if a.phase in {"all", "analysis"}: run("analyze_style_retention_v87.py")
    else:
        acceptance = json.loads((B / "accounts_acceptance.json").read_text())
        require(acceptance["status"] == "PASS", "Pending accounts")
        from audit_style_retention_v87 import audit_case
        specs = json.loads((B / "plan.json").read_text())["specs"]
        import research_style_retention_v87 as study
        study.PLAN = json.loads((B / "plan.json").read_text())
        study.setup()
        for s in specs: audit_case(s, B / "physical/accounts" / s["id"])
        print("All accounts reconciled; seal before using release verification")


if __name__ == "__main__": main()
