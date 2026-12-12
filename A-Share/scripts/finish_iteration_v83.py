"""Finish the registered study after its sole replay owner; stop on failed evidence."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
from quant_research.strict_integrity import require
from research_iteration_v83 import B, ROOT


def alive(pid):
    try:
        p = Path(f"/proc/{pid}")
        state = (p / "stat").read_text().split(") ", 1)[1].split()[0]
        return state != "Z" and b"research_iteration_v83.py" in (p / "cmdline").read_bytes()
    except FileNotFoundError: return False


def main():
    p = argparse.ArgumentParser(); p.add_argument("--owner-pid", type=int, required=True)
    owner = p.parse_args().owner_pid
    while not (B / "accounts_acceptance.json").exists():
        require(alive(owner), "Replay owner ended before account acceptance; inspect retained logs")
        time.sleep(20)
    while alive(owner): time.sleep(2)
    require(json.loads((B / "accounts_acceptance.json").read_text())["status"] == "PASS", "Accounts not accepted")
    env = dict(os.environ, PYTHONPATH="src:scripts", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        A_SHARE_V82_CACHE="/dev/shm/a_share_research_v83_cache", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    stages = [("analysis", "analyze_iteration_v83.py"), ("diagnostic", "diagnose_iteration_v83.py"),
              ("stress", "stress_iteration_v83.py"), ("publication", "publish_iteration_v83.py")]
    for name, entry in stages:
        if not (B / f"{name}_acceptance.json").exists():
            print("Starting", name, flush=True)
            subprocess.run([sys.executable, str(ROOT / "scripts" / entry)], cwd=ROOT, env=env, check=True)
    with (B / "tests.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Local tests complete", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/validate_public_v83.py")], cwd=ROOT, env=env, check=True)
    print("Public tests complete; sealing original contracts", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/seal_iteration_v83.py")], cwd=ROOT, env=env, check=True)
    print("Study sealed; verify normal and optimized closed entry points", flush=True)


if __name__ == "__main__": main()
