"""Validate final public source in isolation, without datasets or model payloads."""
import json,os,re,subprocess,sys,tempfile,time
from pathlib import Path
from export_public_v82 import main as export
from run_final_evaluation_v88 import B,ROOT,save
from quant_research.strict_integrity import require,sha256

def main():
    while not (B/"publication_acceptance.json").exists():
        if (B/"analysis_pipeline_completed.json").exists():raise ValueError("Publication missing after pipeline completion")
        time.sleep(15)
    record=json.loads((B/"publication_acceptance.json").read_text())
    require(record["status"]=="PASS" and record["report_sha256"]==sha256(ROOT/"PROJECT.md"),"Publication is not current")
    destination=Path(tempfile.mkdtemp(prefix="a-share-public-v82-"));result=export(destination)
    forbidden={".parquet",".npy",".npz",".joblib",".pkl",".pickle",".arrow",".feather"}
    require(not (destination/"data").exists() and not any(p.suffix in forbidden for p in destination.rglob("*") if p.is_file()),"Private payload in public export")
    env=dict(os.environ,PYTHONPATH="src:scripts",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    subprocess.run([sys.executable,"-c","from pathlib import Path; from quant_research.ingest import ROOT; from quant_research.strict_integrity import require; require(ROOT == Path.cwd(), 'Public tests imported live-workspace code')"],cwd=destination,env=env,check=True)
    with (B/"public_tests.log").open("w") as log:
        subprocess.run([sys.executable,"-m","pytest","-q"],cwd=destination,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    text=(B/"public_tests.log").read_text();n=re.search(r"(\d+) passed",text)
    require(n and int(n[1])>=1083 and "FAILED" not in text,"Public source tests incomplete")
    require(record["report_sha256"]==sha256(ROOT/"PROJECT.md"),"Publication changed during public tests; export the final version again")
    files={str(p.relative_to(destination)):sha256(p) for p in destination.rglob("*") if p.is_file() and
        "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and p.suffix!=".pyc"}
    save(B/"public_source_manifest.json",dict(destination=str(destination),files=files,observations_and_models_included=False))
    code_files={name:digest for name,digest in files.items() if Path(name).parts[0] in ["src","scripts","tests","config"]}
    for name,digest in code_files.items():require(sha256(ROOT/name)==digest,"Live code changed during public tests: "+name)
    save(B/"public_code_source_checksums.json",dict(files=code_files))
    save(B/"public_export_acceptance.json",dict(status="PASS",tests_passed=int(n[1]),destination=str(destination),export=result,
        source_sha256=sha256(__file__),exporter_sha256=sha256(ROOT/"scripts/export_public_v82.py"),report_sha256=record["report_sha256"],
        data_absent=True,models_absent=True,private_env_absent=not (destination/".env").exists(),holdout_evaluated=True,public_tests_accessed_observations=False))
    print("Public source accepted",n[1],"tests",destination,flush=True)

if __name__=="__main__":main()
