"""Run the synthetic/contract regression suite and bind its source receipt."""
import json,os,re,subprocess,sys
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256

BASE=ROOT/'data/processed/a_share_data_integrity_v75'


def main():
    log=ROOT/'run_logs/data_integrity_v75_full_tests.log'
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    with log.open('w') as out:result=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
    require(result.returncode==0,'Regression tests failed; see '+str(log))
    found=re.search(r'(\d+) passed',log.read_text());require(found is not None,'Test summary missing')
    receipt=dict(passed=int(found.group(1)),failures=0,log_path=str(log.relative_to(ROOT)),log_sha256=sha256(log),
        test_files={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'tests').rglob('*.py')})
    (BASE/'test_acceptance.json').write_text(json.dumps(receipt,indent=2)+'\n');print('Tests passed:',receipt['passed'],flush=True)


if __name__=='__main__':main()
