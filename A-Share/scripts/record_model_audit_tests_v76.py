"""Record the full regression suite without market-model training."""
import json,os,re,subprocess,sys
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256


def main():
    base=ROOT/'data/processed/a_share_model_integrity_v76';log=ROOT/'run_logs/model_integrity_v76_full_tests.log'
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    with log.open('w') as out:p=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
    require(p.returncode==0,'Regression tests failed: '+str(log));found=re.search(r'(\d+) passed',log.read_text());require(found is not None,'Missing test summary')
    result=dict(passed=int(found.group(1)),failures=0,log_path=str(log.relative_to(ROOT)),log_sha256=sha256(log),test_files={str(f.relative_to(ROOT)):sha256(f) for f in (ROOT/'tests').rglob('*.py')})
    (base/'test_acceptance.json').write_text(json.dumps(result,indent=2)+'\n');print('Tests passed',result['passed'],flush=True)


if __name__=='__main__':main()
