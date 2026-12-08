"""Run the regression suite from a fresh code-only export, without local data."""
import json,os,re,subprocess,sys,tempfile
from pathlib import Path
from export_public_project import export
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256


def main():
    base=ROOT/'data/processed/a_share_model_integrity_v76';require(not (base/'delivery_release.json').exists(),'Public audit sealed')
    destination=Path(tempfile.mkdtemp(prefix='a-share-model-audit-v76-public-'))/'A-Share';result=export(destination)
    log=ROOT/'run_logs/model_integrity_v76_public_tests.log'
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    with log.open('w') as out:p=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=destination,env=env,stdout=out,stderr=subprocess.STDOUT)
    require(p.returncode==0,'Fresh code-only tests failed: '+str(log));found=re.search(r'(\d+) passed',log.read_text());require(found is not None,'Missing public test summary')
    source={str(f.relative_to(ROOT)):sha256(f) for folder in ['src','scripts','tests','config'] for f in (ROOT/folder).rglob('*') if f.is_file() and f.suffix in ['.py','.yaml','.js']}
    for name,expected in source.items():require((destination/name).is_file() and sha256(destination/name)==expected,'Export source differs: '+name)
    receipt=dict(passed=int(found.group(1)),failures=0,export=str(destination),export_summary=result,source_files=source,
        log_path=str(log.relative_to(ROOT)),log_sha256=sha256(log),local_market_files_in_export=False,new_market_model_fits=0,new_backtests=0,new_holdout_evaluations=0)
    (base/'public_test_acceptance.json').write_text(json.dumps(receipt,indent=2)+'\n');print('Fresh data-free public tests passed',receipt['passed'],destination,flush=True)


if __name__=='__main__':main()
