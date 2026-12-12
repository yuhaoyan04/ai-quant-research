"""Finish the authorized fixed protocol, including an honest failed economic gate."""
import json,os,subprocess,sys,time
from pathlib import Path
from quant_research.strict_integrity import require
from quant_research.ingest import ROOT
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_final_evaluation_v88'


def running(name):
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:args=(p/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError):continue
        if b'scripts/'+name.encode() in args:return True
    return False


def main():
    for stage,owner in [('fit','fit_final_evaluation_v88.py'),('preparation','prepare_final_evaluation_v88.py')]:
        while not (B/f'{stage}_acceptance.json').exists():
            require(running(owner),'Missing '+stage+' acceptance; retained job needs review');time.sleep(20)
        require(json.loads((B/f'{stage}_acceptance.json').read_text())['status']=='PASS','Failed '+stage)
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',PAIRED_RESEARCH_CONFIG='config/end_to_end_v60.yaml')
    for stage,entry in [('accounts','run_final_evaluation_v88.py'),('prediction_audit','audit_final_evaluation_v88.py'),
        ('analysis','analyze_final_evaluation_v88.py'),('publication','publish_final_evaluation_v88.py')]:
        if (B/f'{stage}_acceptance.json').exists():continue
        print('Starting',stage,flush=True)
        with (ROOT/'run_logs'/f'v88_{stage}.log').open('a') as log:subprocess.run([sys.executable,str(ROOT/'scripts'/entry)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print('Completed',stage,flush=True)
    with (B/'tests.log').open('w') as log:subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/validate_public_v88.py')],cwd=ROOT,env=env,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/seal_final_evaluation_v88.py')],cwd=ROOT,env=env,check=True)
    print('Final fixed evaluation sealed; no retuning or secondary-clock substitution',flush=True)


if __name__=='__main__':main()
