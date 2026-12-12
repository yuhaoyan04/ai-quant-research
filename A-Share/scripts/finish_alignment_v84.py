"""Complete a sole training owner's audits, paired accounts, publication and release."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from quant_research.strict_integrity import require,sha256
from train_alignment_v84 import B,ROOT,task_id


def alive(pid):
    try:
        p=Path(f'/proc/{pid}');return (p/'stat').read_text().split(') ',1)[1].split()[0]!='Z' and b'train_alignment_v84.py' in (p/'cmdline').read_bytes()
    except FileNotFoundError:return False


def main():
    p=argparse.ArgumentParser();p.add_argument('--owner-pid',type=int,required=True);pid=p.parse_args().owner_pid
    while not (B/'fit_acceptance.json').exists():
        require(alive(pid),'Training owner ended before full acceptance; inspect retained logs');time.sleep(20)
    while alive(pid):time.sleep(2)
    require(json.loads((B/'fit_acceptance.json').read_text())['models']==30,'Incomplete fit inventory')
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PAIRED_RESEARCH_CONFIG='config/end_to_end_v60.yaml',A_SHARE_V82_CACHE='/dev/shm/a_share_research_v84_cache',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    for stage,entry in [('model_audit','audit_alignment_v84.py'),('accounts','replay_alignment_v84.py'),('analysis','analyze_alignment_v84.py'),
                        ('diagnostic','diagnose_alignment_v84.py'),('stress','stress_alignment_v84.py'),('publication','publish_alignment_v84.py')]:
        if stage=='accounts':
            for a in json.loads((B/'model_audit_acceptance.json').read_text())['results']:
                require(sha256(B/'fits'/task_id(a['task'])/'receipt.json')==a['receipt_sha256'],'Audited model changed before replay')
        if not (B/f'{stage}_acceptance.json').exists():
            print('Starting',stage,flush=True)
            with (ROOT/'run_logs'/f'v84_{stage}.log').open('a') as log:
                subprocess.run([sys.executable,str(ROOT/'scripts'/entry)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('Completed',stage,flush=True)
    with (B/'tests.log').open('w') as log:subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Local tests complete',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/validate_public_v84.py')],cwd=ROOT,env=env,check=True)
    print('Public tests complete; sealing original contracts',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/seal_alignment_v84.py')],cwd=ROOT,env=env,check=True)
    print('Sealed; run normal and optimized read-only verification',flush=True)


if __name__=='__main__':main()
