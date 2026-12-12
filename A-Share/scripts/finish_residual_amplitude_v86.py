"""Complete all registered signal-map cases, independent diagnostics and release checks."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from quant_research.strict_integrity import require
from research_residual_amplitude_v86 import B,ROOT


def alive(pid):
    try:
        p=Path(f'/proc/{pid}');return (p/'stat').read_text().split(') ',1)[1].split()[0]!='Z' and b'research_residual_amplitude_v86.py' in (p/'cmdline').read_bytes()
    except FileNotFoundError:return False


def main():
    p=argparse.ArgumentParser();p.add_argument('--owner-pid',type=int,required=True);pid=p.parse_args().owner_pid
    while not (B/'accounts_acceptance.json').exists():
        require(alive(pid),'Replay owner ended before full acceptance; inspect retained cases');time.sleep(20)
    while alive(pid):time.sleep(2)
    require(json.loads((B/'accounts_acceptance.json').read_text())['checked']==90,'Incomplete accounts')
    require(json.loads((B/'signal_audit_acceptance.json').read_text())['status']=='PASS','Signal audit incomplete')
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
        PAIRED_RESEARCH_CONFIG='config/end_to_end_v60.yaml',A_SHARE_V82_CACHE='/dev/shm/a_share_research_v86_cache',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    for stage,entry in [('engineering','audit_replay_dispatch_v86.py'),('analysis','analyze_residual_amplitude_v86.py'),('diagnostic','diagnose_residual_amplitude_v86.py'),('stress','stress_residual_amplitude_v86.py'),('publication','publish_residual_amplitude_v86.py')]:
        if not (B/f'{stage}_acceptance.json').exists():
            print('Starting',stage,flush=True)
            with (ROOT/'run_logs'/f'v86_{stage}.log').open('a') as log:subprocess.run([sys.executable,str(ROOT/'scripts'/entry)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('Completed',stage,flush=True)
    with (B/'tests.log').open('w') as log:subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Local tests complete',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/validate_public_v86.py')],cwd=ROOT,env=env,check=True)
    print('Public tests complete; sealing original contracts',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/seal_residual_amplitude_v86.py')],cwd=ROOT,env=env,check=True)
    print('Sealed; run normal and optimized read-only checks',flush=True)


if __name__=='__main__':main()
