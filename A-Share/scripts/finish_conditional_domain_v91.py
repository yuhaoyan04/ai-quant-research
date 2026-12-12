"""Wait for the twelve declared fits, then execute two isolated clock scopes."""
import json,subprocess,sys,time
from quant_research.ingest import ROOT


def main():
    b=ROOT/'data/processed/a_share_conditional_domain_v91'
    while not (b/'fit_acceptance.json').exists():time.sleep(10)
    if json.loads((b/'fit_acceptance.json').read_text())['status']!='PASS':raise ValueError('Conditional models not accepted')
    script=str(ROOT/'scripts/replay_conditional_domain_v91.py')
    subprocess.run([sys.executable,script,'--mode','research','--register-only'],cwd=ROOT,check=True)
    processes=[]
    for mode in ['research','development']:
        log=(ROOT/f'run_logs/v91_{mode}.log').open('w')
        p=subprocess.Popen([sys.executable,script,'--mode',mode,'--workers','12'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        processes.append((p,log,mode));print('Started domain replay',mode,p.pid,flush=True)
    for p,log,mode in processes:
        code=p.wait();log.close()
        if code:raise RuntimeError('Retained incomplete domain phase '+mode)
    print('All96 domain accounts complete',flush=True)


if __name__=='__main__':main()
