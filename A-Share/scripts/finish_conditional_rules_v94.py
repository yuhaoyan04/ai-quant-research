"""Run the two bounded scopes after conditional-rule weights are frozen."""
import json,subprocess,sys,time
from quant_research.ingest import ROOT


def main():
    b=ROOT/'data/processed/a_share_conditional_rules_v94'
    while not (b/'fit_acceptance.json').exists():time.sleep(10)
    if json.loads((b/'fit_acceptance.json').read_text())['status']!='PASS':raise ValueError('Rule weights not accepted')
    processes=[]
    for mode in ['research','development']:
        log=(ROOT/f'run_logs/v94_{mode}.log').open('w');p=subprocess.Popen([sys.executable,str(ROOT/'scripts/replay_conditional_rules_v94.py'),'--mode',mode,'--workers','12'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        processes.append((p,log));print('Started rule replay',mode,p.pid,flush=True)
    for p,log in processes:
        code=p.wait();log.close()
        if code:raise RuntimeError('Retained incomplete rule phase')
    print('All48 new factor-rule accounts complete',flush=True)


if __name__=='__main__':main()
