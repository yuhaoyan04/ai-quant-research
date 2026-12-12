"""Finish fixed ranking fits/replays, then screen without modifying thresholds."""
import json,subprocess,sys,time
from quant_research.ingest import ROOT


def call(script,*args):subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True)


def main():
    b=ROOT/'data/processed/a_share_ranking_loss_v98'
    while not (b/'initial_fit_acceptance.json').exists():time.sleep(10)
    processes=[]
    for mode in ['research','development']:
        log=(ROOT/f'run_logs/v98_{mode}.log').open('w');p=subprocess.Popen([sys.executable,str(ROOT/'scripts/replay_ranking_loss_v98.py'),'--mode',mode,'--workers','8'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        processes.append((p,log));print('Started ranking replay',mode,p.pid,flush=True)
    for p,log in processes:
        code=p.wait();log.close()
        if code:raise RuntimeError('Ranking physical phase requires review')
    call('replay_ranking_loss_v98.py','--screen')
    methods=json.loads((b/'screen_decision.json').read_text())['qualified_methods']
    if methods:
        call('train_ranking_loss_v98.py','--confirm','--workers','8');call('replay_ranking_loss_v98.py','--mode','research','--confirm','--workers','12')
    print('Ranking-loss research complete; confirmation methods',methods,flush=True)


if __name__=='__main__':main()
