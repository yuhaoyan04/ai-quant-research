"""Canonical final evaluation: one fixed historical replay, then verification only."""
import argparse,fcntl,json,os,subprocess,sys
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,verify_release
from final_replay_v78 import B,CONFIG
from quant_research.holdout_authorization import evaluation_scope


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['audit','analysis','execution','all','verify'],default='audit');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    evaluation_scope(CONFIG,'2025-01-02','2026-11-25')
    if (B/'delivery_release.json').exists():print(json.dumps(verify_release(ROOT,B/'delivery_release.json',check_live=True)));return
    require(a.phase!='verify','Final replay not sealed');require(__debug__,'Unsealed legacy execution needs assertions enabled')
    B.mkdir(parents=True,exist_ok=True);lock=(B/'.writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if (B/'delivery_release.json').exists():print(json.dumps(verify_release(ROOT,B/'delivery_release.json',check_live=True)));return
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    def run(name,*args):subprocess.run([sys.executable,str(ROOT/'scripts'/name),*map(str,args)],cwd=ROOT,env=env,check=True)
    if a.phase in ['execution','all']:
        run('final_replay_v78.py','--phase','freeze');run('audit_final_models_v78.py');run('final_replay_v78.py','--phase','predictions');run('final_replay_v78.py','--phase','replay','--workers',a.workers)
        run('replay_dated_rules_v78.py')
    if a.phase in ['audit','execution','all']:run('audit_final_replay_v78.py')
    run('analyze_final_replay_v78.py');run('publish_final_replay_v78.py');run('record_final_replay_tests_v78.py');run('record_public_final_replay_tests_v78.py');run('seal_final_replay_v78.py')


if __name__=='__main__':main()
