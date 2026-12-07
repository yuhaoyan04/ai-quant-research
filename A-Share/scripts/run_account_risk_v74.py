"""Research-only entry; completed releases verify instead of rerunning work."""
import argparse,fcntl,os,subprocess,sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24)
    p.add_argument('--phase',choices=['execution','analysis','audit','publication','seal','all'],default='all')
    args=p.parse_args();require_sealed_research_policy(yaml.safe_load((ROOT/'config/account_risk_v74.yaml').read_text()))
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(script,*extra):
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,extra)],cwd=ROOT,env=env,check=True)
    base=ROOT/'data/processed/a_share_account_risk_v74'
    if (base/'delivery_release.json').exists():run('seal_account_risk_v74.py','--verify');return
    base.mkdir(parents=True,exist_ok=True);lock=(base/'.research_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if (base/'delivery_release.json').exists():run('seal_account_risk_v74.py','--verify');return
    run('seal_forest_objective_v73.py','--verify')
    phases=['execution','analysis','publication','seal'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='execution':run('research_account_risk_v74.py','--workers',args.workers)
        elif phase in {'analysis','audit'}:
            run('analyze_account_risk_v74.py')
            if (base/'engineering_mark_precedence_attempt1').exists():
                run('compare_risk_mark_revision_v74.py')
        elif phase=='publication':run('publish_current_strategy_v74.py')
        elif phase=='seal':run('seal_account_risk_v74.py')


if __name__=='__main__':main()
