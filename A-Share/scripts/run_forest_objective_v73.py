"""Safe research-only forest objective pipeline; completed releases verify only."""
import argparse,fcntl,os,subprocess,sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=32);p.add_argument('--fit-workers',type=int,default=20)
    p.add_argument('--phase',choices=['fit','fit_audit','execution','analysis','audit','publication','seal','all'],default='all');args=p.parse_args()
    require_sealed_research_policy(yaml.safe_load((ROOT/'config/forest_objective_v73.yaml').read_text()))
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(script,*extra):subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,extra)],cwd=ROOT,env=env,check=True)
    base=ROOT/'data/processed/a_share_forest_objective_v73'
    def sealed():return (base/'delivery_release.json').exists()
    if sealed():run('seal_forest_objective_v73.py','--verify');return
    base.mkdir(parents=True,exist_ok=True);lock=(base/'.research_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if sealed():run('seal_forest_objective_v73.py','--verify');return
    run('seal_liquidity_impact_v72.py','--verify')
    phases=['fit','fit_audit','execution','analysis','publication','seal'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='fit':run('fit_forest_objective_v73.py','--workers',args.fit_workers)
        elif phase=='fit_audit':run('audit_forest_objective_v73.py')
        elif phase=='execution':run('research_forest_objective_v73.py','--workers',args.workers)
        elif phase in {'analysis','audit'}:run('analyze_forest_objective_v73.py')
        elif phase=='publication':
            run('publish_forest_objective_v73.py')
            subprocess.run(['node',str(ROOT/'scripts/render_forest_objective_v73.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
        elif phase=='seal':run('seal_forest_objective_v73.py')


if __name__=='__main__':main()
