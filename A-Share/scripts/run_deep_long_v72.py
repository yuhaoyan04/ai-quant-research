"""Verify sealed results or extend the accepted v71 framework with impact costs."""
import argparse,fcntl,os,subprocess,sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=32)
    p.add_argument('--phase',choices=['execution','analysis','audit','publication','seal','all'],default='all');args=p.parse_args()
    require_sealed_research_policy(yaml.safe_load((ROOT/'config/liquidity_impact_v72.yaml').read_text()))
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(script,*extra):subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,extra)],cwd=ROOT,env=env,check=True)
    base=ROOT/'data/processed/a_share_liquidity_impact_v72'
    def sealed():return (base/'delivery_release.json').exists()
    if sealed():run('seal_liquidity_impact_v72.py','--verify');return
    base.mkdir(parents=True,exist_ok=True)
    lock=(base/'.research_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if sealed():run('seal_liquidity_impact_v72.py','--verify');return
    run('seal_deep_long_v71.py','--verify')
    phases=['execution','analysis','publication','seal'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='execution':run('research_liquidity_impact_v72.py','--workers',args.workers)
        elif phase in {'analysis','audit'}:run('analyze_liquidity_impact_v72.py')
        elif phase=='publication':
            run('publish_liquidity_impact_v72.py')
            subprocess.run(['node',str(ROOT/'scripts/render_liquidity_impact_v72.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
        elif phase=='seal':run('seal_liquidity_impact_v72.py')


if __name__=='__main__':main()
