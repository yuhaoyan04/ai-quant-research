"""Sealed release verification or the declared 69/70/71 research pipeline."""
import argparse,fcntl,os,subprocess,sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=32)
    p.add_argument('--fit-workers',type=int,default=10)
    p.add_argument('--phase',choices=['inventory','signal','fit','fit_audit','finance','analysis','audit','publication','seal','all'],default='all')
    args=p.parse_args()
    require_sealed_research_policy(yaml.safe_load((ROOT/'config/finance_dependence_v71.yaml').read_text()))
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(script,*extra):
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,extra)],cwd=ROOT,env=env,check=True)
    base=ROOT/'data/processed/a_share_finance_dependence_v71'
    if (base/'delivery_release.json').exists():run('seal_deep_long_v71.py','--verify');return
    base.mkdir(parents=True,exist_ok=True)
    lock=(base/'.deep_research_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    phases=['inventory','signal','fit','fit_audit','finance','analysis','publication','seal'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='inventory':run('research_actual_inventory_v69.py','--workers',args.workers)
        elif phase=='signal':run('research_long_signal_v70.py','--workers',args.workers)
        elif phase=='fit':run('fit_finance_subset_v71.py','--workers',args.fit_workers)
        elif phase=='fit_audit':run('audit_finance_fits_v71.py')
        elif phase=='finance':run('research_finance_portfolio_v71.py','--workers',args.workers)
        elif phase in {'analysis','audit'}:
            for script in ['analyze_actual_inventory_v69.py','analyze_long_signal_v70.py','analyze_finance_dependence_v71.py']:run(script)
        elif phase=='publication':
            run('publish_deep_long_v71.py')
            subprocess.run(['node',str(ROOT/'scripts/render_deep_long_v71.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
        elif phase=='seal':run('seal_deep_long_v71.py')


if __name__=='__main__':main()
