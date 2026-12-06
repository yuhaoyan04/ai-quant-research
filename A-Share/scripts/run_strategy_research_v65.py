"""Active research entry; sealed versions are verified without overwriting them."""
import argparse,os,subprocess,sys,json
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('data','prepare','fit','execution','audit','analysis','all'),default='all');p.add_argument('--workers',type=int,default=48);a=p.parse_args()
    require_sealed_research_policy(yaml.safe_load((ROOT/'config/end_to_end_v60.yaml').read_text()))
    env={**os.environ,'PYTHONPATH':'src:scripts','PAIRED_RESEARCH_CONFIG':'config/end_to_end_v60.yaml'}
    def run(name,*args):subprocess.run([sys.executable,str(ROOT/'scripts'/name),*map(str,args)],cwd=ROOT,env=env,check=True)
    release=ROOT/'data/processed/a_share_strategy_v65/delivery_release.json'
    if release.exists():
        # Verification covers all published stages; never silently rerun an
        # older report publisher or mutate a completed research snapshot.
        run('seal_strategy_v65.py','--verify');return
    phases=('data','prepare','fit','execution','audit','analysis') if a.phase=='all' else (a.phase,)
    for phase in phases:
        if phase in {'data','prepare','fit'}:run('run_final_research_v60.py','--phase',phase,'--workers',a.workers)
        elif phase=='execution':
            run('collect_share_exchange_v63.py')
            if not (ROOT/'data/processed/a_share_borrow_market_v63/release.json').exists():
                run('collect_borrow_market_v63.py');run('audit_borrow_market_v63.py')
            run('run_strategy_study_v63.py','--matrix','all','--workers',a.workers)
            run('run_strategy_study_v64.py','--matrix','all','--workers',a.workers)
            run('run_strategy_study_v65.py','--matrix','all','--workers',a.workers)
        elif phase=='audit':
            for v in (63,64,65):
                run(f'analyze_strategy_v{v}.py')
                snapshot=json.loads((ROOT/f'data/processed/a_share_strategy_v{v}/active_snapshot.json').read_text())['path']
                run('audit_stale_inventories_v61.py',snapshot)
        elif phase=='analysis':
            run('publish_strategy_v65.py')
            subprocess.run(['node',str(ROOT/'scripts/render_strategy_report_v65.js'),os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
            run('seal_strategy_v65.py')


if __name__=='__main__':main()
