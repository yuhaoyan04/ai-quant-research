"""Safe entry: verify completed releases, otherwise execute the declared study."""
import argparse
import os
import subprocess
import sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--phase', choices=['execution','analysis','audit','publication','seal','all'], default='all')
    args = parser.parse_args()
    require_sealed_research_policy(yaml.safe_load((ROOT/'config/long_only_iteration_v68.yaml').read_text()))
    env = dict(os.environ, PYTHONPATH='src:scripts', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    def run(script, *extra):
        subprocess.run([sys.executable, str(ROOT/'scripts'/script), *map(str,extra)], cwd=ROOT, env=env, check=True)
    if (ROOT/'data/processed/a_share_long_only_v68/delivery_release.json').exists():
        run('seal_long_only_v68.py','--verify')
        return
    phases=['execution','analysis','publication','seal'] if args.phase=='all' else [args.phase]
    for phase in phases:
        if phase=='execution': run('research_long_only_v68.py','--workers',args.workers)
        elif phase in {'analysis','audit'}: run('analyze_long_only_v68.py')
        elif phase=='publication':
            run('publish_long_only_v68.py')
            modules=os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')
            subprocess.run(['node', str(ROOT/'scripts/render_long_only_v68.js'), modules], cwd=ROOT, check=True)
        elif phase=='seal': run('seal_long_only_v68.py')


if __name__=='__main__': main()
