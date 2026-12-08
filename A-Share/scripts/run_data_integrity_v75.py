"""Canonical data-audit entry; no fit, model selection or return backtest phases."""
import argparse,fcntl,json,os,subprocess,sys
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.strict_integrity import require,verify_release

BASE=ROOT/'data/processed/a_share_data_integrity_v75'


def verify():
    return verify_release(ROOT,BASE/'delivery_release.json',check_live=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24)
    p.add_argument('--phase',choices=['integrity','data','contracts','audit','analysis','publication','seal','verify','all'],default='audit')
    args=p.parse_args();cfg=yaml.safe_load((ROOT/'config/data_integrity_v75.yaml').read_text());require_sealed_research_policy(cfg)
    require(not any(cfg[k] for k in ['model_fitting_enabled','performance_evaluation_enabled','strategy_changes_enabled']),'Audit may not enable model/strategy work')
    if (BASE/'delivery_release.json').exists():print(json.dumps(verify()));return
    require(args.phase!='verify','No completed data-audit release; run --phase audit')
    BASE.mkdir(parents=True,exist_ok=True);lock=(BASE/'.audit_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if (BASE/'delivery_release.json').exists():print(json.dumps(verify()));return
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(name,*extra):subprocess.run([sys.executable,str(ROOT/'scripts'/name),*map(str,extra)],cwd=ROOT,env=env,check=True)
    phases=['integrity','data','contracts','tests','publication','seal'] if args.phase in ['audit','all'] else [args.phase]
    for phase in phases:
        if phase=='integrity':
            result=verify_release(ROOT,ROOT/cfg['parent_delivery'])
            (BASE/'parent_integrity.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
        elif phase=='data':
            run('audit_source_conventions_v75.py')
            if not (BASE/'daily_matrix_acceptance.json').exists():run('audit_data_foundation_v75.py','--workers',min(args.workers,8))
            if not (BASE/'minute_acceptance.json').exists():run('audit_minute_sources_v75.py','--workers',args.workers)
            if not (BASE/'active_minute_unit_acceptance.json').exists():run('audit_active_minute_units_v75.py','--workers',args.workers)
            run('audit_data_contracts_v75.py')
        elif phase=='contracts':run('audit_data_contracts_v75.py')
        elif phase=='tests':run('record_data_audit_tests_v75.py')
        elif phase in ['analysis','publication']:run('publish_data_audit_v75.py')
        elif phase=='seal':run('seal_data_audit_v75.py')


if __name__=='__main__':main()
