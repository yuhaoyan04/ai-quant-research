"""Remaining review entry. Completed evidence is verified, never overwritten."""
import argparse,fcntl,json,os,subprocess,sys
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,verify_release
from quant_research.research_boundary import require_sealed_research_policy
from audit_remaining_v77 import B


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['audit','analysis','all','verify'],default='audit');p.add_argument('--workers',type=int,default=24);a=p.parse_args()
    cfg=yaml.safe_load((ROOT/'config/remaining_audit_v77.yaml').read_text());require_sealed_research_policy(cfg)
    require(not any(cfg[k] for k in ['model_fitting_enabled','strategy_changes_enabled','performance_evaluation_enabled']),'Review cannot enable new strategy evaluations')
    if (B/'delivery_release.json').exists():print(json.dumps(verify_release(ROOT,B/'delivery_release.json',check_live=True)));return
    require(a.phase!='verify','Remaining review not sealed');B.mkdir(parents=True,exist_ok=True);lock=(B/'.writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if (B/'delivery_release.json').exists():print(json.dumps(verify_release(ROOT,B/'delivery_release.json',check_live=True)));return
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    def run(name,*args):subprocess.run([sys.executable,str(ROOT/'scripts'/name),*map(str,args)],cwd=ROOT,env=env,check=True)
    if a.phase in ['audit','all']:
        parents={key:verify_release(ROOT,ROOT/cfg[key]) for key in ['parent_delivery','account_manifest']};(B/'parent_integrity.json').write_text(json.dumps(parents,indent=2)+'\n')
        run('audit_remaining_v77.py','--phase','accounts','--workers',a.workers);run('audit_remaining_v77.py','--phase','predictions','--workers',a.workers)
        for script in ['audit_detail_v77.py','audit_execution_v77.py','audit_fill_sources_v77.py','audit_nav_clock_v77.py','audit_ols_design_v77.py','audit_optimizer_v77.py','audit_increment_v77.py']:run(script)
    run('close_remaining_audit_v77.py');run('publish_remaining_audit_v77.py');run('record_remaining_tests_v77.py');run('record_public_remaining_tests_v77.py');run('seal_remaining_audit_v77.py')


if __name__=='__main__':main()
