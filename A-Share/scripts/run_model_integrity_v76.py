"""Current review entry: no market-model fitting or portfolio evaluation phase."""
import argparse,fcntl,json,os,subprocess,sys
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,verify_release,sha256
from quant_research.research_boundary import require_sealed_research_policy

BASE=ROOT/'data/processed/a_share_model_integrity_v76'


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['audit','analysis','all','verify'],default='audit');p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    cfg=yaml.safe_load((ROOT/'config/model_integrity_v76.yaml').read_text());require_sealed_research_policy(cfg)
    require(not any(cfg[k] for k in ['model_fitting_enabled','performance_evaluation_enabled','strategy_changes_enabled']),'Review may not enable strategy work')
    release=BASE/'delivery_release.json'
    if release.exists():print(json.dumps(verify_release(ROOT,release,check_live=True)));return
    require(a.phase!='verify','Model audit not sealed')
    BASE.mkdir(parents=True,exist_ok=True);lock=(BASE/'.audit_writer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    if release.exists():print(json.dumps(verify_release(ROOT,release,check_live=True)));return
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    def run(script,*extra):subprocess.run([sys.executable,str(ROOT/'scripts'/script),*map(str,extra)],cwd=ROOT,env=env,check=True)
    if a.phase in ['audit','all']:
        parent=ROOT/cfg['parent_delivery'];verified=verify_release(ROOT,parent)
        (BASE/'parent_integrity.json').write_text(json.dumps(verified,indent=2)+'\n')
        run('audit_training_v76.py','--workers',a.workers)
        run('audit_signal_mapping_v76.py')
        run('summarize_model_audit_v76.py')
        run('record_model_audit_tests_v76.py')
    run('publish_model_audit_v76.py')
    run('record_public_model_tests_v76.py')
    run('seal_model_audit_v76.py')


if __name__=='__main__':main()
