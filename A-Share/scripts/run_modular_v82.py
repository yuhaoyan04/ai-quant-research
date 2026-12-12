"""Orchestrate the preregistered study. No phase can open reserved outcomes."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import B,save

ENV=dict(os.environ,PYTHONPATH="src:scripts",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
         PAIRED_RESEARCH_CONFIG="config/end_to_end_v60.yaml",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
LOGS={}

def launch(entry,args,name):
    path=ROOT/"run_logs"/f"v82_{name}.log";log=path.open("a");LOGS[name]=log
    process=subprocess.Popen([sys.executable,str(ROOT/"scripts"/entry),*args],cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT)
    save(B/f"process_{name}.json",dict(pid=process.pid,command=[entry,*args],log=str(path.relative_to(ROOT)),started_utc=time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime())))
    return process

def wait(process,name):
    code=process.wait();LOGS[name].close()
    require(code==0,f"Stage {name} exited {code}; retain log and repair before continuing")
    print("Completed",name,flush=True)

def run():
    require(__debug__,"Legacy physical engine requires assertions")
    B.mkdir(parents=True,exist_ok=True)
    lock=(B/".pipeline.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    if not (B/"factor_acceptance.json").exists():
        wait(launch("build_factors_v82.py",[],"factors"),"factors")
    if not (B/"industry_acceptance.json").exists():
        wait(launch("build_industry_v82.py",[],"industry"),"industry")
    # Serial registration removes races over shared selection/fit plans.
    import train_modular_v82 as train
    from quant_research.research_review import freeze_plan
    train.select_pools()
    train.register_plan()
    from recover_model_receipts_v82 import register as register_metadata
    register_metadata()
    from replay_modular_v82 import register_physical
    register_physical()
    trees=launch("train_metadata_safe_v82.py",["tree","--workers","20"],"tree")
    statistics=launch("train_modular_v82.py",["statistics","--workers","6"],"statistics")
    wait(statistics,"statistics")
    linear=launch("train_modular_v82.py",["linear","--workers","20"],"linear")
    adaptive=launch("train_modular_v82.py",["adaptive","--workers","8"],"adaptive")
    wait(linear,"linear")
    accounts_linear=launch("replay_modular_v82.py",["linear","--workers","24"],"accounts_linear")
    wait(adaptive,"adaptive")
    # Shared setup is serial; account families write disjoint folders.
    wait(accounts_linear,"accounts_linear")
    accounts_adaptive=launch("replay_modular_v82.py",["adaptive","--workers","24"],"accounts_adaptive")
    wait(trees,"tree")
    wait(accounts_adaptive,"accounts_adaptive")
    wait(launch("replay_modular_v82.py",["tree","--workers","24"],"accounts_tree"),"accounts_tree")
    print("All model and physical stages complete; run independent audit and report publication.",flush=True)
def command(entry,args,name):
    wait(launch(entry,args,name),name)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','data','fit','execution','analysis','audit','verify'],default='all')
    phase=p.parse_args().phase
    release=B/'delivery_release.json'
    if release.exists():
        from quant_research.strict_integrity import verify_release
        print(json.dumps(verify_release(ROOT,release,check_live=True)));return
    require(phase!='verify','Local research release is not sealed or is absent')
    require(__debug__,'Unsealed legacy execution requires assertions')
    if phase=='all':run()
    elif phase=='data':
        for entry,name in [('build_factors_v82.py','factor'),('build_industry_v82.py','industry'),('integrate_daily_v82.py','daily')]:
            if not (B/(name+'_acceptance.json')).exists():command(entry,[],name)
        return
    elif phase=='fit':
        for stage,workers in [('statistics',6),('linear',20),('adaptive',8),('tree',20)]:
            if stage=='tree':
                from recover_model_receipts_v82 import register as register_metadata
                register_metadata()
            command('train_metadata_safe_v82.py' if stage=='tree' else 'train_modular_v82.py',[stage,'--workers',str(workers)],stage)
        return
    elif phase=='execution':
        command('replay_modular_v82.py',['all','--workers','24'],'accounts_all');return
    if phase in ['all','audit']:
        for stage in ['models','accounts']:
            command('audit_modular_v82.py',[stage,'--workers','12'],'audit_'+stage)
        if phase=='audit':return
    command('integrate_daily_v82.py',[],'daily')
    command('diagnose_factors_v82.py',[],'factor_deciles')
    command('analyze_modular_v82.py',[],'analysis')
    command('select_strict_medians_v82.py',[],'selection_consistency')
    command('resolve_protocols_v82.py',[],'effective_protocols')
    command('fetch_total_return_v82.py',[],'total_return')
    command('attribute_performance_v82.py',[],'attribution')
    command('stress_execution_v82.py',[],'execution_stress')
    command('publish_modular_v82.py',[],'publication')
    if phase=='all':
        with (B/'tests.log').open('w') as log:
            subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
        command('seal_modular_v82.py',[],'seal')

if __name__=="__main__":main()
