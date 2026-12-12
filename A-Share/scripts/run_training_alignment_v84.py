"""Research-only training alignment. Closed versions only verify original contracts."""
import argparse,json,os,subprocess,sys
from quant_research.strict_integrity import require,verify_release
from train_alignment_v84 import B,ROOT


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','fit','execution','analysis','audit','verify'],default='audit');a=p.parse_args()
    if (B/'delivery_release.json').exists():print(json.dumps(verify_release(ROOT,B/'delivery_release.json',check_live=True)));return
    require(a.phase!='verify' and __debug__,'Unsealed legacy research requires assertions and completed evidence')
    env=dict(os.environ,PYTHONPATH='src:scripts',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PAIRED_RESEARCH_CONFIG='config/end_to_end_v60.yaml')
    stages={'fit':['train_alignment_v84.py'],'audit':['audit_alignment_v84.py'],'execution':['replay_alignment_v84.py'],'analysis':['analyze_alignment_v84.py']}
    entries=sum(stages.values(),[]) if a.phase=='all' else stages[a.phase]
    for name in entries:subprocess.run([sys.executable,str(ROOT/'scripts'/name)],cwd=ROOT,env=env,check=True)


if __name__=='__main__':main()
