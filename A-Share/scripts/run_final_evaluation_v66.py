"""Official sealed-evaluation entry. A completed evaluation only verifies."""
import argparse,subprocess,sys
from quant_research.ingest import ROOT
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    from seal_final_holdout_v66 import verify
    if (P/'delivery_release.json').exists() or a.verify:verify();return
    # Source acquisition and data preparation are archived prerequisites;
    # never silently download a new data vintage to replace this frozen test.
    for file in ['preregistration.json','final_evaluation/data_acceptance.json','final_evaluation/predictions/manifest.json']:
        if not (P/file).exists():raise FileNotFoundError('Restore frozen local prerequisites: '+file)
    for script,args in [('run_final_holdout_v66.py',['--workers',str(a.workers)]),('analyze_final_holdout_v66.py',[])]:
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True)


if __name__=='__main__':main()
