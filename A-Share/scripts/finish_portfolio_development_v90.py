"""Resume dependent audits without repeating any fit or saved trade."""
import os,subprocess,sys,time,json
from quant_research.ingest import ROOT


def wait(path):
    while not path.exists():time.sleep(10)
    return json.loads(path.read_text())


def run(name,*args):
    subprocess.run([sys.executable,str(ROOT/'scripts'/name),*args],cwd=ROOT,check=True)


def main():
    a=ROOT/'data/processed/a_share_development_v89';b=ROOT/'data/processed/a_share_development_v90'
    if wait(a/'target_fit_acceptance.json')['status']!='PASS':raise ValueError('Fit not accepted')
    if not (b/'target_accounts_acceptance.json').exists():run('run_development_v90.py','--targets','--workers','8')
    wait(b/'accounts_acceptance.json');wait(b/'nested_research/acceptance.json')
    run('audit_nested_results_v90.py');run('analyze_development_v90.py')
    print('Portfolio development90 complete',flush=True)


if __name__=='__main__':main()
