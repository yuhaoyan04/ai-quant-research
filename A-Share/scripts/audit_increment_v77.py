"""Fixed existing model/prior control; descriptive, not a new validation claim."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.account_audit_v77 import metrics
from audit_remaining_v77 import B,save


def interval(a,b):
    rng=np.random.default_rng(42);n=len(a);means=[];sharpe=[]
    for _ in range(2000):
        starts=rng.integers(n,size=(n+19)//20);ix=((starts[:,None]+np.arange(20))%n).ravel()[:n];x=a[ix];y=b[ix]
        means.append(float((x-y).mean()));sharpe.append(float(np.sqrt(252)*(x.mean()/x.std(ddof=1)-y.mean()/y.std(ddof=1))))
    return dict(daily_difference_block95=np.quantile(means,[.025,.975]).tolist(),sharpe_difference_block95=np.quantile(sharpe,[.025,.975]).tolist())


def main():
    require(not (B/'delivery_release.json').exists(),'Increment audit sealed')
    p=Path(json.loads((ROOT/'data/processed/a_share_long_signal_v70/active_snapshot.json').read_text())['path']);rows=[];references={}
    plan=dict(source_sha256=sha256(__file__),snapshot=p.name,variants=['control','prior_only','model_only'],labels=['close5d','open5d'],folds=list(range(2020,2025)),block=20,draws=2000,seed=42,new_accounts=False,postselection_descriptive_only=True)
    save(B/'increment_plan.json',plan)
    folders={}
    for f in (p/'accounts').glob('*/receipt.json'):
        r=json.loads(f.read_text());s=r['spec']
        if s['variant'] in plan['variants']:folders[s['label'],s['cut'],s['variant']]=(f,r)
    for label in plan['labels']:
        for year in plan['folds']:
            data={};stats={}
            for variant in plan['variants']:
                receipt,r=folders[label,f'{year}-01-01',variant];n=pd.read_parquet(receipt.parent/'nav.parquet');require(str(n.trade_date.max())<'2025-01-01','Reserved outcomes forbidden')
                stat=metrics(n.nav,n.trade_date);require(abs(stat['sharpe']-r['result']['sharpe'])<1e-10,'Increment account metric mismatch');data[variant]=n;stats[variant]=stat
                for f in [receipt,receipt.parent/'nav.parquet']:references[str(f.relative_to(ROOT))]=sha256(f)
            require(data['control'].trade_date.equals(data['prior_only'].trade_date),'Unpaired control dates')
            row=dict(label=label,cut=f'{year}-01-01',control_sharpe=stats['control']['sharpe'],prior_sharpe=stats['prior_only']['sharpe'],model_only_sharpe=stats['model_only']['sharpe'],paired_sharpe_delta=stats['control']['sharpe']-stats['prior_only']['sharpe'])
            if year==2020:row.update(interval(data['control']['return'].to_numpy(),data['prior_only']['return'].to_numpy()))
            rows.append(row)
    summary=[]
    for label in plan['labels']:
        values=np.array([r['paired_sharpe_delta'] for r in rows if r['label']==label]);summary.append(dict(label=label,paired_median=float(np.median(values)),paired_min=float(values.min()),paired_max=float(values.max()),wins=int((values>0).sum())))
    save(B/'increment_acceptance.json',dict(status='PASS_DESCRIPTIVE_NOT_ALPHA_CERTIFICATION',pairs=rows,summary=summary,references=references,
        incremental_alpha_proved=False,independent_test=False,multiple_testing_adjusted=False,overlapping_folds=True,selected_strategy_changed=False,new_holdout_evaluations=0))
    print('Existing model/prior increment audit',summary,flush=True)


if __name__=='__main__':main()
