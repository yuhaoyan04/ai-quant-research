"""Comparable full-market and native-liquid conditional RankIC for all forty models."""
import json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from train_alignment_v84 import B,CONTROL,context,task_id,save


def main():
    freeze_plan(B/'diagnostic_plan.json',dict(source_sha256=sha256(__file__),plan_sha256=sha256(B/'plan.json'),
        scope='All four fixed model recipes, both labels and five cuts; identical native-liquid evaluation population.',
        excluded_from_promotion=True,holdout_accessed=False))
    c=context();out=[]
    for s in json.loads((B/'plan.json').read_text())['specs']:
        folder=CONTROL/f'fits/{s["label"]}__{s["cut"][:4]}__full__catboost__rank__median__tree' if s['variant84']=='control' else B/'fits'/task_id(dict(label=s['label'],cut=s['cut'],variant=s['variant84']))
        r=json.loads((folder/'receipt.json').read_text());v=np.load(folder/'prediction.npy',mmap_mode='r');daily=[]
        for sl in c['slices']:
            if sl.start<r['first']:continue
            y=c['y'][s['label']][sl,0];p=v[sl.start-r['first']:sl.stop-r['first']];valid=np.isfinite(y)
            liquid=valid&c['liquid'][sl]
            corr=lambda m:float(np.corrcoef(rankdata(p[m]),rankdata(y[m]))[0,1]) if m.sum()>=30 and np.ptp(p[m])>0 else np.nan
            daily.append(dict(date=str(c['dates'][sl.start])[:10],full=corr(valid),liquid=corr(liquid)))
        d=pd.DataFrame(daily);out.append(dict(variant=s['variant84'],label=s['label'],cut=s['cut'],
            full_rank_ic=float(d.full.mean()),liquid_rank_ic=float(d.liquid.mean()),liquid_ic_days=int(d.liquid.notna().sum())))
    pd.DataFrame(out).to_csv(B/'model_diagnostics.csv',index=False)
    save(B/'diagnostic_acceptance.json',dict(status='PASS',checked=len(out),source_sha256=sha256(__file__),holdout_accessed=False))


if __name__=='__main__':main()
