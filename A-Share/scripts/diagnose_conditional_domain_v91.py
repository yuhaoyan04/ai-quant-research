"""Compare forecasts on the same ex-ante domain, using nonoverlapping OOF years."""
import argparse,json
import numpy as np,pandas as pd
from scipy.stats import rankdata
from quant_research.ingest import ROOT
from quant_research.strict_integrity import sha256,require
from quant_research.research_review import freeze_plan
from quant_research.close1d_baselines import daily_slices
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_conditional_domain_v91';P=ROOT/'data/processed/a_share_research_v81'
F=ROOT/'data/processed/a_share_research_v82';S=ROOT/'data/processed/a_share_final_evaluation_v88'


def register():
    freeze_plan(B/'diagnostic_plan.json',dict(source_sha256=sha256(__file__),fit_plan_sha256=sha256(B/'plan.json'),
        prediction_populations='Same signal-day defensive/liquid600; no model score or future return used to choose pool.',
        historical_dates='Own-year nonoverlapping2020..2024 OOF; not overlapping static-cut test intervals.',
        development_dates='Previously observed2025..2026; no independent validation claim.',metrics='Daily Spearman mean, SD, ICIR and finiteY coverage; Y never filled.'))


def main():
    register();rows=[]
    for scope in ['research','development']:
        keys=pd.read_parquet((P if scope=='research' else S)/'inputs/keys.parquet');dates=keys.trade_date.to_numpy('datetime64[ns]')
        pool=np.load(B/f'{scope}_domain.npy',mmap_mode='r')
        if scope=='development':
            labels=pd.read_parquet(S/'labels.parquet');merged=keys[['security_id','trade_date']].merge(labels[['security_id','trade_date','close5d','open5d']],on=['security_id','trade_date'],how='left',validate='one_to_one')
        for label in ['close5d','open5d']:
            target=np.load(P/f'inputs/{label}.npy',mmap_mode='r')[:,0] if scope=='research' else merged[label].to_numpy()
            for year in (range(2020,2025) if scope=='research' else [2025]):
                d=B/f'fits/{label}__{year}';receipt=json.loads((d/'receipt.json').read_text());start=receipt['first']
                new=np.load(d/'prediction.npy',mmap_mode='r')
                if scope=='research':
                    oldpath=F/f'fits/{label}__{year}__full__catboost__rank__median__tree';oldreceipt=json.loads((oldpath/'receipt.json').read_text());old=np.load(oldpath/'prediction.npy',mmap_mode='r');require(oldreceipt['first']==start,'Key offsets differ')
                else:old=np.load(S/f'predictions/{label}.npy',mmap_mode='r')
                for sl in daily_slices(dates):
                    day=pd.Timestamp(dates[sl.start])
                    if (scope=='research' and day.year!=year) or (scope=='development' and day.year<2025):continue
                    mask=pool[sl];valid=mask&np.isfinite(target[sl]);n=int(valid.sum())
                    for name,forecast in [('original',old),('domain_retrained',new)]:
                        values=np.asarray(forecast[sl.start-start:sl.stop-start],float)
                        ic=float(np.corrcoef(rankdata(values[valid]),rankdata(target[sl][valid]))[0,1]) if n>=30 and np.ptp(values[valid])>0 and np.ptp(target[sl][valid])>0 else np.nan
                        rows.append(dict(scope=scope,year=day.year,date=str(day.date()),label=label,model=name,ic=ic,pool=int(mask.sum()),valid=n))
    f=pd.DataFrame(rows);f.to_csv(B/'domain_daily_ic.csv',index=False);summary=[]
    for (scope,label,model),g in f.groupby(['scope','label','model']):
        v=g.ic.dropna();summary.append(dict(scope=scope,label=label,model=model,mean_ic=v.mean(),sd_ic=v.std(ddof=1),icir=v.mean()/v.std(ddof=1),
            valid_days=len(v),coverage=g.valid.sum()/g.pool.sum()))
    pd.DataFrame(summary).to_csv(B/'domain_ic_summary.csv',index=False)
    save(B/'diagnostic_acceptance.json',dict(status='PASS',source_sha256=sha256(__file__),rows=len(f),same_ex_ante_pool=True,overlapping_years_not_duplicated=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register-only',action='store_true');a=p.parse_args();register() if a.register_only else main()
