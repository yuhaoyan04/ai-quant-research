"""Same candidate-domain hypothesis for Ridge197; equal-date sufficient statistics.

Pre-2020 factor pruning and lambda=.01 are reused. No factor, Y or parameter
selection uses 2025-26 outcomes. Ten old full-market forecasts are exact copies.
"""
import json,shutil,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd,joblib
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.close1d_baselines import daily_slices
from quant_research.model_audit_v76 import training_rows,linear_certificate
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_conditional_ridge_v92';D=ROOT/'data/processed/a_share_conditional_domain_v91'
P=ROOT/'data/processed/a_share_research_v81';F=ROOT/'data/processed/a_share_research_v82';S=ROOT/'data/processed/a_share_final_evaluation_v88'


def one(label):
    keys=pd.read_parquet(P/'inputs/keys.parquet');dates=keys.trade_date.to_numpy('datetime64[ns]');known=keys.known5.to_numpy('datetime64[ns]')
    selected=json.loads((F/'selections.json').read_text())['pools']['prune90'];names=json.loads((F/'inputs/manifest.json').read_text())['factor_columns'];columns=np.array([names.index(n) for n in selected])
    require(len(columns)==197,'Unexpected fixed linear feature pool')
    X=np.load(F/'inputs/rank.npy',mmap_mode='r');future=np.load(S/'inputs/rank.npy',mmap_mode='r');Y=np.load(P/f'inputs/{label}.npy',mmap_mode='r')
    domain=np.load(D/'research_domain.npy',mmap_mode='r');cuts=np.array([f'{y}-01-01' for y in range(2020,2026)],dtype='datetime64[ns]')
    k=len(columns)+1;grams=np.zeros((2,6,k,k));rhs=np.zeros((2,6,k));ndays=np.zeros((2,6),int);nrows=np.zeros((2,6),int)
    for j,sl in enumerate(daily_slices(dates)):
        valid=np.isfinite(Y[sl,0])&~np.isnat(known[sl]);kn=known[sl][valid]
        if not len(kn):continue
        require(len(np.unique(kn))==1,'Mixed label maturity inside one signal date')
        bin=int(np.searchsorted(cuts,kn[0],side='right'))
        if bin>=6:continue
        require(dates[sl.start]<cuts[bin],'Signal after training cutoff')
        x=np.column_stack([np.ones(sl.stop-sl.start),X[sl][:,columns].astype(float)]);y=Y[sl,1]
        for pool,mask in enumerate([valid,valid&domain[sl]]):
            n=int(mask.sum())
            if not n:continue
            a=x[mask];grams[pool,bin]+=a.T@a/n;rhs[pool,bin]+=a.T@y[mask]/n;ndays[pool,bin]+=1;nrows[pool,bin]+=n
        if j%700==0:print('RIDGE STATISTICS',label,j,flush=True)
    np.savez(B/f'{label}_moments.npz',gram=grams,rhs=rhs,days=ndays,rows=nrows,columns=columns)
    results=[]
    for pool,name in enumerate(['full','domain']):
        for i,year in enumerate(range(2020,2026)):
            count=int(ndays[pool,:i+1].sum());g=grams[pool,:i+1].sum(0)/count;c=rhs[pool,:i+1].sum(0)/count
            penalty=np.diag(np.r_[0,np.full(len(columns),.01)]);coef=np.linalg.solve(g+penalty,c);cert=linear_certificate(g,c,coef,'ridge')
            folder=B/f'fits/{label}__{year}__{name}';folder.mkdir(parents=True,exist_ok=True)
            require(not (folder/'receipt.json').exists(),'No silent linear refitting')
            first=0 if year==2025 else int(np.searchsorted(dates,np.datetime64(f'{year}-01-01')));last=len(future) if year==2025 else len(dates)
            copied=False;error=None
            if name=='full' and year<2025:
                old=F/f'fits/{label}__{year}__prune90__ridge__rank__median__pool';oldmodel=joblib.load(old/'model.joblib');error=float(np.max(abs(coef-oldmodel['coefficients'])))
                require(error<1e-10,'Independent full-market Ridge did not match predecessor')
                for file in ['prediction.npy','model.joblib']:shutil.copyfile(old/file,folder/file)
                copied=True
            else:
                joblib.dump(dict(coefficients=coef,columns=columns),folder/'model.joblib');x=future if year==2025 else X[first:]
                pred=np.empty(len(x),dtype='float64')
                for start in range(0,len(x),100000):pred[start:start+100000]=np.asarray(x[start:start+100000][:,columns],float)@coef[1:]+coef[0]
                require(np.isfinite(pred).all(),'Invalid linear forecast');np.save(folder/'prediction.npy',pred)
            ix=training_rows(dates,known,Y[:,0],'2010-01-01',f'{year}-01-01')
            if pool:ix=ix[domain[ix]]
            require(len(ix)==nrows[pool,:i+1].sum(),'Sufficient-statistic training count mismatch')
            r=dict(label=label,cut=year,pool=name,first=first,last=last,model='ridge',features=197,columns=columns.tolist(),
                x='rank',target='median',ridge_lambda=.01,intercept_penalized=False,equal_date_weights=True,
                train_rows=len(ix),last_known=str(known[ix].max()),last_signal=str(dates[ix].max()),certificate=cert,
                copied_reference=copied,independent_coefficient_error=error,post2025_labels_used=False,
                plan_sha256=sha256(B/'plan.json'),source_sha256=sha256(__file__),
                files={p.name:sha256(p) for p in folder.iterdir() if p.name!='receipt.json'})
            freeze_plan(folder/'receipt.json',r);results.append(r)
    print('RIDGE FAMILY COMPLETE',label,flush=True);return results


def main():
    B.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),P/'inputs/keys.parquet',P/'inputs/close5d.npy',P/'inputs/open5d.npy',F/'inputs/rank.npy',S/'inputs/rank.npy',
        F/'inputs/manifest.json',F/'selections.json',D/'research_domain.npy',D/'development_domain.npy',D/'plan.json']
    freeze_plan(B/'plan.json',dict(inputs={str(p.relative_to(ROOT)):sha256(p) for p in files},
        model='Ridge197, lambda=.01, same global RankX/medianY and date-normalized loss; intercept unpenalized.',
        new_fits=14,exact_old_forecast_reuses=10,cutoffs=list(range(2020,2026)),labels=['close5d','open5d'],
        planned_policies=['control','pool_reference_global_rank','pool_retrained_m10_diagonal','pool_retrained_m20_diagonal'],
        planned_accounts=48,observed_development=True,independent_holdout=False,post2025_labels_fit=False,
        hypothesis='Whether conditional-domain improvement transfers from nonlinear CatBoost to a regularized linear model.'))
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('fork')) as pool:
        for f in as_completed([pool.submit(one,l) for l in ['close5d','open5d']]):rows.extend(f.result())
    save(B/'fit_acceptance.json',dict(status='PASS',models=rows,new_fits=14,exact_reference_reuses=10))


if __name__=='__main__':main()
