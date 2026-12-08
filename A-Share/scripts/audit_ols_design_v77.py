"""Direct weighted-design TSQR/SVD; no normal-equation OLS oracle or promotion."""
import json,os
os.environ['PAIRED_RESEARCH_CONFIG']='config/end_to_end_v60.yaml'
import numpy as np,pandas as pd,joblib
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from audit_remaining_v77 import B,P,save,inventory


def main():
    inventory();keys=pd.read_parquet(P/'inputs/keys.parquet',columns=['trade_date','known5']);dates=keys.trade_date.to_numpy(dtype='datetime64[ns]');known=keys.known5.to_numpy(dtype='datetime64[ns]');x=np.load(P/'inputs/rank.npy',mmap_mode='r')
    starts=np.r_[0,np.flatnonzero(dates[1:]!=dates[:-1])+1];stops=np.r_[starts[1:],len(dates)];rows=[]
    with threadpool_limits(limits=4):
        for label in ['close5d','open5d']:
            yy=np.load(P/f'inputs/{label}.npy',mmap_mode='r');r=None;processed=0
            for year in range(2020,2025):
                cut=np.datetime64(f'{year}-01-01');valid_days=[i for i in range(processed,len(starts)) if dates[starts[i]]<cut and known[starts[i]]<cut]
                # Maturity is chronological and equal for a date. Build each row
                # from sqrt(1/n_day) times [1,X,Y], without forming X'X.
                pending=[];nrows=0
                for i in valid_days:
                    a,b=starts[i],stops[i];valid=np.isfinite(yy[a:b,0]);n=int(valid.sum());processed=i+1
                    if not n:continue
                    block=np.column_stack([np.ones(n),x[a:b][valid].astype(float),yy[a:b,1][valid]])/np.sqrt(n)
                    pending.append(block);nrows+=n
                    if nrows>=32768:
                        matrix=np.vstack(([r] if r is not None else [])+pending);r=np.linalg.qr(matrix,mode='r');pending=[];nrows=0
                if pending:r=np.linalg.qr(np.vstack(([r] if r is not None else [])+pending),mode='r')
                coef=np.linalg.lstsq(r[:,:62],r[:,62],rcond=1e-10)[0]
                fid=f'{label}__ols__rank_median__2010-01-01_{year}-01-01_2025-01-01__core';old=joblib.load(P/'fits'/fid/'model.joblib')['coefficients'];receipt=json.loads((P/'fits'/fid/'receipt.json').read_text())
                first,last=receipt['first'],receipt['last'];maxerr=0.;sum2=0.;count=0;rankcorr=[]
                for a in range(first,last,65536):
                    b=min(last,a+65536);new=x[a:b]@coef[1:]+coef[0];prior=x[a:b]@old[1:]+old[0];diff=new-prior;maxerr=max(maxerr,float(np.max(abs(diff))));sum2+=float(diff@diff);count+=len(diff)
                train_old=float(np.linalg.norm(r[:,:62]@old-r[:,62])**2);train_new=float(np.linalg.norm(r[:,:62]@coef-r[:,62])**2)
                require(train_new<=train_old+1e-8,'Direct design fit increased objective')
                rows.append(dict(label=label,cut=str(cut),max_prediction_difference=maxerr,rms_prediction_difference=np.sqrt(sum2/count),direct_weighted_sse=train_new,legacy_weighted_sse=train_old,
                    design_rank=int(np.linalg.matrix_rank(r[:,:62])),design_columns=62,coefficients_interpretable=False,selected_strategy_affected=False))
                print('Direct OLS design check',label,year,maxerr,flush=True)
    save(B/'ols_design_acceptance.json',dict(status='PASS',diagnostic_solves=10,comparisons=rows,promoted=False,legacy_models_overwritten=False,source_sha256=sha256(__file__)))


if __name__=='__main__':main()
