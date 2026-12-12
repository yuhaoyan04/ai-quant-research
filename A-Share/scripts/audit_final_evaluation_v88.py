"""Independent raw holder/cash audit plus the frozen optimizer/forecast clocks."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.strict_integrity import require,sha256,verify_files
from quant_research.account_audit_v77 import reconcile,metrics
from audit_remaining_v77 import readflows
from build_factors_v82 import save
from quant_research.ingest import ROOT

B=ROOT/'data/processed/a_share_final_evaluation_v88'


def audit(spec,folder):
    import audit_holdout_accounting_v66 as independent
    f=pd.read_parquet(B/'market.parquet',columns=['trade_date','security_id','close','qfq_status'],filters=[('clock','=','close')])
    independent.RAW={(pd.Timestamp(r.trade_date).date(),r.security_id):(r.close,r.qfq_status) for r in f.itertuples()}
    base=independent.audit(folder)
    receipt=json.loads((folder/'receipt.json').read_text());require(receipt['spec']==spec,'Account changed its recipe')
    verify_files(folder,receipt['files'])
    frames={n:pd.read_parquet(folder/f'{n}.parquet') for n in ['nav','positions','fills','claims','sleeves']}
    errors=reconcile(frames['nav'],frames['positions'],frames['fills'],frames['claims'],readflows(folder),frames['sleeves'])
    nav=frames['nav'];require(nav.short_weight.eq(0).all() and nav.borrow_fee.eq(0).all(),'Unregistered short or borrowing')
    require(str(nav.trade_date.min())=='2025-01-02' and str(nav.trade_date.max())=='2026-11-25' and len(nav)==459,'Incomplete fixed period')
    stat=metrics(nav.nav,nav.trade_date)
    for k,v in stat.items():require((v is None and receipt['result'][k] is None) or abs(v-receipt['result'][k])<2e-9,'Metric mismatch '+k)
    d=pd.read_parquet(folder/'portfolio_diagnostics.parquet');require(len(d)==458 and (d.feature_date<d.execution_date).all(),'Invalid optimizer clock')
    require(abs(d.sum_weight-1).max()<1e-8 and d.max_weight.le(.030001).all(),'Target weight budget/cap violated')
    require(d.kkt_free_max_error.le(1e-7).all() and (d.portfolio_beta<=d.enforced_beta_cap+1e-7).all(),'QP audit failed')
    result=dict(status='PASS',id=spec['id'],label=spec['label'],result=receipt['result'],
        source_sha256=sha256(__file__),raw_holder_audit_source_sha256=sha256(independent.__file__),
        receipt_sha256=sha256(folder/'receipt.json'),ledger_max_error=max(errors.values()),optimizer_rows=len(d),
        historical_data_limitations_retained=True,holdout_accessed=True)
    save(folder/'final_independent_audit.json',result);print('Final account independently accepted',spec['label'],flush=True);return result


def predictions_audit():
    import joblib
    from quant_research.holdout_authorization import evaluation_scope,validate_frozen_forecast
    x=np.load(B/'inputs/rank.npy',mmap_mode='r');keys=pd.read_parquet(B/'inputs/keys.parquet');rows=[]
    scope=evaluation_scope(ROOT/'config/final_evaluation_v88.yaml','2025-01-02','2026-11-25')
    for label in ['close5d','open5d']:
        r=json.loads((B/'predictions'/f'{label}.json').read_text());validate_frozen_forecast(keys.trade_date,r,scope)
        p=np.load(B/'predictions'/f'{label}.npy',mmap_mode='r');model=joblib.load(B/'fits'/label/'model.joblib');error=0.
        for start in range(0,len(x),100000):
            ref=np.asarray(model.predict(x[start:start+100000]),dtype='float32');error=max(error,float(np.max(abs(ref-p[start:start+100000]),initial=0)))
        require(error==0,'Saved predictions not reproduced');rows.append(dict(label=label,rows=len(p),maximum_error=error))
    save(B/'prediction_audit_acceptance.json',dict(status='PASS',rows=rows,source_sha256=sha256(__file__),holdout_accessed=True))


if __name__=='__main__':predictions_audit()
