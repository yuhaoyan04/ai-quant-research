"""Check the actual four frozen test-model training masks and stored weights."""
import json
import joblib,numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.model_audit_v76 import training_rows,equal_date_weights,replay_bootstrap
from final_replay_v78 import B,OLD,save


def main():
    require(not (B/'delivery_release.json').exists(),'Final models sealed')
    p=ROOT/'data/processed/a_share_end_to_end_v60/inputs';k=pd.read_parquet(p/'keys.parquet',columns=['trade_date','known5']);dates=k.trade_date.to_numpy(dtype='datetime64[ns]');known=k.known5.to_numpy(dtype='datetime64[ns]');rows=[]
    for label in ['close5d','open5d']:
        y=np.load(p/(label+'.npy'),mmap_mode='r');idx=training_rows(dates,known,y[:,0],'2010-01-01','2025-01-01');weights=equal_date_weights(dates[idx]);target=y[idx,1]
        for name in ['rf','extratrees']:
            f=OLD/'fits'/f'{label}__{name}';r=json.loads((f/'receipt.json').read_text());m=joblib.load(f/'model.joblib');require(sha256(f/'model.joblib')==r['model_sha256'],'Final model changed')
            require(len(idx)==r['training_rows']==m._n_samples,'Final model mask size mismatch');require(str(known[idx].max())==r['last_label_known'],'Final model maturity mismatch')
            require(np.allclose(weights,m._sample_weight,rtol=2e-14,atol=0),'Final model stored date weights mismatch')
            require(m._n_samples_bootstrap==max(1,int(.1*weights.sum())),'Final model sampling mismatch')
            params=m.get_params()
            for key,value in dict(n_estimators=128,max_depth=12,min_samples_leaf=256,max_features=.5,bootstrap=True,max_samples=.1,random_state=42).items():require(params[key]==r['parameters'][key]==value,'Frozen model parameter mismatch '+key)
            checks=[]
            for ti in [0,63,127]:
                t=m.estimators_[ti];v=replay_bootstrap(weights,target,t.random_state,m._n_samples_bootstrap)
                require(v['unique']==t.tree_.n_node_samples[0] and abs(v['mean']-t.tree_.value[0,0,0])<2e-12,'Final model bootstrap root mismatch');checks.append(dict(tree=ti,**v))
            rows.append(dict(label=label,model=name,train_rows=len(idx),last_label_known=r['last_label_known'],bootstrap_checks=checks))
    save(B/'model_acceptance.json',dict(status='PASS',models=4,actual_stored_weights_checked=True,training_labels_mature_before_2025=True,bootstrap_roots_replayed=12,results=rows,models_retrained=0,source_sha256=sha256(__file__)))
    print('Four final pre2025 training masks, weights and bootstrap samples PASS',flush=True)


if __name__=='__main__':main()
