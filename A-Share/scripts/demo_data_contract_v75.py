"""Portable synthetic Data60 numerical-contract demo; no live data or fitting."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.factor_formula_audit import reconstruct
from quant_research.execution_timeline import scheduled_returns
from quant_research.close1d_preprocessing import impute_screened_day,transform_day
from quant_research.data_audit_v75 import compare,imputed_transforms,calendar_return
from quant_research.strict_integrity import require,sha256


def run(output,*,corrupt_label=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    days=pd.bdate_range('2018-01-02',periods=300);frames=[]
    for code,phase in [('sz.000001',0.),('sh.600000',.7)]:
        previous=10.;scale=0.;rows=[]
        for i,day in enumerate(days):
            cash=.2 if i==160 else 0.;bonus=.5 if i==220 else 0.
            reference=(previous-cash)/(1+bonus);scale-=np.log(reference/previous)
            close=reference*(1+.002*np.sin(i*.17+phase));opening=reference*(1+.001*np.cos(i*.13+phase))
            rows.append(dict(security_id=code,instrument_id=code,trade_date=day,session_id=i,
                qfq_segment_start_session=0,qfq_log_scale=scale,open=opening,close=close,
                high=max(opening,close)*1.002,low=min(opening,close)*.998,pre_close=reference,
                volume=100000.+i*100,amount=(100000.+i*100)*close,turnover_ratio=.01,
                float_shares_est=(100000.+i*100)/.01,pe_ttm=10.+i*.01,pb_mrq=1.5,
                ps_ttm=2.,pcf_ncf_ttm=8.,observed_trade=True))
            previous=close
        frames.append(pd.DataFrame(rows))
    raw=pd.concat(frames,ignore_index=True);path=output/'synthetic_daily.parquet';raw.to_parquet(path,index=False)
    factors=reconstruct(raw,np.sin(np.arange(300)*.11)*.003);require(len(factors)==61,'Synthetic factor coverage')
    ep=raw[['security_id','trade_date','observed_trade']].copy();scale=np.exp(raw.qfq_log_scale.to_numpy())
    ep['open']=raw.open*scale;ep['close']=raw.close*scale;ep['vwap']=(raw.open+raw.close)/2*scale
    ep['official_close']=ep['close'];ep['segment']=0.
    labels=scheduled_returns(ep,days)
    code=pd.Categorical(raw.security_id,categories=sorted(raw.security_id.unique())).codes.astype('int64')
    numeric=code*len(days)+raw.session_id.to_numpy();order=np.argsort(numeric);sortedkeys=numeric[order]
    if corrupt_label:labels.loc[10,'close5d']+=.01
    for h in [1,5]:
        for name in ['open','close','vwap']:
            expected=calendar_return(sortedkeys,numeric,raw.session_id.to_numpy(),len(days),h,
                ep[name].to_numpy()[order],ep.segment.to_numpy()[order],ep.observed_trade.to_numpy()[order],raw.observed_trade.to_numpy())
            compare(labels[f'{name}{h}d'],expected,f'synthetic {name}{h}d',atol=1e-12)
    names=sorted(factors);values=np.column_stack([factors[n] for n in names]);rank=np.empty_like(values)
    for i in range(300):
        ix=np.flatnonzero(raw.session_id.to_numpy()==i);old=values[ix].copy();impute_screened_day(old);r,z=transform_day(old)
        independent,ir,iz,_=imputed_transforms(values[ix]);compare(old,independent,'synthetic fill');compare(r,ir,'synthetic rank')
        compare(z,iz,'synthetic z',atol=1e-9);rank[ix]=r
    np.save(output/'rank.npy',rank.astype('float32'));labels.to_parquet(output/'labels.parquet',index=False)
    receipt=dict(status='PASS_SYNTHETIC_DATA_CONTRACT_ONLY',synthetic=True,securities=2,rows=len(raw),factors=61,labels=6,
        data_file_sha256=sha256(path),new_model_fits=0,new_backtests=0,public_market_data_used=False)
    (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt));return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--corrupt-label',action='store_true')
    args=p.parse_args();run(args.output,corrupt_label=args.corrupt_label)
