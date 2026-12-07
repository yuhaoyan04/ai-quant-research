"""Compare two covariance forecasts on identical active books and future return panels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.sources import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new diagnostic directory')
    args.output.mkdir(parents=True)
    context=pd.read_parquet(args.inputs/'contexts.parquet')
    raw=pd.read_parquet(args.inputs/'market.parquet')
    rows=raw[['trade_date','security_id','qfq_return_1d','qfq_status','trade_status']].copy()
    rows['return']=rows.qfq_return_1d.where(rows.qfq_status.eq('linked'))
    rows.loc[rows.qfq_status.eq('no_trade') & rows.trade_status.eq(0),'return']=0.
    returns=rows.pivot(index='trade_date',columns='security_id',values='return')
    days=pd.Index(pd.read_csv(args.inputs/'official.csv').trade_date)
    books=pd.read_parquet(args.study/'targets.parquet',filters=[('strategy','=','cost_reference')])
    targets={d:f.set_index('security_id') for d,f in books.groupby('trade_date')}
    records,excluded=[],[]
    for day,f in context.groupby('trade_date',sort=True):
        start=days.get_loc(day)
        forward=days[start:start+20]
        if len(forward)!=20:
            excluded.append(dict(trade_date=day,reason='incomplete_20_session_window'));continue
        ids=pd.Index(f.security_id)
        active=(targets[day].target_weight-targets[day].benchmark_weight).reindex(ids).to_numpy()
        if np.abs(active).sum()<1e-10:
            excluded.append(dict(trade_date=day,reason='zero_active_book'));continue
        needed=np.abs(active)>1e-12
        matrix=returns.reindex(index=forward,columns=ids[needed]).to_numpy()
        if not np.isfinite(matrix).all():
            excluded.append(dict(trade_date=day,reason='unverified_forward_stock_return'));continue
        realized=np.var(matrix @ active[needed],ddof=1)
        if realized<=0:continue
        for name in ['slow','regime']:
            root=f[[c for c in f if c.startswith(name+'_root_')]].to_numpy().T
            forecast=np.square(root @ active).sum()+f.specific_variance.to_numpy() @ active**2
            ratio=realized/forecast
            records.append(dict(trade_date=day,label_end=forward[-1],model=name,forecast_variance=forecast,
                                 realized_variance=realized,qlike=ratio-np.log(ratio)-1))
    result=pd.DataFrame(records)
    result['year']=result.trade_date.str[:4]
    summary=result.groupby(['year','model']).agg(windows=('trade_date','size'),mean_qlike=('qlike','mean'),
        forecast_sum=('forecast_variance','sum'),realized_sum=('realized_variance','sum')).reset_index()
    summary['forecast_to_realized']=summary.forecast_sum/summary.realized_sum
    result.to_csv(args.output/'paired_forecasts.csv',index=False)
    summary.to_csv(args.output/'yearly_risk_calibration.csv',index=False)
    pd.DataFrame(excluded).to_csv(args.output/'excluded_windows.csv',index=False)
    (args.output/'manifest.json').write_text(json.dumps(dict(scope='fixed_book_risk_diagnostic',
        formal_trading_admission=False,holdout_accessed=False,horizon_sessions=20,
        overlapping_windows=True,maximum_label_end=result.label_end.max(),
        weights_changed_between_models=False,
        inputs_sha256={str(p):digest(p) for p in [args.inputs/'manifest.json',args.study/'targets.parquet',Path(__file__)]}),indent=2)+'\n')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':main()
