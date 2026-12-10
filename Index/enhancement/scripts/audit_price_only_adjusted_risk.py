"""Compare fresh and archived risk on identical, fixed historical active books."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from index_paths import ENHANCEMENT as PROJECT
from index_build.sources import digest
from build_price_only_adjusted_risk import load_risk_contexts, PANEL
from study_retrospective_enhancement import dated_risk
from export_factor_covariance import loadings


def audit(fresh,output):
    if output.exists():raise ValueError('Immutable audit output already exists')
    output.mkdir(parents=True)
    ctx=load_risk_contexts(fresh);days=sorted(ctx)
    calendar=pd.Index(pd.read_csv(PROJECT/'data/inception/20261125/calendar.csv',dtype=str).trade_date)
    names,old,cov,old_dates=dated_risk(days,calendar)
    target_path=PROJECT/'data/csi1000-adjusted-weekly-20261210-v3/targets.parquet'
    raw=pd.read_parquet(target_path,filters=[('strategy','in',['passive_weekly','blend_optimized'])])
    targets={(d,s):g.set_index('security_id').target_weight for (d,s),g in raw.groupby(['trade_date','strategy'])}
    parts=[]
    for y in range(2020,2025):
        p=pd.read_parquet(PANEL/f'year={y}/data.parquet',columns=['trade_date','security_id','reference_proxy_return'])
        p.trade_date=p.trade_date.astype(str);parts.append(p)
    returns=pd.concat(parts).pivot(index='trade_date',columns='security_id',values='reference_proxy_return').sort_index()
    observations=[];excluded=[]
    for day in days:
        future=calendar[calendar.get_loc(day):calendar.get_loc(day)+20]
        if len(future)!=20 or future[-1]>'2024-12-31':
            excluded.append(dict(trade_date=day,reason='incomplete_20_session_pre2025_window'));continue
        b=targets[(day,'passive_weekly')];w=targets[(day,'blend_optimized')]
        ids=b.index.union(w.index)
        weights={'active':w.reindex(ids,fill_value=0)-b.reindex(ids,fill_value=0),'passive':b.reindex(ids,fill_value=0)}
        new=ctx[day];pos=new['ids'].get_indexer(ids)
        if (pos<0).any():raise ValueError('Fresh risk misses fixed stock')
        old_rows=old[day].set_index('security_id',verify_integrity=True).reindex(ids)
        if old_rows.specific_variance_daily.isna().any():raise ValueError('Old risk misses identical stock')
        if not np.allclose(new['beta_style'][pos],old_rows.beta.to_numpy(),atol=1e-12,rtol=0):raise ValueError('Fresh primary constraint beta differs from archived units')
        eigen,vector=np.linalg.eigh(cov[day]);oldroot=(np.sqrt(eigen.clip(0))[:,None]*vector.T)@loadings(old_rows,names).T
        matrix=returns.reindex(index=future,columns=ids).to_numpy()
        for label,weights_ in weights.items():
            a=weights_.to_numpy();needed=np.abs(a)>1e-12
            if not needed.any():excluded.append(dict(trade_date=day,book=label,reason='zero_book'));continue
            if not np.isfinite(matrix[:,needed]).all():
                excluded.append(dict(trade_date=day,book=label,reason='missing_forward_proxy_return'));continue
            actual=float(np.var(matrix[:,needed]@a[needed],ddof=1))
            if actual<=0:excluded.append(dict(trade_date=day,book=label,reason='zero_realized_variance'));continue
            forecasts={'old':float(np.square(oldroot@a).sum()+old_rows.specific_variance_daily.to_numpy()@a**2),
                       'fresh':float(np.square(new['root'][:,pos]@a).sum()+new['d'][pos]@a**2)}
            for model,forecast in forecasts.items():
                ratio=actual/forecast
                observations.append(dict(trade_date=day,label_end=future[-1],book=label,model=model,forecast_variance=forecast,realized_variance=actual,qlike=ratio-np.log(ratio)-1,forecast_to_realized=forecast/actual))
    f=pd.DataFrame(observations);f['year']=f.trade_date.str[:4]
    summary=f.groupby(['book','model']).agg(windows=('trade_date','size'),mean_qlike=('qlike','mean'),forecast_sum=('forecast_variance','sum'),realized_sum=('realized_variance','sum')).reset_index()
    summary['forecast_to_realized']=summary.forecast_sum/summary.realized_sum
    annual=f.groupby(['year','book','model']).agg(windows=('trade_date','size'),mean_qlike=('qlike','mean'),forecast_sum=('forecast_variance','sum'),realized_sum=('realized_variance','sum')).reset_index()
    annual['forecast_to_realized']=annual.forecast_sum/annual.realized_sum
    f.to_csv(output/'paired_forecasts.csv',index=False);summary.to_csv(output/'summary.csv',index=False);annual.to_csv(output/'annual_calibration.csv',index=False);pd.DataFrame(excluded).to_csv(output/'excluded_windows.csv',index=False)
    audit=[]
    for day,c in ctx.items():
        assert c['signal_date']<c['risk_date']<day
        assert np.isfinite(c['root']).all() and np.isfinite(c['d']).all() and (c['d']>0).all()
        assert c['ids'].is_unique and np.isfinite(c['beta_style']).all()
        assert np.allclose(c['h'].sum(axis=1),1)
        audit.append(dict(trade_date=day,securities=len(c['ids']),uncertain=int(c['stale'].sum()),beta_style_stale=int(c['beta_style_stale'].sum()),min_factor_eigenvalue=float(np.linalg.eigvalsh(c['factor_covariance']).min())))
    pd.DataFrame(audit).to_csv(output/'interface_validation.csv',index=False)
    figure=Figure(figsize=(11,7),layout='constrained');FigureCanvasAgg(figure);axes=figure.subplots(2,2)
    for row,book in enumerate(['active','passive']):
        for model,offset,color in [('old',-.16,'#c47b31'),('fresh',.16,'#167c80')]:
            part=annual.loc[annual.book.eq(book)&annual.model.eq(model)].sort_values('year')
            x=np.arange(len(part))
            axes[row,0].bar(x+offset,part.forecast_to_realized,width=.3,label=model,color=color)
            axes[row,1].plot(part.year,part.mean_qlike,marker='o',label=model,color=color)
            axes[row,0].set_xticks(x,part.year)
        axes[row,0].axhline(1,color='black',lw=.8);axes[row,0].set_ylabel(f'{book}: forecast / realized variance')
        axes[row,1].set_ylabel(f'{book}: mean QLIKE loss')
        for ax in axes[row]:ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    figure.savefig(output/'risk_calibration.png',dpi=150)
    receipt=dict(scope='fixed_book_forward_risk_calibration',holdout_accessed=False,formal_trading_admission=False,weights_changed_between_models=False,parameters_selected_from_forward_labels=False,overlapping_windows=True,horizon=20,last_label_end=f.label_end.max(),fixed_active_book='previously constructed blend_optimized minus matched passive; fixed before fresh forecasts evaluated',old_risk='archived EWMA120 F/D',fresh_risk='rebuilt adjusted-proxy risk, 252day LedoitWolf F and residual-shrunk D',
      source_sha256={str(p):digest(p) for p in [Path(__file__),fresh/'risk_contexts.pkl',target_path]},files_sha256={p.name:digest(p) for p in output.glob('*') if p.is_file()})
    (output/'manifest.json').write_text(json.dumps(receipt,indent=2)+'\n');print(summary.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fresh',type=Path,default=PROJECT/'data/fresh-adjusted-risk-20261210-v5');p.add_argument('--output',type=Path,default=PROJECT/'analysis/price-only-adjusted-risk-calibration-20261210-v1');a=p.parse_args();audit(a.fresh,a.output)
