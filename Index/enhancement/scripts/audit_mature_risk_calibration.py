"""Predeclared mature-label variance scaling on fixed books, without strategy changes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from index_paths import ENHANCEMENT as PROJECT
from index_build.sources import digest

SOURCE=PROJECT/'analysis/fresh-adjusted-risk-calibration-20261210-v1'
OUTPUT=PROJECT/'analysis/mature-risk-calibration-20261210-v1'
PRIOR_WINDOWS=26
MIN_WINDOWS=13
LOOKBACK_DAYS=364


def mature_scale(history,decision):
    """Use only completed labels from a trailing 52-week decision-start window."""
    decision=pd.Timestamp(decision)
    mature=history.loc[pd.to_datetime(history.label_end).lt(decision)&
        pd.to_datetime(history.trade_date).ge(decision-pd.Timedelta(days=LOOKBACK_DAYS))&
        pd.to_datetime(history.trade_date).lt(decision)]
    if mature.duplicated(['trade_date']).any():raise ValueError('Duplicate training windows in one book/model')
    n=len(mature)
    if n<MIN_WINDOWS:return 1.,n,True,None if n==0 else str(mature.label_end.max())
    raw_sum=float(mature.forecast_variance.sum());actual_sum=float(mature.realized_variance.sum())
    if raw_sum<=0 or actual_sum<=0:raise ValueError('Nonpositive matured variances')
    ratio=actual_sum/raw_sum
    scale=(PRIOR_WINDOWS+n*ratio)/(PRIOR_WINDOWS+n)
    return scale,n,False,str(mature.label_end.max())


def transform(raw):
    if raw.duplicated(['trade_date','book','model']).any():raise ValueError('Nonunique fixed-book forecast')
    rows=[]
    for (book,model),history in raw.groupby(['book','model'],sort=True):
        history=history.sort_values('trade_date')
        for row in history.itertuples(index=False):
            scale,n,warmup,last_label=mature_scale(history,row.trade_date)
            for calibration,forecast in [('raw',row.forecast_variance),('mature_calibrated',row.forecast_variance*scale)]:
                ratio=row.realized_variance/forecast
                rows.append(dict(trade_date=row.trade_date,label_end=row.label_end,book=book,model=model,calibration=calibration,
                    forecast_variance=forecast,realized_variance=row.realized_variance,qlike=ratio-np.log(ratio)-1,
                    variance_scale=scale,mature_windows=n,warmup=warmup,last_mature_label_end=last_label))
    return pd.DataFrame(rows)


def summarize(frame,keys):
    result=frame.groupby(keys).agg(windows=('trade_date','size'),mean_qlike=('qlike','mean'),forecast_sum=('forecast_variance','sum'),realized_sum=('realized_variance','sum')).reset_index()
    result['forecast_to_realized']=result.forecast_sum/result.realized_sum
    result['realized_to_forecast']=result.realized_sum/result.forecast_sum
    return result


def run(source,output):
    if output.exists():raise ValueError('Choose a new immutable diagnostic directory')
    output.mkdir(parents=True)
    # Freeze the design before inspecting any recalibrated results.
    protocol=dict(scope='mature_label_fixed_book_risk_scale_diagnostic',holdout_accessed=False,formal_trading_admission=False,
        strategy_candidate=False,changes_to_six_arm_context=False,selected_parameter_search=False,
        motivation='Previously observed underforecasting motivates an independently fixed mechanism diagnostic; this is not a new holdout or an automatic model promotion.',
        grouping='Separate fixed active/passive books and separate old/fresh models; identical current book and realized label across models',
        scale='(26 + n * sum(mature realized variance) / sum(mature raw forecast variance)) / (26+n)',
        prior_windows=PRIOR_WINDOWS,minimum_mature_windows=MIN_WINDOWS,lookback_calendar_days=LOOKBACK_DAYS,
        eligibility='label_end strictly before current decision and label start >= current decision minus 364 calendar days; only raw forecasts enter historical ratio',
        warmup='scale=1 until 13 eligible mature windows; no cap or floor',
        evaluation='Current fixed book 20-session future variance; mature-window calibration does not use current or future labels',
        overlapping_windows=True,effective_sample_warning='26-window prior is a fixed shrinkage strength, not 26 independent observations; overlapping labels are not independent',
        sources_sha256={str(p):digest(p) for p in [source/'paired_forecasts.csv',source/'manifest.json',Path(__file__)]})
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    raw=pd.read_csv(source/'paired_forecasts.csv')
    if raw.trade_date.max()>'2024-12-31' or raw.label_end.max()>'2024-12-31':raise ValueError('Research boundary crossed')
    result=transform(raw);result['year']=result.trade_date.str[:4]
    if (result.last_mature_label_end.fillna('').ge(result.trade_date)).any():raise ValueError('Future label leaked into scale')
    keys=['book','model','calibration']
    full=summarize(result,keys)
    annual=summarize(result,['year',*keys])
    mature=summarize(result.loc[~result.warmup],keys)
    warmup=summarize(result,['warmup',*keys])
    result.to_csv(output/'paired_calibrated_forecasts.csv',index=False)
    full.to_csv(output/'summary.csv',index=False);annual.to_csv(output/'annual_calibration.csv',index=False)
    mature.to_csv(output/'post_warmup_summary.csv',index=False);warmup.to_csv(output/'warmup_summary.csv',index=False)
    scales=result.loc[result.calibration.eq('mature_calibrated')].copy()
    scales.to_csv(output/'scales.csv',index=False)
    fig=Figure(figsize=(11,7),layout='constrained');FigureCanvasAgg(fig);axes=fig.subplots(2,2)
    for row,book in enumerate(['active','passive']):
        for model,color in [('old','#bc7b35'),('fresh','#157d83')]:
            g=scales.loc[scales.book.eq(book)&scales.model.eq(model)]
            axes[row,0].plot(pd.to_datetime(g.trade_date),g.variance_scale,label=model,color=color)
            for label,style in [('raw','--'),('mature_calibrated','-')]:
                a=annual.loc[annual.book.eq(book)&annual.model.eq(model)&annual.calibration.eq(label)]
                axes[row,1].plot(a.year,a.mean_qlike,label=f'{model} {label}',ls=style,color=color,marker='o')
        axes[row,0].axhline(1,lw=.7,color='black');axes[row,0].set_ylabel(f'{book}: mature variance scale')
        axes[row,1].set_ylabel(f'{book}: annual mean QLIKE')
        for ax in axes[row]:ax.legend(fontsize=8,frameon=False);ax.grid(alpha=.2)
    fig.savefig(output/'mature_calibration.png',dpi=150)
    summary=dict(protocol=protocol['scope'],holdout_accessed=False,strategy_candidate=False,automatic_promotion=False,maximum_label_end=result.label_end.max(),
        minimum_eligible_mature_windows=int(scales.mature_windows.min()),maximum_eligible_mature_windows=int(scales.mature_windows.max()),
        raw_and_calibrated_same_windows=True,summary=full.to_dict('records'),post_warmup=mature.to_dict('records'),
        first_calibrated_dates={f'{b}/{m}':g.loc[~g.warmup,'trade_date'].min() for (b,m),g in scales.groupby(['book','model'])})
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (output/'manifest.json').write_text(json.dumps(dict(scope=protocol['scope'],holdout_accessed=False,strategy_candidate=False,files_sha256={p.name:digest(p) for p in output.glob('*') if p.is_file()}),indent=2)+'\n')
    print(full.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--output',type=Path,default=OUTPUT);a=p.parse_args();run(a.source,a.output)
