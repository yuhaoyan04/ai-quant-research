"""Render fixed, complete final-study public paths; no strategy replay or selection."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.dates as mdates

HERE=Path(__file__).resolve().parent;INDEX=HERE.parent
A=INDEX/'enhancement/analysis';STUDY=A/'csi1000-final-reserved-20261211-v1';EVAL=A/'csi1000-final-evaluation-20261211-v1'
FILES=['final_absolute_nav.png','final_relative_nav.png','final_realized_te.png','final_costs.png']

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def sources():
    stage=INDEX/'enhancement/config/final-evaluation-stage.json';seal=json.loads((EVAL/'seal.json').read_text());state=json.loads(stage.read_text())
    assert seal['research_conclusion_sealed'] and state['research_conclusion_sealed']
    assert seal['strategy_target_validated']==state['strategy_target_validated']==False
    assert seal['economic_attempts']==1 and state['economic_attempts_completed']==1
    paths=[stage,Path(__file__),EVAL/'seal.json',EVAL/'summary.json',EVAL/'metrics.csv',EVAL/'realized_risk.csv',STUDY/'daily.csv',STUDY/'quality.csv']
    return {str(p.relative_to(INDEX)):sha(p) for p in paths}


def chart_data():
    pins=sources();summary=json.loads((EVAL/'summary.json').read_text());metric=next(x for x in summary['metrics'] if x['window']=='full')
    d=pd.read_csv(STUDY/'daily.csv',dtype={'trade_date':str},float_precision='round_trip')
    q=pd.read_csv(STUDY/'quality.csv',dtype={'trade_date':str},float_precision='round_trip')
    r=pd.read_csv(EVAL/'realized_risk.csv',dtype={'trade_date':str},float_precision='round_trip')
    selected=d.loc[d.strategy.eq('hgb_mean_fast20')].set_index('trade_date');passive=d.loc[d.strategy.eq('passive_weekly')].set_index('trade_date')
    assert len(selected)==len(passive)==len(r)==459 and selected.index.equals(passive.index)
    qual=q.loc[q.strategy.eq('hgb_mean_fast20')].set_index('trade_date')
    a=selected.nav.to_numpy()/metric['start_nav_cny']*100;b=passive.nav.to_numpy()/metric['passive_start_nav_cny']*100
    assert np.isclose(a[0],100*(1+selected.net_return.iloc[0]),rtol=1e-12)
    assert not np.isclose(a[0],100.)
    def nullable(v):return None if pd.isna(v) else float(v)
    rows=[dict(trade_date='2024-12-31',strategy_nav100=100.,passive_nav100=100.,relative_percent=0.,realized_te_20=None,realized_te_252=None,strategy_fees_10kcny=0.,passive_fees_10kcny=0.,missing_weight=None,unknown_st_weight=None,outside_weight=None)]
    fa=selected.fees_cny.cumsum().to_numpy()/1e4;fb=passive.fees_cny.cumsum().to_numpy()/1e4
    for i,day in enumerate(selected.index):
        risk=r.iloc[i];assert risk.trade_date==day
        rows.append(dict(trade_date=day,strategy_nav100=float(a[i]),passive_nav100=float(b[i]),relative_percent=float((a[i]/b[i]-1)*100),
            realized_te_20=nullable(risk.realized_te_20),realized_te_252=nullable(risk.realized_te_252),strategy_fees_10kcny=float(fa[i]),passive_fees_10kcny=float(fb[i]),
            missing_weight=float(qual.loc[day,'missing_held_return_weight']),unknown_st_weight=float(qual.loc[day,'unknown_st_held_weight']),outside_weight=float(qual.loc[day,'outside_weight'])))
    assert np.isclose(rows[-1]['relative_percent']/100,metric['cumulative_relative'],rtol=1e-12)
    return rows,pins


def axes(n=1,height=4.7):
    fig=Figure(figsize=(11,height),layout='constrained');FigureCanvasAgg(fig);a=fig.subplots(n,1,sharex=True)
    return fig,np.atleast_1d(a)


def finish(fig,axs,path):
    for a in axs:
        a.grid(alpha=.2);a.legend(frameon=False);a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]));a.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.savefig(HERE/path,dpi=160)


def build():
    rows,pins=chart_data();x=pd.to_datetime([r['trade_date'] for r in rows])
    def col(k,scale=1):return np.array([np.nan if r[k] is None else r[k]*scale for r in rows])
    fig,a=axes();a[0].plot(x,col('strategy_nav100'),label='Frozen mean20 / charged costs',color='#0a7389');a[0].plot(x,col('passive_nav100'),label='Same-execution passive',color='#737a86')
    a[0].set_ylabel('NAV /2024-12-31=100');a[0].set_title('Final fixed validation / complete2025–2026YTD / absolute wealth')
    finish(fig,a,FILES[0])
    fig,a=axes();a[0].plot(x,col('relative_percent'),label='Strategy / passive relative wealth',color='#0a7389');a[0].axhline(0,color='#888888',lw=.8)
    a[0].set_ylabel('Net relative wealth (%)');a[0].set_title('Complete fixed window / relative wealth, not annualized')
    finish(fig,a,FILES[1])
    fig,a=axes(2,7.)
    for ax,k,label in zip(a,['realized_te_20','realized_te_252'],['20sessions / descriptive','252sessions / registered stability gate']):
        ax.plot(x,col(k,100),color='#0a7389',label=label);ax.axhline(.8,color='#ad4b38',ls='--',lw=1,label='0.8% research reference');ax.set_ylabel('Annualized active TE (%)')
    a[0].set_title('Actual charged-return TE / complete test rolling windows')
    finish(fig,a,FILES[2])
    fig,a=axes(2,7.)
    a[0].plot(x,col('strategy_fees_10kcny'),label='Frozen mean20 charged model fees',color='#0a7389');a[0].plot(x,col('passive_fees_10kcny'),label='Passive charged model fees',color='#737a86');a[0].set_ylabel('Cumulative fees / CNY10k')
    for k,label,c in [('missing_weight','Missing-source return / valuation carry','#b06a19'),('unknown_st_weight','Unknown ST status','#744c99'),('outside_weight','Outside benchmark holdings','#0a7389')]:a[1].plot(x,col(k,100),label=label,color=c,lw=1)
    a[1].set_ylabel('Mean20 NAV exposure (%)');a[0].set_title('Charged costs and explicit data limitations / not live fills')
    finish(fig,a,FILES[3])
    data=dict(scope='Fixed459sessions plus common prior-close anchor; no account reset or window selection',rows=rows)
    (HERE/'final_chart_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (HERE/'final_figures.json').write_text(json.dumps(dict(source_pins=pins,files_sha256={n:sha(HERE/n) for n in FILES+['final_chart_data.json']}),indent=2)+'\n')
    print('Final4 fixed figures built')


def check():
    m=json.loads((HERE/'final_figures.json').read_text())
    for name,h in m['source_pins'].items():assert sha(INDEX/name)==h,name
    for name,h in m['files_sha256'].items():assert sha(HERE/name)==h,name
    rows,_=chart_data();assert json.loads((HERE/'final_chart_data.json').read_text())['rows']==rows
    print('Final figure hashes, source bounds and arithmetic PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args();(check if a.check else build)()
