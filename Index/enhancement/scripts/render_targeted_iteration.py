"""Render rolling replication errors and the prespecified smoothing/calibration factorial."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.bundle/'index/daily.csv')
    fig,(upper,lower)=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
    first=d.drop_duplicates('trade_date')
    upper.plot(pd.to_datetime(first.trade_date),first.official_total_nav,color='#222c3b',lw=1.6,label='Official total return')
    for name,label,color in [('corrected_official_events','Previous reconstruction','#ae8752'),
        ('exact_provider_early','Exact provider dates only','#637f9d'),
        ('rule_inferred_early','Includes two rule-inferred exits','#07856c')]:
        f=d[d.variant.eq(name)];dates=pd.to_datetime(f.trade_date)
        upper.plot(dates,f.total_nav,lw=1.,color=color,label=label)
        lower.plot(dates,f.total_active.rolling(63).std()*np.sqrt(252),color=color,lw=1.)
    upper.set_title('CSI 1000: early membership evidence, with inference kept explicit',loc='left',weight='bold',fontsize=13)
    upper.set_ylabel('Total-return NAV (initial 100)');upper.legend(frameon=False,fontsize=8)
    lower.axhline(.005,color='#ad4d48',ls='--',lw=1.,label='0.5% annualized TE')
    lower.yaxis.set_major_formatter(PercentFormatter(1,decimals=2));lower.set_ylabel('63-session annualized tracking error')
    lower.legend(frameon=False,fontsize=9)
    for ax in [upper,lower]:style(ax)
    fig.savefig(args.output/'targeted_replication.png',dpi=165);plt.close(fig)
    daily=pd.read_csv(args.bundle/'strategy/daily.csv');daily=daily[daily.trade_date.between('2022-01-01','2024-12-31')]
    w=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    metrics=pd.read_csv(args.bundle/'strategy/metrics.csv').set_index(['window','strategy'])
    arms=[('cost_reference','Previous cost projection','#7b8fa5'),('smooth_cost','Smoothing only','#547baa'),
          ('calibrated_risk_cost','Risk calibration only','#ad8750'),
          ('smooth_calibrated_cost','Smoothing + calibrated risk','#07856c')]
    fig=plt.figure(figsize=(11,8),layout='constrained');grid=fig.add_gridspec(2,2,height_ratios=[1.6,1])
    top,left,right=fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
    for j,(name,label,color) in enumerate(arms):
        curve=(1+w[name]).cumprod()/(1+w.passive_weekly).cumprod()-1
        top.plot(pd.to_datetime(w.index),curve,color=color,label=label,lw=1.8 if j==3 else 1.1)
        periods=['diagnostic_2022_2024','year_2024'];x=np.arange(2)+(j-1.5)*.19
        left.bar(x,[metrics.at[(p,name),'geometric_net_excess'] for p in periods],color=color,width=.18)
        right.bar(x,[metrics.at[(p,name),'active_sharpe'] for p in periods],color=color,width=.18)
    top.axvspan(pd.Timestamp('2024-01-01'),pd.Timestamp(w.index[-1]),color='#e6c999',alpha=.15)
    top.set_xlim(pd.Timestamp(w.index[0]),pd.Timestamp(w.index[-1]))
    top.yaxis.set_major_formatter(PercentFormatter(1));top.set_ylabel('Cumulative net excess / matched passive')
    top.set_title('Exploratory factorial: smoothing and causal risk calibration',loc='left',weight='bold')
    top.legend(frameon=False,fontsize=9,ncol=2)
    for ax in [left,right]:ax.set_xticks([0,1],['2022–2024','2024']);ax.axhline(0,color='#334155',lw=.6)
    left.yaxis.set_major_formatter(PercentFormatter(1));left.set_ylabel('Geometric annualized net excess')
    right.set_ylabel('Active Sharpe / matched passive')
    for ax in [top,left,right]:style(ax)
    fig.savefig(args.output/'targeted_enhancement.png',dpi=165);plt.close(fig)
    risk=pd.read_csv(args.bundle/'diagnostics/risk_calibration_compare.csv')
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    labels=[('slow','Original 120-session EWMA','#7b8fa5'),('regime','Fast volatility / slow correlation','#ad8750'),
            ('calibrated_expanding','Matured-window variance calibration','#07856c')]
    for j,(name,label,color) in enumerate(labels):
        f=risk[risk.model.eq(name)].sort_values('year')
        ax.bar(np.arange(len(f))+(j-1)*.24,f.mean_qlike,color=color,width=.23,label=label)
    ax.set_xticks(np.arange(5),['2020','2021','2022','2023','2024']);ax.set_ylabel('Mean QLIKE (lower is better)')
    ax.set_title('Risk forecasts on identical fixed active books; overlapping 20-session windows',loc='left',fontsize=11)
    ax.legend(frameon=False,fontsize=8);style(ax)
    fig.savefig(args.output/'targeted_risk.png',dpi=165);plt.close(fig)


if __name__=='__main__':main()
