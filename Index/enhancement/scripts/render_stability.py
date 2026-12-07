"""Show mechanism comparisons and incremental uncertainty without suppressing failed arms."""

import argparse

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from pathlib import Path


LABELS={'cost_reference':'Original cost projection', 'smooth_calibrated_cost':'Smoothing + risk calibration',
        'momentum_neutral_cost':'Momentum neutrality', 'soft_risk_cost':'Soft risk penalty',
        'equal_four_cost':'Four score heads: equal', 'online_four_cost':'Four score heads: online NNLS',
        'equal_three_cost':'Original three: smoothed', 'defensive_cost':'XGB + low-risk tilt alone'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(a.bundle/'metrics.csv');incremental=pd.read_csv(a.bundle/'incremental_previous.csv')
    protocol=__import__('json').loads((a.bundle/'study/protocol.json').read_text())
    names=protocol['candidates'];fig=plt.figure(figsize=(13,9),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1,1]);curves=fig.add_subplot(grid[0,:])
    left,right=fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
    d=pd.read_csv(a.bundle/'all_daily.csv');w=d.pivot(index='trade_date',columns='strategy',values='net_return').loc['2022':]
    for name,color in [('smooth_calibrated_cost','#8795a7'),('equal_four_cost','#00866b'),
                       ('online_four_cost','#557ba6'),('defensive_cost','#b18450')]:
        curve=(1+w[name]).cumprod()/(1+w.passive_weekly).cumprod()-1
        curves.plot(pd.to_datetime(w.index),curve,label=LABELS[name],color=color,lw=1.6)
    curves.set_title('Exploratory stability tests: point estimates and uncertainty',loc='left',weight='bold')
    curves.axvspan(pd.Timestamp('2024-01-01'),pd.Timestamp('2024-12-31'),alpha=.13,color='#dbbd91')
    curves.legend(frameon=False,ncol=2);curves.yaxis.set_major_formatter(PercentFormatter(1))
    curves.set_ylabel('Cumulative net excess / matched passive')
    y=np.arange(len(names))
    for offset,window,color,label in [(-.17,'diagnostic_2022_2024','#00866b','2022–2024'),
                                     (.17,'year_2024','#8196b0','2024')]:
        part=metrics.loc[metrics.window.eq(window)].set_index('strategy').reindex(names)
        left.barh(y+offset,part.active_sharpe,height=.32,color=color,label=label)
    left.set_yticks(y,[LABELS[n] for n in names]);left.invert_yaxis()
    left.axvline(2,ls='--',color='#b2524c',lw=1);left.legend(frameon=False)
    left.set_xlabel('Active Sharpe / matched passive')
    part=incremental.loc[incremental.window.eq('diagnostic_2022_2024')].set_index('strategy').reindex(names)
    for i,row in enumerate(part.itertuples()):
        right.plot([row.net_excess_ci_low,row.net_excess_ci_high],[i,i],color='#8196b0',lw=2)
        right.scatter([row.geometric_net_excess],[i],color='#00866b',s=25,zorder=3)
    right.set_yticks(y,[]);right.invert_yaxis();right.axvline(0,ls='--',color='#b2524c',lw=1)
    right.xaxis.set_major_formatter(PercentFormatter(1));right.set_xlabel('Annual incremental return vs previous candidate; 95% block CI')
    for ax in [curves,left,right]:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x' if ax!=curves else 'y',alpha=.18);ax.set_axisbelow(True)
    fig.savefig(a.output/'stability_mechanisms.png',dpi=155)


if __name__=='__main__':main()
