"""Render the sealed-input development comparisons, never reserved test results."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.dates import YearLocator, DateFormatter
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from index_paths import ENHANCEMENT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=ENHANCEMENT/'analysis/csi1000-native-development-20261208-v2')
    parser.add_argument('--output',type=Path,default=ENHANCEMENT/'figures/native_development.png')
    args=parser.parse_args()
    summary=json.loads((args.bundle/'summary.json').read_text())
    daily=pd.read_csv(args.bundle/'current_daily.csv')
    assert daily.trade_date.max()=='2024-12-31' and not summary['holdout_accessed']
    selected=summary['selected_on_development']; diagnostic=summary['exploratory_best_main']
    returns=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    dates=pd.to_datetime(['2019-12-31',*returns.index])
    nav=lambda x:np.r_[100,100*(1+x.to_numpy()).cumprod()]
    official=daily.drop_duplicates('trade_date').set_index('trade_date').official_return.reindex(returns.index)
    fig,axes=plt.subplots(3,1,figsize=(12,10),layout='constrained',gridspec_kw={'height_ratios':[1.2,1,1]})
    for series,label,color in [(official,'Official total return','#8b98a6'),
        (returns.passive_weekly,'Matched passive','#b89a65'),(returns[selected],'Close HGB rolling: selected','#00866b')]:
        axes[0].plot(dates,nav(series),label=label,color=color,lw=1.4)
    axes[0].set_ylabel('NAV (start = 100)');axes[0].legend(frameon=False,ncol=3,fontsize=9)
    axes[0].set_title('Sealed v60 inputs: development history only (2020–2024)',loc='left',weight='bold')
    for name,label,color in [(selected,'Close HGB rolling: selected','#00866b'),
        (diagnostic,'Close Ridge rolling: diagnostic best','#557ba6')]:
        axes[1].plot(dates,nav(returns[name])/nav(returns.passive_weekly)-1,label=label,color=color,lw=1.5)
    axes[1].set_ylabel('Net relative NAV');axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False,fontsize=9);axes[1].axhline(0,color='#999',lw=.7)
    metrics=pd.read_csv(args.bundle/'metrics.csv').set_index(['strategy','window'])
    names=summary['current_candidates'];x=np.arange(len(names))
    for offset,window,label,color in [(-.25,'all_viewed_2020_2024','2020–2024','#8292a3'),
        (0,'diagnostic_2022_2024','2022–2024','#00866b'),(.25,'year_2024','2024','#c19b60')]:
        values=[metrics.loc[(name,window),'active_sharpe'] for name in names]
        axes[2].bar(x+offset,values,width=.24,label=label,color=color)
    axes[2].axhline(2,color='#b2524c',ls='--',label='Gate = 2')
    axes[2].set_xticks(x,[name.replace('_','\n') for name in names],fontsize=9)
    axes[2].set_ylabel('Active Sharpe');axes[2].set_ylim(0,2.45)
    axes[2].legend(frameon=False,ncol=4,fontsize=9)
    for ax in axes[:2]:
        ax.set_xlim(dates[0],dates[-1]);ax.xaxis.set_major_locator(YearLocator())
        ax.xaxis.set_major_formatter(DateFormatter('%Y'))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    args.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.output,dpi=155);plt.close(fig)


if __name__=='__main__':main()
