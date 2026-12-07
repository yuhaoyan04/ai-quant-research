"""Show every retained development candidate and the unchanged test boundary."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from render_stability import LABELS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(a.bundle/'metrics.csv');stress=pd.read_csv(a.bundle/'all_stress_metrics.csv')
    old=json.loads((a.bundle.parent/'csi1000-targeted-iteration-v2/strategy/protocol.json').read_text())['candidates']
    stable=json.loads((a.bundle.parent/'csi1000-stability-evidence-v2/study/protocol.json').read_text())['candidates']
    phases=json.loads((a.bundle/'phase_history.json').read_text())['phases']
    order=list(dict.fromkeys(old+stable+[name for phase in phases for name in phase['candidates']]))
    assert set(order)==set(metrics.strategy)-{'passive_weekly'}
    columns=[]
    for window in ['all_viewed_2020_2024','diagnostic_2022_2024','year_2024']:
        columns.append(metrics.loc[metrics.window.eq(window)].set_index('strategy').reindex(order).active_sharpe.to_numpy())
    columns.append(stress.loc[stress.window.eq('diagnostic_2022_2024')].set_index('strategy').reindex(order).active_sharpe.to_numpy())
    values=np.array(columns).T
    fig,ax=plt.subplots(figsize=(10,13),layout='constrained')
    norm=TwoSlopeNorm(vmin=min(-2,np.nanmin(values)),vcenter=0,vmax=max(3.5,np.nanmax(values)))
    ax.imshow(values,cmap='RdYlGn',norm=norm,aspect='auto',alpha=.7)
    for i in range(len(order)):
        for j in range(4):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=9)
    ax.set_xticks(range(4),['2020–2024','2022–2024','2024','2022–2024\nstress'])
    ax.xaxis.tick_top();ax.set_yticks(range(len(order)),[LABELS[n] for n in order],fontsize=9)
    ax.set_title('All 36 retained candidates: active Sharpe / matched passive\nDevelopment history only; no candidate passes every gate',loc='left',pad=45,fontsize=13)
    for boundary in [6.5,12.5,16.5,21.5,27.5,31.5]:ax.axhline(boundary,color='white',lw=2)
    ax.spines[:].set_visible(False)
    fig.savefig(a.output/'development_all_candidates.png',dpi=155);plt.close(fig)
    daily=pd.read_csv(a.bundle/'all_daily.csv')
    wide=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained',gridspec_kw={'height_ratios':[1.2,1]})
    selected=['cost_reference','equal_four_cost','open_ridge_rolling_cost','open_hgb_static_cost','factor_allocation_cost']
    for name,color in zip(selected,['#8292a3','#00866b','#557ba6','#b18450','#9b6688'],strict=True):
        curve=(1+wide[name]).cumprod()/(1+wide.passive_weekly).cumprod()-1
        axes[0].plot(pd.to_datetime(wide.index),curve,label=LABELS[name],color=color,lw=1.5)
    axes[0].axvspan(pd.Timestamp('2024-01-01'),pd.Timestamp('2024-12-31'),alpha=.13,color='#dbbd91')
    axes[0].set_xlim(pd.Timestamp(wide.index.min()),pd.Timestamp(wide.index.max()))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1));axes[0].set_ylabel('Cumulative net excess')
    axes[0].legend(frameon=False,ncol=2);axes[0].set_title('Mechanism comparisons on previously viewed 2020–2024 history',loc='left',weight='bold')
    table=pd.read_csv(a.bundle/'incremental_previous.csv').query("window == 'diagnostic_2022_2024'").set_index('strategy')
    selected=['equal_four_cost','equal_four_exact_impact','verified_preference_cost','ensemble_open_ridge_rolling_cost',
              'open_ridge_rolling_joint_cost','factor_allocation_cost']
    for i,name in enumerate(selected):
        row=table.loc[name]
        axes[1].plot([row.net_excess_ci_low,row.net_excess_ci_high],[i,i],color='#8196b0',lw=2)
        axes[1].scatter(row.geometric_net_excess,i,color='#00866b',s=25,zorder=3)
    axes[1].set_yticks(range(len(selected)),[LABELS[n] for n in selected]);axes[1].invert_yaxis()
    axes[1].axvline(0,color='#b2524c',ls='--',lw=1);axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xlabel('Annual incremental return vs smoothing + calibration; unadjusted 95% block interval')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.set_axisbelow(True)
    fig.savefig(a.output/'development_mechanisms.png',dpi=155);plt.close(fig)


if __name__=='__main__':main()
