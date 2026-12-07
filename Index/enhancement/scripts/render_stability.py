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
LABELS.update({'pooled_rerank_cost':'Rerank blended scores','industry_rerank_cost':'Rank within industry',
    'risk_component_cost':'Separate shared low-risk score','industry_stack_cost':'Industry-weighted NNLS',
    'equal_four_exact_impact':'Exact convex impact','momentum20_cost':'20-session momentum',
    'reversal5_cost':'5-session reversal','ensemble_momentum20_cost':'Ensemble + momentum sleeves',
    'ensemble_reversal5_cost':'Ensemble + reversal sleeves'})
LABELS.update({'open_ridge_static_cost':'Open-label Ridge: static',
    'open_ridge_rolling_cost':'Open-label Ridge: annual rolling',
    'open_hgb_static_cost':'Open-label HGB: static','open_hgb_rolling_cost':'Open-label HGB: annual rolling',
    'ensemble_open_ridge_rolling_cost':'Ensemble + open Ridge','ensemble_open_hgb_rolling_cost':'Ensemble + open HGB',
    'open_ridge_static_joint_cost':'Static Ridge: joint risk projection',
    'open_ridge_rolling_joint_cost':'Rolling Ridge: joint risk projection',
    'open_hgb_static_joint_cost':'Static HGB: joint risk projection',
    'open_hgb_rolling_joint_cost':'Rolling HGB: joint risk projection',
    'verified_preference_cost':'Verified archived preference',
    'equal_active_cost':'Equal stock intensity','diagonal_allocation_cost':'Inverse specific risk',
    'factor_allocation_cost':'Inverse full factor risk',
    'smooth_cost':'Signal smoothing only','blend_cost':'Original model blend',
    'style_neutral_cost':'Size / value / momentum neutral','regime_cost':'Fast factor volatility',
    'calibrated_risk_cost':'Risk calibration only'})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--development',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(a.bundle/'metrics.csv');incremental=pd.read_csv(a.bundle/'incremental_previous.csv')
    protocol=__import__('json').loads((a.bundle/'study/protocol.json').read_text())
    names=protocol['candidates'];fig=plt.figure(figsize=(13,9),layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1,1]);curves=fig.add_subplot(grid[0,:])
    left,right=fig.add_subplot(grid[1,0]),fig.add_subplot(grid[1,1])
    d=pd.read_csv(a.bundle/'all_daily.csv');w=d.pivot(index='trade_date',columns='strategy',values='net_return').loc['2022':]
    curves_to_show=([('equal_four_cost','#00866b'),('equal_four_exact_impact','#557ba6'),
                     ('ensemble_momentum20_cost','#b18450'),('ensemble_reversal5_cost','#9b6688')]
                    if a.development else [('smooth_calibrated_cost','#8795a7'),('equal_four_cost','#00866b'),
                                           ('online_four_cost','#557ba6'),('defensive_cost','#b18450')])
    for name,color in curves_to_show:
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
    fig.savefig(a.output/('development_mechanisms.png' if a.development else 'stability_mechanisms.png'),dpi=155)


if __name__=='__main__':main()
