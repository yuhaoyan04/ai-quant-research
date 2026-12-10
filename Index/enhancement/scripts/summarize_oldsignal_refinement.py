"""Prespecified paired evaluation of three old-signal refinements, development only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from index_build.retrospective import paired_metrics
from index_build.sources import digest
from index_paths import ENHANCEMENT

NAME='csi1000-oldsignal-refinement-comparisons-20261210-v1'
STUDY='csi1000-oldsignal-refinement-20261210-v2'
CONTROL='raw_old_guarded'
CANDIDATES=['smooth_only','risk_only','smooth_risk']
WINDOWS=[('development','2020-01-01','2024-12-31'),('common_2021_2024','2021-01-01','2024-12-31')]
SOURCES=[STUDY,'csi1000-alpha-allocation-20261210-v3','csi1000-newrank-guarded-20261210-v2',
         'csi1000-weekly-subsets-20261210-v1']


def read_inputs(analysis):
    frames={n:pd.read_csv(analysis/n/'daily.csv') for n in SOURCES}
    study=frames[STUDY];main=frames[SOURCES[1]]
    for lhs,rhs in [('passive_weekly','passive_weekly'),(CONTROL,'oldalpha_guarded')]:
        p=study.loc[study.strategy.eq(lhs)].drop(columns='strategy').sort_values('trade_date').reset_index(drop=True)
        q=main.loc[main.strategy.eq(rhs)].drop(columns='strategy').sort_values('trade_date').reset_index(drop=True)
        pd.testing.assert_frame_equal(p,q,check_exact=True)
    combined=pd.concat([main,
        frames[SOURCES[2]].loc[lambda x:x.strategy.eq('newrank_guarded')],
        frames[SOURCES[3]].loc[lambda x:~x.strategy.isin(['passive_weekly','causal_diffuse'])],
        study.loc[study.strategy.isin(CANDIDATES)]],ignore_index=True)
    if combined.duplicated(['trade_date','strategy']).any() or combined.strategy.nunique()!=16:
        raise ValueError('Expected fifteen unique active candidates plus one passive')
    if combined.trade_date.max()>'2024-12-31':raise ValueError('Reserved strategy boundary crossed')
    return study,combined


def holm(values):
    order=values.sort_values().index;p=values.loc[order].to_numpy()
    out=pd.Series(index=values.index,dtype=float)
    out.loc[order]=np.minimum(1,np.maximum.accumulate(p*(len(p)-np.arange(len(p)))))
    return out


def generate(analysis):
    study,combined=read_inputs(analysis)
    pairs=[];families=[]
    for label,start,end in WINDOWS:
        table=paired_metrics(study,CONTROL,start=start,end=end,label=label)
        table=table.loc[table.strategy.isin(CANDIDATES)].copy()
        table['holm_p_three_net_increments']=holm(table.p_two_sided)
        table=table.drop(columns='holm_p_within_this_experiment')
        wide=study.loc[study.trade_date.between(start,end)].pivot(index='trade_date',columns='strategy',values='net_return')
        fees=study.loc[study.trade_date.between(start,end)].pivot(index='trade_date',columns='strategy',values='cost_fraction')
        n=len(wide);rng=np.random.default_rng(852)
        starts=rng.integers(n,size=(2000,(n+19)//20))
        draw=(starts[:,:,None]+np.arange(20)).reshape(2000,-1)[:,:n]%n
        e0=(wide[CONTROL]-wide.passive_weekly).to_numpy()
        ir0=np.sqrt(252)*e0.mean()/e0.std(ddof=1)
        boot0=np.sqrt(252)*e0[draw].mean(axis=1)/e0[draw].std(axis=1,ddof=1)
        for i,row in table.iterrows():
            ec=(wide[row.strategy]-wide.passive_weekly).to_numpy()
            observed=np.sqrt(252)*ec.mean()/ec.std(ddof=1)-ir0
            diff=np.sqrt(252)*ec[draw].mean(axis=1)/ec[draw].std(axis=1,ddof=1)-boot0
            lo,hi=np.quantile(diff,[.025,.975])
            table.loc[i,'active_ir_difference']=observed
            table.loc[i,'active_ir_difference_ci_low']=lo;table.loc[i,'active_ir_difference_ci_high']=hi
            table.loc[i,'ir_difference_centered_bootstrap_p']=(1+(np.abs(diff-observed)>=abs(observed)).sum())/2001
            fee=252*(fees[row.strategy]-fees[CONTROL]).mean()
            net=252*(wide[row.strategy]-wide[CONTROL]).mean()
            table.loc[i,'annual_arithmetic_net_increment']=net
            table.loc[i,'annual_fee_increment']=fee
            table.loc[i,'annual_observed_gross_increment']=net+fee
        table['holm_p_three_ir_differences']=holm(table.ir_difference_centered_bootstrap_p)
        pairs.append(table)
        family=paired_metrics(combined,'passive_weekly',start=start,end=end,label=label)
        families.append(family.rename(columns={'holm_p_within_this_experiment':'holm_p_fifteen_active'}))
    return pd.concat(pairs,ignore_index=True),pd.concat(families,ignore_index=True)


def source_pins(analysis):return {n:digest(analysis/n/'manifest.json') for n in SOURCES}


def valuation_bounds(analysis):
    daily=pd.read_csv(analysis/STUDY/'daily.csv');rows=[]
    for arm,g in daily.loc[daily.strategy.ne('passive_weekly')].groupby('strategy'):
        g=g.sort_values('trade_date').copy()
        loss=g.missing_held_return_weight*(g.prior_stock_cny+g.prior_cash_cny)
        last=g.iloc[-1]
        rows.append(dict(strategy=arm,peak_outside_weight=g.outside_weight.max(),
            terminal_outside_weight=last.outside_weight,terminal_outside_cny=last.outside_weight*last.nav,
            peak_missing_zero_loss_weight=float((loss/g.nav).max()),
            terminal_missing_zero_loss_weight=float(loss.iloc[-1]/last.nav),terminal_missing_zero_loss_cny=float(loss.iloc[-1])))
    return pd.DataFrame(rows)


def render(analysis,output,families):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    study,_=read_inputs(analysis)
    wide=study.pivot(index='trade_date',columns='strategy',values='net_return')
    wealth=(1+wide).cumprod();dates=pd.to_datetime(wealth.index)
    names=[CONTROL,*CANDIDATES]
    labels=['Old signal / baseline','Signal smoothing','Risk calibration','Smoothing + calibration']
    colors=['#5b6573','#2878b5','#d07c20','#31844e']
    fig,axes=plt.subplots(2,1,figsize=(11,8),constrained_layout=True)
    for name,label,color in zip(names,labels,colors):
        axes[0].plot(dates,100*(wealth[name]/wealth.passive_weekly-1),label=label,color=color,lw=1.3)
    axes[0].set(xlim=(dates[0],dates[-1]),ylabel='Net wealth relative to passive (%)',title='Old-signal refinements / 2020-2024 development / CNY 1bn')
    axes[0].axhline(0,color='#999999',lw=.7);axes[0].legend(ncol=2,fontsize=9)
    mapped={CONTROL:'oldalpha_guarded',**{n:n for n in CANDIDATES}}
    x=np.arange(4)
    for label,offset,color,title in [('development',-.18,'#247a94','2020-2024'),('common_2021_2024',.18,'#b27d3e','2021-2024')]:
        part=families.loc[families.window.eq(label)].set_index('strategy')
        vals=[part.loc[mapped[n],'active_sharpe'] for n in names]
        axes[1].bar(x+offset,vals,width=.33,label=title,color=color)
    axes[1].set_xticks(x,['Baseline','Smoothing','Calibration','Both'])
    axes[1].set(ylabel='Active Sharpe / information ratio',title='Both prespecified windows; no final-test evidence')
    axes[1].axhline(0,color='#777777',lw=.7);axes[1].legend()
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'refinement_comparison.png',dpi=160);plt.close(fig)


def run(output,check=False):
    analysis=output.parent
    if check:
        meta=json.loads((output/'manifest.json').read_text())
        if meta['source_pins']!=source_pins(analysis) or meta['source_code_sha256']!=digest(Path(__file__)):
            raise ValueError('Refinement comparison sources changed')
        for name,sha in meta['files_sha256'].items():
            if digest(output/name)!=sha:raise ValueError('Comparison output changed: '+name)
    elif output.exists():raise FileExistsError('Choose a fresh immutable comparison destination')
    pairs,families=generate(analysis)
    for name,frame in [('paired_increments.csv',pairs),('combined_holm15_metrics.csv',families),
                       ('valuation_bounds.csv',valuation_bounds(analysis))]:
        if check:pd.testing.assert_frame_equal(pd.read_csv(output/name),frame,check_dtype=False,atol=1e-12,rtol=1e-10)
        else:
            output.mkdir(parents=True,exist_ok=True);frame.to_csv(output/name,index=False)
    if not check:
        render(analysis,output,families)
        meta=dict(scope='Prespecified development-only four-cell comparison; no independent final test',
            candidates=CANDIDATES,control=CONTROL,holdout_accessed=False,strategy_promoted=False,
            source_pins=source_pins(analysis),source_code_sha256=digest(Path(__file__)),
            bootstrap=dict(block_sessions=20,draws=2000,seed=852,ir_difference='paired percentile interval and centered two-sided bootstrap diagnostic; not an exact finite-sample test'),
            multiplicity='Primary IR-difference family=3; secondary net-increment family=3; cumulative same-version active-vs-passive family=15. Separate families do not erase prior research selection or establish joint significance.',
            gross_attribution='Observed-path arithmetic P&L plus fees; not a fee-free counterfactual simulation',
            valuation_bounds='Zero-mark exposure bounds on holdings with missing comparable returns, not an economic valuation or loss forecast. Outside includes quoted former constituents; bounds overlap and must not be added.',
            files_sha256={p.name:digest(p) for p in output.iterdir() if p.is_file()})
        (output/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print('Old-signal paired increments, IR differences and fifteen-candidate accounting verified')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ENHANCEMENT/'analysis'/NAME)
    p.add_argument('--check',action='store_true');args=p.parse_args();run(args.output,args.check)
