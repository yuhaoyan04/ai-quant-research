"""Fixed full-period results and uncertainty; never choose a winner after replay."""
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.evaluation_audit_v78 import metrics
from final_replay_v78 import B,save,active_snapshot
from analyze_final_holdout_v66 import interval,descriptive_alpha,stats


def main():
    require(not (B/'delivery_release.json').exists(),'Final analysis sealed');require(json.loads((B/'account_acceptance.json').read_text())['status']=='PASS','All accounts need acceptance first')
    plan=json.loads((B/'preregistration.json').read_text());bench=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','instrument_id','close'],filters=[('trade_date','>=','2025-01-02'),('trade_date','<=','2026-11-25'),('instrument_id','in',['sh.000300','sh.000852'])])
    benchmark=bench.pivot(index='trade_date',columns='instrument_id',values='close').sort_index().pct_change().fillna(0);benchmark.index=pd.to_datetime(benchmark.index)
    rows=[];annual=[];fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,gridspec_kw={'height_ratios':[2,1]});labels={'long_close5d':'Long close5d (fixed primary)','long_open5d':'Long open5d (fixed control)','long_short_close5d':'Conditional L/S close5d','long_short_open5d':'Conditional L/S open5d'}
    for spec in plan['specs']:
        folder=active_snapshot()/'accounts'/spec['id'];n=pd.read_parquet(folder/'nav.parquet');dates=pd.to_datetime(n.trade_date);v=n.nav.to_numpy();r=n['return'].to_numpy();s=metrics(v,dates);lo,hi=interval(r);b=benchmark.reindex(dates);require(np.isfinite(b.to_numpy()).all(),'Missing benchmark dates');a=descriptive_alpha(r,b['sh.000300'].to_numpy(),(b['sh.000852']-b['sh.000300']).to_numpy())
        row=dict(id=spec['id'],**s,**a,sharpe_block95_low=lo,sharpe_block95_high=hi,initial_nav=1e8,final_nav=float(v[-1]),total_return=float(v[-1]/1e8-1),sessions=len(n),
            mean_long=float(n.long_weight.mean()),mean_short=float(n.short_weight.mean()),mean_cash=float((n.cash/n.nav).mean()),
            margin_deficit_days=int(n.margin_deficit.gt(.02).sum()),max_margin_deficit_cny=float(n.margin_deficit.max()),primary=spec['id']=='long_close5d')
        rows.append(row)
        for year,g in n.groupby(dates.dt.year):
            start=n.trade_date.iloc[g.index[0]-1] if g.index[0]>0 else g.trade_date.iloc[0];annual.append(dict(id=spec['id'],year=int(year),sessions=len(g),**stats(g['return'].to_numpy(),(g.trade_date.iloc[-1]-start).days)))
        line=axes[0].plot(dates,v/1e8,label=labels[spec['id']],lw=1.8 if row['primary'] else 1.2)[0];draw=1-v/np.maximum.accumulate(np.r_[1e8,v])[1:];axes[1].plot(dates,-draw,color=line.get_color(),lw=1)
    axes[0].plot(benchmark.index,(1+benchmark['sh.000300']).cumprod(),color='gray',ls='--',label='CSI300 price-only index')
    axes[0].set_ylabel('NAV / initial capital');axes[1].set_ylabel('Drawdown');axes[0].legend(fontsize=8,ncol=2);axes[0].set_title('Audited fixed-strategy historical replay (not unseen validation)')
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();dest=ROOT/'docs/figures/final_replay_v78';dest.mkdir(parents=True,exist_ok=True);fig.savefig(dest/'nav_drawdown.png',dpi=170);plt.close(fig)
    pd.DataFrame(rows).to_csv(B/'accounts.csv',index=False);pd.DataFrame(annual).to_csv(B/'calendar_years.csv',index=False)
    save(B/'analysis_acceptance.json',dict(status='PASS',accounts=4,rows=rows,primary_id='long_close5d',selection_after_results=False,independent_validation=False,bootstrap=dict(block_sessions=20,draws=1000,seed=42,descriptive_only=True),
        figure_sha256=sha256(dest/'nav_drawdown.png'),source_sha256=sha256(__file__),production_approved=False))
    print(pd.DataFrame(rows)[['id','sharpe','cagr','calmar','max_drawdown','margin_deficit_days']].to_string(index=False),flush=True)


if __name__=='__main__':main()
