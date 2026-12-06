"""Describe every fixed account after all audits; no ranking or strategy selection."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan,verify_cached_bundle
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'


def stats(returns,elapsed):
    r=np.asarray(returns,float);assert np.isfinite(r).all() and (r>-1).all() and elapsed>0
    wealth=np.r_[1.,np.cumprod(1+r)];dd=float((1-wealth/np.maximum.accumulate(wealth)).max())
    cagr=float(wealth[-1]**(365.25/elapsed)-1);sd=r.std(ddof=1)
    return dict(sharpe=float(r.mean()/sd*np.sqrt(252)) if sd else 0.,cagr=cagr,
        max_drawdown=dd,calmar=cagr/dd if dd else None,total_return=float(wealth[-1]-1))


def descriptive_alpha(y,market,size):
    x=np.column_stack([np.ones(len(y)),market,size]);beta=np.linalg.lstsq(x,y,rcond=None)[0]
    u=y-x@beta;z=x*u[:,None];meat=z.T@z
    for lag in range(1,21):
        g=z[lag:].T@z[:-lag];meat+=(1-lag/21)*(g+g.T)
    inv=np.linalg.pinv(x.T@x);cov=inv@meat@inv*len(y)/(len(y)-3)
    se=float(np.sqrt(max(0,cov[0,0])))
    return dict(price_index_alpha_annual=float(beta[0]*252),price_index_alpha_hac20_t=float(beta[0]/se) if se else 0.,
        market_beta=float(beta[1]),small_large_beta=float(beta[2]))


def interval(r):
    rng=np.random.default_rng(42);values=[];n=len(r)
    for _ in range(1000):
        starts=rng.integers(0,n,size=int(np.ceil(n/20)))
        ix=np.concatenate([(s+np.arange(20))%n for s in starts])[:n];a=r[ix];sd=a.std(ddof=1)
        values.append(float(a.mean()/sd*np.sqrt(252)) if sd else 0.)
    lo,hi=np.quantile(values,[.025,.975]);return float(lo),float(hi)


def main():
    snapshot=Path(json.loads((P/'active_snapshot.json').read_text())['path']);journal=json.loads((snapshot/'all_status.json').read_text())
    assert journal['finished']==journal['planned']==4 and not journal['failures_dropped']
    assert all(r['status']=='SIGNED_ACCOUNT_AND_FINANCING_AUDITED' for r in journal['results'])
    from run_final_holdout_v66 import verify,planned_specs
    verify(snapshot);specs={s['id']:s for s in planned_specs()}
    b=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','instrument_id','close'],
        filters=[('trade_date','>=','2025-01-02'),('trade_date','<=','2026-11-25'),('instrument_id','in',['sh.000300','sh.000852'])])
    benchmark=b.pivot(index='trade_date',columns='instrument_id',values='close').sort_index().pct_change().fillna(0)
    benchmark.index=pd.to_datetime(benchmark.index).date
    rows=[];years=[];receipts=[]
    for account_id in specs:
        folder=snapshot/'accounts'/account_id;r=json.loads((folder/'receipt.json').read_text());audit=json.loads((folder/'physical_accounting_acceptance.json').read_text())
        assert r['spec']==specs[account_id] and r['holdout_accessed'] and audit['receipt_sha256']==digest(folder/'receipt.json')
        assert audit['source_sha256']==digest(ROOT/'scripts/audit_final_holdout_v66.py');verify_cached_bundle(folder,r)
        n=pd.read_parquet(folder/'nav.parquet');assert len(n)==459 and str(n.trade_date.min())=='2025-01-02' and str(n.trade_date.max())=='2026-11-25'
        days=(n.trade_date.iloc[-1]-n.trade_date.iloc[0]).days;s=stats(n['return'].to_numpy(),days)
        for field in ['sharpe','cagr','max_drawdown','calmar']:np.testing.assert_allclose(s[field],r['result'][field],atol=1e-10,rtol=1e-10)
        a=benchmark.reindex(n.trade_date);assert np.isfinite(a.to_numpy()).all()
        alpha=descriptive_alpha(n['return'].to_numpy(),a['sh.000300'].to_numpy(),(a['sh.000852']-a['sh.000300']).to_numpy())
        lo,hi=interval(n['return'].to_numpy());prior=n.nav.shift().fillna(1e8)
        result=dict(r['result'],**s,**alpha,sharpe_block95_low=lo,sharpe_block95_high=hi,
            final_nav=float(n.nav.iloc[-1]),full_mean_gross=float(n.gross_exposure.mean()),full_mean_long=float(n.long_weight.mean()),
            full_mean_short=float(n.short_weight.mean()),full_mean_free_cash=float((n.free_cash/n.nav).mean()),
            annual_fees_nav=float((n.fees/prior).mean()*252),annual_slippage_nav=float((n.slippage/prior).mean()*252),
            annual_borrow_nav=float((n.borrow_fee/prior).mean()*252))
        rows.append(result)
        for year,g in n.groupby(pd.to_datetime(n.trade_date).dt.year):
            start=n.trade_date.iloc[g.index[0]-1] if g.index[0]>0 else g.trade_date.iloc[0]
            years.append(dict(id=account_id,year=int(year),sessions=len(g),**stats(g['return'].to_numpy(),(g.trade_date.iloc[-1]-start).days),
                mean_gross=float(g.gross_exposure.mean()),mean_long=float(g.long_weight.mean()),mean_short=float(g.short_weight.mean())))
        receipts.append(dict(id=account_id,receipt_sha256=digest(folder/'receipt.json'),audit_sha256=digest(folder/'physical_accounting_acceptance.json'),ledger_files=len(r['files'])))
    out=snapshot/'analysis';out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'accounts.csv',index=False);pd.DataFrame(years).to_csv(out/'calendar_years.csv',index=False)
    bench=[]
    for code in benchmark:
        bench.append(dict(instrument_id=code,**stats(benchmark[code].to_numpy(),days),basis='price only; no dividends; no costs'))
    pd.DataFrame(bench).to_csv(out/'benchmarks.csv',index=False)
    keys=pd.read_parquet(P/'final_evaluation/inputs/keys.parquet');factors=np.load(P/'final_evaluation/inputs/rank.npy',mmap_mode='r')
    names=json.loads((P/'final_evaluation/inputs/manifest.json').read_text())['factor_columns'];quality=[names.index(x) for x in ['earnings_yield_ttm','book_to_price_mrq','sales_yield_ttm','roe_proxy','net_cashflow_to_earnings_proxy']]
    risk=[names.index(x) for x in ['volatility_60d','downside_volatility_60d','market_residual_vol_60d']];ic=[]
    for label in ['close5d','open5d']:
        forecast=np.load(P/f'final_evaluation/predictions/{label}__forest_rank.npy',mmap_mode='r')
        for d,g in keys.groupby('trade_date',sort=True):
            ix=g.index.to_numpy();y=g[label].to_numpy(float);good=np.isfinite(y);x=np.asarray(factors[ix],float)
            defensive=.2*forecast[ix]+.25*x[:,quality].mean(axis=1)-.25*x[:,risk].mean(axis=1)-.30*x[:,names.index('market_beta_60d')]
            if good.sum()>=3:
                for name,score in [('forest_rank',forecast[ix]),('defensive_lowbeta',defensive)]:
                    ic.append(dict(label=label,signal_date=d,signal=name,n=int(good.sum()),rank_ic=float(spearmanr(score[good],y[good]).statistic)))
    pd.DataFrame(ic).to_csv(out/'daily_ic.csv',index=False)
    freeze_plan(out/'acceptance.json',dict(accounts=4,first='2025-01-02',last='2026-11-25',holdout_accessed=True,
        source_sha256=digest(__file__),journal_sha256=digest(snapshot/'all_status.json'),plan_sha256=digest(snapshot/'experiment_plan.json'),
        account_receipts=receipts,files={p.name:digest(p) for p in out.glob('*.csv')},
        no_selection_or_retuning=True,historical_reserved_period_not_pristine=True,production_approved=False))
    print(pd.DataFrame(rows)[['id','sharpe','cagr','calmar','max_drawdown','full_mean_gross']].to_string(index=False),flush=True)


if __name__=='__main__':main()
