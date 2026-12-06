"""Explain the frozen reversal from saved ledgers; no models or replays are run."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.leg_attribution import attribute
from quant_research.research_review import digest,freeze_plan,verify_cached_bundle
from analyze_final_holdout_v66 import stats,descriptive_alpha
from fit_rich_factor_study import write_json

P=ROOT/'data/processed/a_share_posthoc_attribution_v67'
FINAL=ROOT/'data/processed/a_share_final_holdout_v66'
BENCH=None


def snapshot(version):
    base=FINAL if version==66 else ROOT/f'data/processed/a_share_strategy_v{version}'
    return Path(json.loads((base/'active_snapshot.json').read_text())['path'])


def accounts():
    rows=[]
    for label in ['close5d','open5d']:
        for direction in ['long','long_short']:
            rows.append(dict(era='reserved',label=label,direction=direction,cut='2025-01-01',id=f'{direction}_{label}',
                path=str(snapshot(66)/'accounts'/f'{direction}_{label}')))
        for version,direction in [(63,'long'),(65,'long_short')]:
            s=snapshot(version);f=pd.read_csv(s/'analysis/all_accounts.csv');keep=f.label.eq(label)
            if version==63:keep&=f.direction.eq('long')&f.signal.eq('defensive_lowbeta')&f.weights.eq('minvar_turnover')
            else:keep&=f.variant.eq('lowbeta_minvar')
            selected=f.loc[keep];assert len(selected)==5
            for r in selected.itertuples():rows.append(dict(era='research',label=label,direction=direction,cut=r.cut,id=r.id,path=str(s/'accounts'/r.id)))
    return rows


def init_bench():
    global BENCH
    f=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','instrument_id','close','pre_close'],
        filters=[('trade_date','>=','2020-01-01'),('trade_date','<=','2026-11-25'),('instrument_id','in',['sh.000300','sh.000852'])])
    f['ret']=f.close/f.pre_close-1
    BENCH=f.pivot(index='trade_date',columns='instrument_id',values='ret').sort_index();BENCH.index=pd.to_datetime(BENCH.index).date


def summarize(d,meta):
    y=d['return'].to_numpy();v=y.std(ddof=1)*np.sqrt(252);n=len(d)
    b=BENCH.reindex(d.trade_date).copy();assert np.isfinite(b.to_numpy()).all()
    if str(d.trade_date.iloc[0])==meta['first']:b.iloc[0]=0
    market=b['sh.000300'].to_numpy();size=(b['sh.000852']-b['sh.000300']).to_numpy()
    result=dict(meta,sessions=n,net_arithmetic_mean=float(y.mean()*252),volatility=float(v),sharpe=float(y.mean()*252/v),
        prefriction_arithmetic_mean=float(d.fixed_path_prefriction_return.mean()*252),
        fee_drag=float(d.fee_drag.mean()*252),borrow_drag=float(d.borrow_drag.mean()*252),slippage_drag=float(d.slippage_drag.mean()*252))
    for side in ['long','short']:
        r=d[f'{side}_contribution'].to_numpy();a=descriptive_alpha(r,market,size)
        result.update({f'{side}_net_arithmetic_mean':float(r.mean()*252),f'{side}_volatility':float(r.std(ddof=1)*np.sqrt(252)),
            f'{side}_market_beta':a['market_beta'],f'{side}_size_beta':a['small_large_beta'],
            f'{side}_security_pnl_cny':float(d[f'{side}_security_pnl'].sum()),f'{side}_net_pnl_cny':float(d[f'{side}_net_pnl'].sum())})
    result['leg_correlation']=float(np.corrcoef(d.long_contribution,d.short_contribution)[0,1]) if d.short_contribution.std()>0 and d.long_contribution.std()>0 else 0.
    a=descriptive_alpha(y,market,size);result.update(a)
    result['market_mean']=float(market.mean()*252);result['size_mean']=float(size.mean()*252)
    result['market_contribution']=a['market_beta']*result['market_mean'];result['size_contribution']=a['small_large_beta']*result['size_mean']
    np.testing.assert_allclose(result['net_arithmetic_mean'],result['prefriction_arithmetic_mean']-sum(result[c] for c in ['fee_drag','borrow_drag','slippage_drag']),atol=1e-10)
    np.testing.assert_allclose(result['net_arithmetic_mean'],sum(result[c] for c in ['long_net_arithmetic_mean','short_net_arithmetic_mean']),atol=3e-8)
    return result


def one(meta):
    path=Path(meta['path']);receipt=json.loads((path/'receipt.json').read_text());verify_cached_bundle(path,receipt)
    frames=[pd.read_parquet(path/f'{name}.parquet') for name in ['nav','positions','fills','actions','rights','claims','borrow_positions']]
    d,stock=attribute(*frames);meta=dict(meta,first=str(d.trade_date.iloc[0]),last=str(d.trade_date.iloc[-1]))
    out=P/'accounts'/meta['id'];out.mkdir(parents=True,exist_ok=True)
    d.to_parquet(out/'daily.parquet',index=False)
    result=summarize(d,meta);years=[]
    # The2020 path is the nonoverlapping historical calendar panel. Otherfold
    # annual rows are kept identifiable, never pooled as independent years.
    for year,g in d.groupby(pd.to_datetime(d.trade_date).dt.year):
        years.append(dict(summarize(g,meta),year=int(year)))
    wealth=np.r_[1.,np.cumprod(1+d['return'].to_numpy())];dd=1-wealth/np.maximum.accumulate(wealth)
    trough=int(np.argmax(dd));peak=int(np.argmax(wealth[:trough+1]));chosen=d.iloc[peak:trough]
    peak_nav=1e8*wealth[peak]
    drawdown=dict(id=meta['id'],peak=str(d.trade_date.iloc[max(0,peak-1)]),trough=str(d.trade_date.iloc[trough-1]),
        maximum_drawdown=float(dd[trough]),long_pnl_cny=float(chosen.long_net_pnl.sum()),short_pnl_cny=float(chosen.short_net_pnl.sum()),peak_nav=peak_nav)
    np.testing.assert_allclose(drawdown['long_pnl_cny']+drawdown['short_pnl_cny'],-drawdown['maximum_drawdown']*peak_nav,atol=.2)
    selected=stock.loc[stock.trade_date.isin(chosen.trade_date)]
    selected.groupby('security_id')[['long_net_pnl','short_net_pnl']].sum().sort_values('short_net_pnl').to_csv(out/'drawdown_stock_pnl.csv')
    acceptance=dict(receipt_sha256=digest(path/'receipt.json'),source_account=meta['path'],pnl_error_cny=float(d.pnl_error.abs().max()),
        daily_sha256=digest(out/'daily.parquet'),rows=len(d),strategy_replayed=False)
    write_json(out/'acceptance.json',acceptance)
    print('Attributed',meta['id'],flush=True)
    return dict(summary=result,years=years,drawdown=drawdown,acceptance=acceptance)


def main():
    P.mkdir(exist_ok=True);jobs=accounts();init_bench()
    freeze_plan(P/'plan.json',dict(accounts=jobs,protocol_sha256=digest(ROOT/'config/posthoc_attribution_v67.yaml'),
        source_sha256=digest(__file__),module_sha256=digest(ROOT/'src/quant_research/leg_attribution.py'),
        post_hoc=True,no_new_fits=True,no_new_replays=True,parent_release_sha256=digest(FINAL/'delivery_release.json')))
    with ProcessPoolExecutor(max_workers=4) as pool:results=list(pool.map(one,jobs))
    summary=pd.DataFrame([r['summary'] for r in results]);summary.to_csv(P/'accounts.csv',index=False)
    pd.DataFrame([x for r in results for x in r['years']]).to_csv(P/'calendar_years.csv',index=False)
    pd.DataFrame([r['drawdown'] for r in results]).to_csv(P/'drawdowns.csv',index=False)
    write_json(P/'acceptance.json',dict(accounts=len(results),all_daily_leg_pnl_reconciled=True,no_models_or_backtests_run=True,
        max_pnl_error_cny=max(r['acceptance']['pnl_error_cny'] for r in results),
        files={n:digest(P/n) for n in ['accounts.csv','calendar_years.csv','drawdowns.csv']},source_sha256=digest(__file__)))
    print(summary.loc[summary.label.eq('close5d'),['era','direction','cut','long_net_arithmetic_mean','short_net_arithmetic_mean','net_arithmetic_mean','volatility','market_beta']].to_string(index=False),flush=True)


if __name__=='__main__':main()
