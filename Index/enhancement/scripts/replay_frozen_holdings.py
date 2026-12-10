"""Replay archived targets only; export private actual holdings and stock P&L, no optimizer."""
import argparse,json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from study_adjusted_weekly import PROJECT,market_inputs,daily_market
from index_build.execution_costs import CostModel,execute_funded,public_rates,impact_terms
from index_build.sources import digest
import index_build.execution_costs as cost_source
import research_csi1000_optimizer as limit_source

ARMS=('old_exact','oldalpha_guarded','newalpha_guarded','causal_diffuse','causal_subset')


def run(args):
    args.output.mkdir(exist_ok=False,parents=True);private=PROJECT/'data'/args.output.name;private.mkdir(exist_ok=False)
    old=PROJECT/'analysis/csi1000-alpha-allocation-20261210-v3';subset=PROJECT/'analysis/csi1000-weekly-subsets-20261210-v1'
    old_targets=PROJECT/'data'/old.name/'targets.parquet';subset_plans=PROJECT/'data'/subset.name/'plans.parquet'
    os=json.loads((old/'summary.json').read_text());ss=json.loads((subset/'summary.json').read_text())
    assert digest(old_targets)==os['private_targets_sha256']
    assert digest(subset_plans)==ss['private_plan_sha256']
    for study in (old,subset):
        manifest=json.loads((study/'manifest.json').read_text())
        for name,pin in manifest['files_sha256'].items():assert digest(study/name)==pin
    model=CostModel(add_exchange_fees=True)
    assert asdict(model)==json.loads((old/'protocol.json').read_text())['costs']
    benchmark_path=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
    panel=PROJECT/'data/causal-adjusted-quotes-20261210-v1'
    files=[old_targets,subset_plans,old/'manifest.json',old/'summary.json',subset/'manifest.json',subset/'summary.json',
        old/'daily.csv',subset/'daily.csv',old/'decisions.csv',subset/'decisions.csv',benchmark_path,panel/'manifest.json',
        Path(__file__),Path(__file__).with_name('study_adjusted_weekly.py'),Path(cost_source.__file__),Path(limit_source.__file__)]
    pins={str(p):digest(p) for p in files}
    protocol=dict(scope='Frozen orders replay, not a strategy experiment',arms=ARMS,first='2020-01-02',last='2024-12-31',capital_cny=1e9,
        training=False,optimization=False,signal_search=False,holdout_accessed=False,reserved_partitions_opened=0,
        targets='Read original parquet weights only; never recompute scores/weights. Retain_actual reconstructs the complete actual prior account.',
        execution='Immutable market_inputs/daily_market/execute_funded, frozen prior-close adjusted share quantities and original capacity/fees',
        source_pins=pins,costs=asdict(model),attribution='Stock overnight+intraday reference-proxy P&L minus stock fee components under the original cost formula; not physical shareholder entitlement cashflows',
        public_output='Aggregate audit/ledger only; security-level holdings/P&L stay private')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    frames=[pd.read_parquet(old_targets,filters=[('strategy','in',list(ARMS[:3]))]),
        pd.read_parquet(subset_plans,columns=['trade_date','strategy','security_id','target_weight'],filters=[('strategy','in',list(ARMS[3:]))])]
    target_table=pd.concat(frames,ignore_index=True);target_table['trade_date']=target_table.trade_date.astype(str)
    assert not target_table.duplicated(['trade_date','strategy','security_id']).any()
    assert target_table.target_weight.ge(0).all() and np.isfinite(target_table.target_weight).all()
    target_book={(day,arm):g.set_index('security_id',verify_integrity=True).target_weight for (day,arm),g in target_table.groupby(['trade_date','strategy'])}
    statuses={}
    for study,arms in [(old,ARMS[:3]),(subset,ARMS[3:])]:
        t=pd.read_csv(study/'decisions.csv');t=t.loc[t.strategy.isin(arms)]
        statuses.update({(r.trade_date,r.strategy):r.status for r in t.itertuples(index=False)})
    basket=pd.read_parquet(benchmark_path);basket=basket.loc[basket.trade_date.between('2020-01-01','2024-12-31')]
    refs={d:g.set_index('security_id').benchmark_weight for d,g in basket.groupby('trade_date')};dates=sorted(refs)
    for arm in ARMS:assert sorted(d for d,a in target_book if a==arm)==dates
    assert set(target_book)==set(statuses)
    assert target_table.groupby(['trade_date','strategy']).target_weight.sum().le(1+1e-6).all()
    ids=pd.Index(sorted(basket.security_id.unique()));assert target_table.security_id.isin(ids).all()
    data,grids,quote_pins=market_inputs(panel,ids);pins.update(quote_pins)
    quotes={d:g for d,g in data.groupby('trade_date')};calendar=pd.Index(sorted(quotes))
    expected=pd.concat([pd.read_csv(old/'daily.csv').loc[lambda d:d.strategy.isin(ARMS[:3])],
        pd.read_csv(subset/'daily.csv').loc[lambda d:d.strategy.isin(ARMS[3:])]],ignore_index=True)
    assert sorted(expected.trade_date.unique())==list(calendar[(calendar>=dates[0])&(calendar<='2024-12-31')])
    holds={arm:np.zeros(len(ids)) for arm in ARMS};cash=dict.fromkeys(ARMS,1e9);ledger=[];execution=[]
    plan_writer=pnl_writer=None;max_fee_error=max_pnl_error=0.
    try:
        for day in calendar[(calendar>=dates[0])&(calendar<='2024-12-31')]:
            over,intra,buy_allowed,sell_allowed,observed_cap,missing=daily_market(quotes[day],ids)
            stamp=calendar[calendar.get_loc(day)-1]
            adv=grids['adv'].loc[stamp].reindex(ids).fillna(0).to_numpy(float);vol=grids['volatility'].loc[stamp].reindex(ids).to_numpy(float)
            capacity=np.minimum(.05*adv,observed_cap)
            if day in refs:present=ids.isin(refs[day].index)
            for arm in ARMS:
                prior=holds[arm];prior_stock=float(prior.sum());prior_cash=float(cash[arm]);prev=prior_stock+prior_cash
                current=prior/prev;missing_weight=prior[missing].sum()/prev;holding=prior*over;opening_stock=float(holding.sum())
                before_trade=holding.copy();open_nav=opening_stock+cash[arm]
                buys=sells=np.zeros(len(ids));fees=np.zeros(5);trade_target=np.zeros(len(ids));diagnostics={}
                if day in refs:
                    frozen_weights=target_book[(day,arm)].reindex(ids).fillna(0).to_numpy(float)
                    retain=statuses[(day,arm)].endswith('_retain_actual')
                    if retain:frozen_weights=current.copy()
                    trade_target=frozen_weights*prev*over/open_nav
                    if retain:trade_target=holding/open_nav
                    holding,cash[arm],buys,sells,fees=execute_funded(holding,cash[arm],trade_target,buy_allowed,sell_allowed,capacity,adv,vol,day=day,model=model,diagnostics=diagnostics)
                    b=refs[day].reindex(ids).fillna(0).to_numpy(float);bo=b*over;bo/=bo.sum()
                    support=(b>0)|(prior>0)|(holding>0)|(frozen_weights>0);j=np.flatnonzero(support)
                    plan=pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=ids[j],benchmark_weight=b[j],current_weight=current[j],
                        target_weight=frozen_weights[j],postfill_weight=holding[j]/(holding.sum()+cash[arm]),benchmark_open_weight=bo[j],
                        current_open_weight=before_trade[j]/open_nav,buy_cny=buys[j],sell_cny=sells[j],outside=b[j]==0,
                        prior_nav_cny=prev,postfill_nav_cny=holding.sum()+cash[arm],target_source_status=statuses[(day,arm)]))
                    table=pa.Table.from_pandas(plan,preserve_index=False)
                    if plan_writer is None:plan_writer=pq.ParquetWriter(private/'plans.parquet',table.schema,compression='zstd')
                    plan_writer.write_table(table)
                    execution.append(dict(trade_date=day,strategy=arm,source_status=statuses[(day,arm)],**diagnostics))
                stamp_bp,transfer_bp=public_rates(day);valid,impact=impact_terms(adv,vol,model);traded=buys+sells
                parts=np.column_stack([traded*model.effective_commission_bp(day)/1e4,sells*stamp_bp/1e4,
                    traded*transfer_bp/1e4,traded*model.half_spread_bp/1e4,impact*(buys**1.5+sells**1.5)])
                fee_error=float(np.max(np.abs(parts.sum(axis=0)-fees)));max_fee_error=max(max_fee_error,fee_error)
                if fee_error>.01:raise AssertionError('Asset fee decomposition does not match frozen aggregate fees')
                asset_fee=parts.sum(axis=1);post_stock=float(holding.sum());post_cash=float(cash[arm])
                overnight=before_trade-prior;intraday=holding*(intra-1);holds[arm]=holding*intra;close_stock=float(holds[arm].sum());nav=close_stock+cash[arm]
                asset_net=overnight+intraday-asset_fee;pnl_error=float(abs(asset_net.sum()-(nav-prev)));max_pnl_error=max(max_pnl_error,pnl_error)
                if pnl_error>.01:raise AssertionError('Stock P&L does not reconcile to account')
                support=(prior>0)|(holding>0)|(holds[arm]>0)|(traded>0);j=np.flatnonzero(support)
                pnl=pd.DataFrame(dict(trade_date=day,strategy=arm,security_id=ids[j],prior_close_stock_cny=prior[j],opening_stock_cny=before_trade[j],
                    postfill_stock_cny=holding[j],close_stock_cny=holds[arm][j],close_weight=holds[arm][j]/nav,buy_cny=buys[j],sell_cny=sells[j],
                    overnight_pnl_cny=overnight[j],intraday_pnl_cny=intraday[j],commission_cny=parts[j,0],stamp_cny=parts[j,1],transfer_cny=parts[j,2],
                    spread_cny=parts[j,3],impact_cny=parts[j,4],total_fees_cny=asset_fee[j],net_proxy_pnl_cny=asset_net[j]))
                table=pa.Table.from_pandas(pnl,preserve_index=False)
                if pnl_writer is None:pnl_writer=pq.ParquetWriter(private/'daily_stock_pnl.parquet',table.schema,compression='zstd')
                pnl_writer.write_table(table)
                fee_cny=float(fees.sum());buy_cny=float(buys.sum());sell_cny=float(sells.sum())
                ledger.append(dict(trade_date=day,strategy=arm,nav=nav,net_return=nav/prev-1,prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,
                    opening_stock_cny=opening_stock,buy_cny=buy_cny,sell_cny=sell_cny,fees_cny=fee_cny,post_trade_stock_cny=post_stock,
                    post_trade_cash_cny=post_cash,close_stock_cny=close_stock,overnight_pnl_cny=opening_stock-prior_stock,intraday_pnl_cny=close_stock-post_stock,
                    turnover_one_way=(buy_cny+sell_cny)/prev/2,cost_fraction=fee_cny/prev,cash_weight=cash[arm]/nav,
                    outside_weight=holds[arm][~present].sum()/nav,missing_held_return_weight=missing_weight))
            if calendar.get_loc(day)%100==0:print(day,flush=True)
    finally:
        if plan_writer:plan_writer.close()
        if pnl_writer:pnl_writer.close()
    pd.DataFrame(ledger).to_csv(args.output/'daily.csv',index=False);pd.DataFrame(execution).to_csv(args.output/'execution.csv',index=False)
    actual=pd.read_csv(args.output/'daily.csv');keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(actual[expected.columns].sort_values(keys).reset_index(drop=True),expected.sort_values(keys).reset_index(drop=True),check_exact=True)
    for path,value in pins.items():assert digest(Path(path))==value,'Source changed: '+path
    report=dict(passed=True,scope='Fixed-target holdings replay, no training or optimization',holdout_accessed=False,
        all_five_frozen_accounts_daily_exact=True,accounts=5,days=actual.trade_date.nunique(),daily_rows=len(actual),decision_accounts=len(execution),
        max_fee_decomposition_error_cny=max_fee_error,max_stock_pnl_reconciliation_error_cny=max_pnl_error,
        source_pins=pins,private_files_sha256={p.name:digest(p) for p in private.iterdir() if p.is_file()},
        public_files_sha256={p.name:digest(p) for p in args.output.iterdir() if p.is_file()})
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.output/'manifest.json').write_text(json.dumps(dict(protocol='frozen_actual_holdings_replay_v1',validated=True,holdout_accessed=False,
        files_sha256={p.name:digest(p) for p in args.output.iterdir() if p.is_file()}),indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('sha256') and k!='source_pins'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=PROJECT/'analysis/csi1000-holdings-replay-20261210-v1');run(p.parse_args())
