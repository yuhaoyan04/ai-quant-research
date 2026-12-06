"""Complete70 comparisons, borrowing-scale attribution and funding diagnostics."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,verify_cached_bundle,freeze_plan
from analyze_strategy_v63 import summary,risk_attribution,load_benchmarks

BASE=ROOT/'data/processed/a_share_strategy_v64'


def analyze():
    s=Path(json.loads((BASE/'active_snapshot.json').read_text())['path'])
    plan=json.loads((s/'experiment_plan.json').read_text());status=json.loads((s/'all_status.json').read_text())
    specs={r['id']:r for r in plan['specs']};rows=status['results']
    assert len(specs)==len(rows)==status['planned']==status['finished']==70
    assert {r['id'] for r in rows}==set(specs) and len({r['id'] for r in rows})==70
    assert all(r['status']=='SIGNED_ACCOUNT_AND_FINANCING_AUDITED' for r in rows)
    deps=json.loads((s/'execution_input_dependencies.json').read_text())
    for name,sha in deps['files'].items():assert digest(ROOT/name)==sha,name
    load_benchmarks()
    def check(row):
        p=s/'accounts'/row['id'];receipt=json.loads((p/'receipt.json').read_text())
        assert receipt['spec']==specs[row['id']] and receipt['result']==row['result']
        assert receipt['snapshot_sha256']==digest(s/'snapshot.json')
        assert receipt['source_sha256']==digest(ROOT/'scripts/replay_capacity_engine_v64.py')
        a=json.loads((p/'physical_accounting_acceptance.json').read_text())
        assert a==row['accounting_audit'] and a['receipt_sha256']==digest(p/'receipt.json')
        assert a['source_sha256']==digest(ROOT/'scripts/audit_strategy_account_v64.py') and a['lagged_scale_checked']
        assert not a['broker_inventory_verified']
        verify_cached_bundle(p,receipt)
        n=pd.read_parquet(p/'nav.parquet');f=pd.read_parquet(p/'borrow_positions.parquet')
        assert str(n.trade_date.max())<'2025-01-01'
        prior=n.nav.shift().fillna(1e8)
        fine={} if f.empty else f.groupby('trade_date').late_fee.sum().to_dict()
        extra=dict(annual_late_nav_cost=float((n.trade_date.map(fine).fillna(0)/prior).mean()*252),
            beta_cap_relaxed_fraction=0.,optimizer_positive_names=0.,
            annual_borrow_nav_cost=float((n.borrow_fee/prior).mean()*252),
            mean_abs_net=float(n.net_exposure.iloc[20:].abs().mean()),max_abs_net=float(n.net_exposure.abs().max()),
            mean_free_cash_ratio=float((n.free_cash/n.nav).iloc[20:].mean()),**risk_attribution(n))
        return dict(id=row['id'],receipt_sha256=digest(p/'receipt.json'),audit_sha256=digest(p/'physical_accounting_acceptance.json'),
            files_checked=len(receipt['files']),short_fills_checked=a['borrow_capacity_checks'],extra=extra)
    with ThreadPoolExecutor(max_workers=8) as pool:checked=list(pool.map(check,rows))
    f=pd.DataFrame([r['result'] for r in rows]).merge(pd.DataFrame([dict(id=r['id'],**r['extra']) for r in checked]),on='id',validate='one_to_one')
    folder=s/'analysis';folder.mkdir(exist_ok=True)
    f.sort_values('id').to_csv(folder/'all_accounts.csv',index=False)
    summary(f,['holding','variant','label']).to_csv(folder/'module_summary.csv',index=False)
    base=f.loc[f.holding.eq('proximal100')&f.variant.eq('unbounded_control')].set_index(['label','cut'])
    pairs=[]
    for r in f.loc[f.holding.eq('proximal100')&~f.variant.eq('unbounded_control')].to_dict('records'):
        b=base.loc[r['label'],r['cut']]
        pairs.append(dict(**r,control_id=b['id'],delta_sharpe=r['sharpe']-b['sharpe'],delta_gross=r['mean_gross']-b['mean_gross']))
    pd.DataFrame(pairs).to_csv(folder/'paired_accounts.csv',index=False)
    freeze_plan(folder/'acceptance.json',dict(status='COMPLETE_70_BORROW_SCALE_SCENARIOS_AUDITED',accounts=70,
        ledger_hashes=sum(r['files_checked'] for r in checked),short_fills_checked=sum(r['short_fills_checked'] for r in checked),account_receipts=checked,
        files={p.name:digest(p) for p in folder.glob('*.csv')},plan_sha256=digest(s/'experiment_plan.json'),journal_sha256=digest(s/'all_status.json'),
        source_sha256=digest(__file__),holdout_accessed=False,historical_broker_inventory_observed=False,
        guaranteed_live_borrowability=False,independent_validation=False,overlapping_folds_are_not_independent=True))
    print('Accepted70 borrow-scale accounts',flush=True)


if __name__=='__main__':analyze()
