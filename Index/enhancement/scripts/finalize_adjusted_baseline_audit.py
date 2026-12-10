"""Finalize bounded replication metadata and independently check saved interfaces."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from index_build.sources import digest

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def run(public,private):
    daily=pd.read_csv(public/'daily.csv')
    arms=sorted(daily.variant.unique())
    assert daily.trade_date.min()=='2014-10-31' and daily.trade_date.max()=='2024-12-31'
    assert not daily.duplicated(['variant','trade_date']).any()
    expected=daily.trade_date.nunique()-1
    for _,f in daily.groupby('variant'):
        assert len(f)==expected+1
        assert f.loc[f.trade_date.gt('2014-10-31'),['price_return','total_return','official_price_return','official_total_return']].notna().all().all()
        assert np.allclose(f.iloc[0][['price_nav','total_nav','official_price_nav','official_total_nav']].astype(float),100.)
    book=pd.read_parquet(private/'weekly_benchmark.parquet')
    targets=pd.read_parquet(private/'event_targets.parquet')
    for frame,keys,column in [(book,['trade_date'],'benchmark_weight'),(targets,['variant','effective_date'],'target_weight')]:
        assert frame.trade_date.max()<='2024-12-31' if 'trade_date' in frame else frame.effective_date.max()<='2024-12-31'
        assert np.isfinite(frame[column]).all() and frame[column].gt(0).all()
        grouped=frame.groupby(keys)[column].agg(['sum','size'])
        assert grouped['size'].eq(1000).all() and np.allclose(grouped['sum'],1.,atol=1e-10)
        assert not frame.duplicated([*keys,'instrument_id']).any()
    annual_gap=[]
    for (name,year),g in daily.assign(year=daily.trade_date.str[:4]).groupby(['variant','year']):
        for basis in ['price','total']:
            gross=(1+g[f'{basis}_return'].dropna()).prod();official=(1+g[f'official_{basis}_return'].dropna()).prod()
            annual_gap.append(dict(variant=name,year=year,basis=basis,replicated_return=gross-1,official_return=official-1,nav_gap_pp=(gross-official)*100,geometric_excess=gross/official-1))
    pd.DataFrame(annual_gap).to_csv(public/'annual_return_gaps.csv',index=False)
    archive=Path(__file__).resolve().parents[1]/'data/inception/20261125'
    snapshots=pd.read_parquet(archive/'complete_weight_snapshots.parquet',filters=[('index_code','=','000852'),('weight_as_of','<=','2024-12-31')])
    snapshot_members={d:set(g.instrument_id) for d,g in snapshots.groupby('weight_as_of')}
    target_members={(v,d):set(g.instrument_id) for (v,d),g in targets.groupby(['variant','effective_date'])}
    diagnostic=[]
    worst=daily.assign(absolute_error=daily.total_active.abs()).sort_values('absolute_error',ascending=False).groupby('variant').head(10)
    for row in worst.itertuples(index=False):
        members=target_members[(row.variant,row.last_update)]
        earlier=[d for d in snapshot_members if d<=row.trade_date];later=[d for d in snapshot_members if d>=row.trade_date]
        before=max(earlier) if earlier else None;after=min(later) if later else None
        diagnostic.append(dict(variant=row.variant,trade_date=row.trade_date,active_total_bp=row.total_active*1e4,last_update=row.last_update,update_type=row.update_type,anchor_type=targets.loc[targets.variant.eq(row.variant)&targets.effective_date.eq(row.last_update),'source'].iloc[0],same_day_snapshot=row.trade_date in snapshot_members,same_day_overlap=None if row.trade_date not in snapshot_members else len(members&snapshot_members[row.trade_date]),prior_snapshot_date=before,prior_snapshot_overlap=None if before is None else len(members&snapshot_members[before]),next_snapshot_date=after,next_snapshot_overlap=None if after is None else len(members&snapshot_members[after]),snapshot_comparison='different dates are diagnostic checks, not evidence of same-day availability'))
    pd.DataFrame(diagnostic).to_csv(public/'largest_error_context.csv',index=False)
    attribution=daily.dropna(subset=['total_active']).assign(squared_error=lambda f:f.total_active**2).groupby(['variant','last_update','update_type']).agg(days=('trade_date','size'),squared_error=('squared_error','sum'),mean_error=('total_active','mean')).reset_index()
    attribution.to_csv(public/'error_attribution.csv',index=False)
    pair=daily.pivot(index='trade_date',columns='variant',values='total_active').dropna()
    changed=pair.early_rule_assisted.sub(pair.corrected_events).abs().gt(1e-12)
    rolling=pd.read_csv(public/'rolling_te.csv').dropna()
    records=[]
    for name,g in rolling.groupby('variant'):
        records.append(dict(variant=name,rolling63_min=g.rolling_te.min(),rolling63_median=g.rolling_te.median(),rolling63_p95=g.rolling_te.quantile(.95),rolling63_max=g.rolling_te.max(),rolling63_max_day=g.loc[g.rolling_te.idxmax(),'trade_date']))
    pd.DataFrame(records).to_csv(public/'rolling_te_summary.csv',index=False)
    pair.loc[changed].assign(abs_error_reduction_bp=(pair.corrected_events.abs()-pair.early_rule_assisted.abs())*1e4).to_csv(public/'early_mechanism_paired_days.csv')
    inferred=pd.read_csv(private/'early_membership_checks.csv').rule_inferred_date.sum()
    protocol=json.loads((public/'protocol.json').read_text())
    protocol.update(completed_variants=arms,failed_candidates=json.loads((public/'failed_candidates.json').read_text()),
       early_membership_definition='independent provider intervals plus methodology exclusion inference; original early official annex not recovered',
       sealed_scope='No 2025–2026 individual-stock return or strategy return input accessed; public official index reference rows were decoded in earlier failed runs; final run parses numeric reference values only through 2024')
    dump(public/'protocol.json',protocol)
    dump(public/'interface_validation.json',dict(expected_returns_per_arm=expected,completed_variants=arms,
        weekly_target_dates=book.trade_date.nunique(),all_target_baskets_have_1000_unique_positive_finite_weights=True,
        all_target_sums_equal_one=True,official_and_replica_start_nav=100.,early_rule_inferred_security_dates=int(inferred),
        private_interface_sha256={p.name:digest(p) for p in [private/'weekly_benchmark.parquet',private/'event_targets.parquet']},
        validator_sha256=digest(Path(__file__))))
    summary=json.loads((public/'summary.json').read_text())
    summary.update(completed_variants=arms,failed_candidates=protocol['failed_candidates'],
        early_rule_inferred_security_dates=int(inferred),early_original_official_annex_recovered=False,
        sealed_scope=protocol['sealed_scope'],early_mechanism_changed_days=int(changed.sum()),
        early_mechanism_first_changed=None if not changed.any() else pair.index[changed][0],
        early_mechanism_last_changed=None if not changed.any() else pair.index[changed][-1],
        early_mechanism_squared_error_reduction=float(1-pair.early_rule_assisted.pow(2).sum()/pair.corrected_events.pow(2).sum()))
    summary['outputs_sha256']={p.name:digest(p) for p in public.glob('*') if p.is_file() and p.name!='summary.json'}
    dump(public/'summary.json',summary)
    print(json.dumps(dict(expected_returns=expected,arms=arms,weekly_dates=book.trade_date.nunique()),indent=2))

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
