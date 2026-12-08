"""Evaluate frozen native strategies only after data sealing; reserved outcomes stay closed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.data_release import final_test_decision
from index_build.execution_costs import CostModel
from index_build.retrospective import paired_metrics
from index_build.sources import digest
from index_paths import INDEX,ENHANCEMENT
from bind_clean_inputs import checked_manifest
from build_clean_features import write
from study_index_execution import replay


SPEC=ENHANCEMENT/'config/native-development-evaluation-20261208.json'
LEGACY=ENHANCEMENT/'analysis/csi1000-development-evidence-v3'


def combine(current,filename):
    old=pd.read_csv(LEGACY/filename)
    if old.trade_date.max()>'2024-12-31' or current.trade_date.max()>'2024-12-31':raise ValueError('Reserved outcomes forbidden')
    shared=set(old.strategy)&set(current.strategy)
    if shared!={'passive_weekly'}:raise ValueError('Unexpected current/legacy strategy overlap')
    a=old.loc[old.strategy.eq('passive_weekly')].set_index('trade_date').net_return
    b=current.loc[current.strategy.eq('passive_weekly')].set_index('trade_date').net_return
    pd.testing.assert_index_equal(a.index,b.index);np.testing.assert_allclose(a,b,atol=2e-12,rtol=0)
    return pd.concat([old.loc[~old.strategy.isin(shared)],current],ignore_index=True).sort_values(['trade_date','strategy'])


def evaluate(root,output,activate=False):
    if output.exists():raise ValueError('Use a new immutable evaluation directory')
    cfg=json.loads(SPEC.read_text());data=json.loads((root/'release.json').read_text())
    execution=root/'execution-audit';checked_manifest(execution);orders=json.loads((execution/'receipt.json').read_text())
    if (not data['research_inputs_sealed'] or not orders['carried_valuations_verified'] or orders['unverified_held_marks']!=0
            or orders['data_component_manifests']!=data['component_manifests']):raise ValueError('Data must be sealed first')
    if orders['frozen_variants']!=cfg['current_candidates']:raise ValueError('Frozen candidate family changed')
    checked_manifest(LEGACY);output.mkdir(parents=True)
    write(output/'protocol.json',dict(**cfg,spec_sha256=digest(SPEC),data_release_sha256=digest(root/'release.json'),
        frozen_orders_receipt_sha256=digest(execution/'receipt.json'),implementation_sha256=digest(Path(__file__)),
        data_component_manifests=data['component_manifests']))
    base=root/'portfolio-inputs';checked_manifest(base)
    raw=pd.read_parquet(base/'market.parquet');market=dict(iter(raw.groupby('trade_date',sort=True)))
    official=pd.read_csv(base/'official.csv').set_index('trade_date').total_return_daily_return
    if raw.trade_date.max()>'2024-12-31':raise ValueError('Reserved market outcomes forbidden')
    targets=pd.read_parquet(execution/'frozen_targets.parquet')
    if digest(execution/'frozen_targets.parquet')!=orders['frozen_targets_sha256']:raise ValueError('Frozen targets changed')
    delisted=pd.read_csv(base/'delistings.csv');zero=dict(zip(delisted.security_id,delisted.delisting_date,strict=True))
    current=replay(targets,market,official,'open',0,cost_model=CostModel(add_exchange_fees=True),
        prior_close_sizing=True,capital_cny=1e9,delisting_zero_marks=zero)
    if current.missing_weight.max()!=0:raise ValueError('The validated valuation path changed')
    current.to_csv(output/'current_daily.csv',index=False)
    union=combine(current,'all_daily.csv')
    if union.strategy.nunique()!=45:raise ValueError('All 44 candidates must be retained')
    windows={'development_2020_2021':('2020-01-01','2021-12-31'),
        'diagnostic_2022_2024':('2022-01-01','2024-12-31'),
        'all_viewed_2020_2024':('2020-01-01','2024-12-31'),
        **{f'year_{year}':(f'{year}-01-01',f'{year}-12-31') for year in range(2020,2025)}}
    tables={}
    for control,name in [('passive_weekly','metrics'),('cost_reference','incremental_old'),('smooth_calibrated_cost','incremental_previous')]:
        table=pd.concat([paired_metrics(union,control,start=first,end=last,label=label) for label,(first,last) in windows.items()])
        table.to_csv(output/f'{name}.csv',index=False);tables[name]=table
    official_arm=union.groupby('trade_date',as_index=False).official_return.first().rename(columns={'official_return':'net_return'})
    official_arm=official_arm.assign(strategy='official',turnover_one_way=0.,cost_fraction=0.)
    off=pd.concat([union,official_arm],ignore_index=True)
    pd.concat([paired_metrics(off,'official',start=a,end=z,label=k) for k,(a,z) in windows.items()]).to_csv(output/'official_metrics.csv',index=False)
    stressed=replay(targets,market,official,'open',0,cost_model=CostModel(add_exchange_fees=True,half_spread_bp=6,impact_coefficient=1),
        prior_close_sizing=True,capital_cny=1e9,delisting_zero_marks=zero)
    stressed.to_csv(output/'stress_current_daily.csv',index=False);all_stress=combine(stressed,'all_stress_daily.csv')
    stress=pd.concat([paired_metrics(all_stress,'passive_weekly',start=a,end=z,label=k) for k,(a,z) in windows.items()])
    stress.to_csv(output/'stress_metrics.csv',index=False)
    main='diagnostic_2022_2024';metrics=tables['metrics'];acceptance=[]
    for name in sorted(set(union.strategy)-{'passive_weekly'}):
        pooled=metrics.loc[metrics.strategy.eq(name)&metrics.window.eq(main)].iloc[0]
        years=metrics.loc[metrics.strategy.eq(name)&metrics.window.isin(['year_2022','year_2023','year_2024'])]
        latest=years.loc[years.window.eq('year_2024')].iloc[0]
        s=stress.loc[stress.strategy.eq(name)&stress.window.eq(main)].iloc[0]
        old=tables['incremental_old'].loc[lambda f:f.strategy.eq(name)&f.window.eq(main)].iloc[0]
        previous=tables['incremental_previous'].loc[lambda f:f.strategy.eq(name)&f.window.eq(main)].iloc[0]
        flags=dict(pooled_ir=bool(pooled.active_sharpe>=2),positive_years=bool(years.geometric_net_excess.gt(0).all()),
            positive_pooled_ci=bool(pooled.net_excess_ci_low>0),cost_stress=bool(s.active_sharpe>=1.5 and s.geometric_net_excess>0),
            latest_top5=bool(latest.top_five_zeroed_excess>0),
            incremental_old=bool(old.geometric_net_excess>0 and old.holm_p_within_this_experiment<=.05),
            incremental_previous=bool(previous.geometric_net_excess>0 and previous.holm_p_within_this_experiment<=.05))
        eligible=name in cfg['current_candidates'];passed=eligible and all(flags.values())
        acceptance.append(dict(strategy=name,**flags,current_data_eligible=eligible,development_passed=passed,
            active_sharpe=pooled.active_sharpe,geometric_net_excess=pooled.geometric_net_excess,
            latest_ir=latest.active_sharpe,old_holm_p=old.holm_p_within_this_experiment,previous_holm_p=previous.holm_p_within_this_experiment))
    accepted=pd.DataFrame(acceptance);accepted.to_csv(output/'acceptance.csv',index=False)
    passing=accepted.loc[accepted.development_passed,'strategy'].tolist()
    development=dict(development_gate_passed=bool(passing),passing_candidates=passing,
        data_component_manifests=data['component_manifests'],test_data_remain_sealed=True,test_access_authorized=False)
    write(output/'decision.json',development);decision=final_test_decision(data,development,orders)
    write(output/'final_test_gate.json',decision)
    selected=metrics.loc[metrics.window.eq('development_2020_2021')&metrics.strategy.isin(cfg['current_candidates'])]
    selected=selected.sort_values(['active_sharpe','strategy'],ascending=[False,True]).strategy.iloc[0]
    pooled=metrics.loc[metrics.window.eq(main)&metrics.strategy.isin(cfg['current_candidates'])]
    best=pooled.sort_values(['active_sharpe','strategy'],ascending=[False,True]).strategy.iloc[0]
    write(output/'summary.json',dict(scope=cfg['scope'],holdout_accessed=False,formal_trading_admission=False,
        current_candidates=cfg['current_candidates'],current_candidate_count=8,cumulative_candidate_count=44,
        legacy_candidates_are_current_data_eligible=False,selected_on_development=selected,exploratory_best_main=best,
        data_component_manifests=data['component_manifests'],development_gate_passed=bool(passing),passing_candidates=passing,
        final_test_gate=decision,test_data_remain_sealed=True,pristine_independent_holdout_claim=False,
        source_legacy_manifest_sha256=digest(LEGACY/'manifest.json'),
        source_data_seal_receipt_sha256=digest(root/'release.json'),frozen_targets_sha256=orders['frozen_targets_sha256']))
    write(output/'manifest.json',dict(scope='public_native_development_results',holdout_accessed=False,
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    if activate:
        path=ENHANCEMENT/'config/research-stage.json';stage=json.loads(path.read_text())
        stage.update(current_version_strategy_performance_evaluated=True,
            current_development_bundle=str(output.resolve().relative_to(INDEX)),current_development_manifest_sha256=digest(output/'manifest.json'),
            current_version_development_passed=bool(passing),final_test_gate=decision)
        write(path,stage)
    print(pooled[['strategy','active_sharpe','geometric_net_excess']].to_string(index=False),flush=True)
    print(json.dumps(decision),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--activate',action='store_true');a=p.parse_args();evaluate(a.root,a.output,a.activate)
