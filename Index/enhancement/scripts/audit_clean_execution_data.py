"""Audit frozen development orders and carried marks without inspecting strategy performance."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.data_release import require_native_release
from index_build.execution_costs import CostModel,public_rates
from index_build.retrospective import cost_project_target
from index_build.sources import digest
from index_build.weekly_enhancement import risk_bound
from index_paths import ENHANCEMENT
from bind_clean_inputs import checked_manifest
from build_clean_features import write
from study_index_execution import replay


SPEC=ENHANCEMENT/'config/native-execution-data-audit-20261208.json'


def audit(root,output):
    if output.exists():raise ValueError('Use a new immutable execution-data audit directory')
    base=root/'portfolio-inputs';data=require_native_release(root/'features',base)
    cfg=json.loads(SPEC.read_text());parent=checked_manifest(base);output.mkdir(parents=True)
    contexts=[];fit_audits=[];prediction_audits=[];model_lineage={}
    for label in cfg['labels']:
        folder=root/f'{label}-models-v2';m=checked_manifest(folder)
        if (m['label_target']!=label or m['parent_manifest_sha256']!=digest(base/'manifest.json')
                or m['training_dataset_sha256']!=data['component_manifests']['features']):
            raise ValueError('A model does not belong to this sealed input release')
        protocol=json.loads((folder/'fit_protocol.json').read_text())
        if not protocol['native_v60_inputs'] or protocol['label_target']!=label:raise ValueError('Legacy or wrong-label predictions')
        fits=pd.read_csv(folder/'annual_fit_audit.csv');predictions=pd.read_csv(folder/'prediction_audit.csv')
        if len(fits)!=10 or not fits.last_label_known.lt(fits.fit_date).all():raise ValueError('Incomplete or leaking annual fits')
        for col in ['max_feature_available','static_prediction_available_date','rolling_prediction_available_date']:
            if not predictions[col].lt(predictions.trade_date).all():raise ValueError('Unavailable prediction input')
        for path,expected in m['models'].items():
            if digest(folder/path)!=expected:raise ValueError('A fitted model changed')
        f=pd.read_parquet(folder/'contexts.parquet');expected={f'aim_{label}_{n}' for n in cfg['models']}
        if set(c for c in f if c.startswith('aim_'))!=expected:raise ValueError('Incomplete or extra target variants')
        contexts.append(f);fit_audits.append(fits.assign(label=label));prediction_audits.append(predictions.assign(label=label))
        model_lineage[label]=dict(manifest_sha256=digest(folder/'manifest.json'),fit_protocol_sha256=digest(folder/'fit_protocol.json'),
                                  models=m['models'])
    context=contexts[0]
    common=[c for c in context if not c.startswith('aim_')]
    pd.testing.assert_frame_equal(context[common],contexts[1][common])
    for name in contexts[1]:
        if name.startswith('aim_'):context[name]=contexts[1][name]
    by_date=dict(iter(context.groupby('trade_date',sort=True)))
    raw=pd.read_parquet(base/'market.parquet');market=dict(iter(raw.groupby('trade_date',sort=True)))
    official=pd.read_csv(base/'official.csv').set_index('trade_date').total_return_daily_return
    if raw.trade_date.max()>'2024-12-31' or official.index.max()>'2024-12-31':raise ValueError('Test outcomes forbidden')
    delistings=pd.read_csv(base/'delistings.csv');zero=dict(zip(delistings.security_id,delistings.delisting_date,strict=True))
    variants=[f'{label}_{model}' for label in cfg['labels'] for model in cfg['models']]
    stubs=pd.concat([context[['trade_date','security_id','benchmark_weight']].rename(columns={'benchmark_weight':'target_weight'}).assign(strategy=name)
                    for name in ['passive_weekly',*variants]],ignore_index=True)
    cost_model=CostModel(add_exchange_fees=True);books=[];targets=[]
    write(output/'protocol.json',dict(spec_sha256=digest(SPEC),data_release_sha256=digest(root/'release.json'),
        data_component_manifests=data['component_manifests'],variants=variants,model_lineage=model_lineage,
        strategy_performance_inspected=False,holdout_accessed=False,implementation_sha256=digest(Path(__file__))))

    def target(day,name,holding,cash,instruments):
        f=by_date[day];ids=pd.Index(f.security_id);pos=instruments.get_indexer(ids)
        b=f.benchmark_weight.to_numpy();industry=f.industry.to_numpy();h=industry[:,None]==np.unique(industry)
        beta=f.raw_beta.to_numpy();d=f.specific_variance.to_numpy();root_factor=f[[c for c in f if c.startswith('slow_root_')]].to_numpy().T
        nav=holding.sum()+cash
        if name=='passive_weekly':w,status=b,'passive'
        else:
            aim=risk_bound(f[f'aim_{name}'].to_numpy(),b,h,beta,root_factor,d)
            quotes=market[day].set_index('security_id').reindex(ids)
            adv=quotes.prior_adv.to_numpy();vol=quotes.prior_volatility.to_numpy()
            intended=np.abs(b+aim-holding[pos]/nav)*nav
            participation=np.divide(intended,adv,out=np.zeros(len(b)),where=np.isfinite(adv)&(adv>0))
            stamp,transfer=public_rates(day)
            unit=(cost_model.effective_commission_bp(day)+cost_model.half_spread_bp+transfer+stamp/2)/1e4
            unit=unit+cost_model.impact_coefficient*np.nan_to_num(vol,nan=0)*np.sqrt(participation)
            w,status=cost_project_target(b,aim,holding[pos]/nav,h,beta,root_factor,d,unit,
                retention_bp=cfg['retention_bp'],risk_cap=cfg['annual_risk_cap'])
        a=w-b
        targets.append(dict(trade_date=day,strategy=name,status=status,
            predicted_te=float(np.sqrt(252*(np.square(root_factor@a).sum()+d@a**2))),active_share=float(np.abs(a).sum()/2)))
        books.append(pd.DataFrame(dict(trade_date=day,strategy=name,security_id=ids,target_weight=w)))
        full=np.zeros(len(instruments));full[pos]=w;return full

    # The ledger needs account values for sizing. No return/Sharpe table is read, selected or published.
    try:
        daily=replay(stubs,market,official,'open',0,cost_model=cost_model,prior_close_sizing=True,
                     capital_cny=cfg['capital_cny'],target_builder=target,delisting_zero_marks=zero)
    except Exception as error:
        write(output/'failure.json',dict(error=str(error),holdout_accessed=False,strategy_performance_inspected=False))
        if targets:pd.DataFrame(targets).to_csv(output/'partial_target_audit.csv',index=False)
        raise
    if (daily.missing_weight.max()!=0 or daily.cash_cny.min()<0
            or not daily.groupby('strategy').size().eq(1212).all()):raise ValueError('Incomplete account/mark coverage')
    audit_frame=pd.DataFrame(targets)
    if audit_frame.predicted_te.max()>.008+1e-7 or audit_frame.active_share.max()>.05+1e-7:raise ValueError('Invalid target risk')
    pd.concat(books,ignore_index=True).to_parquet(output/'frozen_targets.parquet',index=False)
    audit_frame.to_csv(output/'target_audit.csv',index=False)
    pd.concat(fit_audits,ignore_index=True).to_csv(output/'annual_fit_audit.csv',index=False)
    pd.concat(prediction_audits,ignore_index=True).to_csv(output/'prediction_audit.csv',index=False)
    daily[['trade_date','strategy','missing_weight','missing_fill_quote_fraction']].to_csv(output/'valuation_coverage.csv',index=False)
    write(output/'receipt.json',dict(scope='frozen_development_execution_data_audit',holdout_accessed=False,
        strategy_performance_inspected=False,development_account_values_computed=True,
        frozen_variants=variants,all_planned_variants_completed=True,failed_variants_excluded=False,
        order_clock_verified=True,carried_valuations_verified=True,unverified_held_marks=0,
        first_development_date=daily.trade_date.min(),last_development_date=daily.trade_date.max(),
        data_component_manifests=data['component_manifests'],target_dates=257,return_sessions_per_variant=1212,
        frozen_targets_sha256=digest(output/'frozen_targets.parquet'),model_lineage=model_lineage,
        formal_trading_admission=False,physical_entitlement_ledger=False,
        final_test_allowed=False,test_data_remain_sealed=True))
    write(output/'manifest.json',dict(scope='development_data_coverage_only',holdout_accessed=False,
        files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print(f'Development data coverage: all {len(variants)} active variants and passive completed, no unverified held mark; no performance inspected',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();audit(a.root,a.output)
