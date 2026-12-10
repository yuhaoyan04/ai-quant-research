"""One prespecified rank-scale mechanism follow-up using the immutable v3 engine."""
import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import study_alpha_allocation as engine
from index_build.retrospective import paired_metrics
from index_build.sources import digest

PROJECT=engine.PROJECT
NAME='csi1000-newrank-guarded-20261210-v2'
ALPHA_NAME='csi1000-rank-alpha-fixedscale-20261210-v2'


def run(output,parent):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True)
    original_public=PROJECT/'analysis/csi1000-causal-alpha-20261210-v1'
    original_private=PROJECT/'data/csi1000-causal-alpha-20261210-v1'
    original_manifest=json.loads((original_public/'manifest.json').read_text())
    scores=pd.read_parquet(original_private/'scores.parquet')
    if digest(original_private/'scores.parquet')!=original_manifest['scores_sha256']:raise AssertionError('Original alpha changed')
    weights=pd.read_csv(original_public/'causal_weights.csv')
    dates=sorted(scores.trade_date.astype(str).unique())
    warm=weights.loc[weights.training_weeks.lt(13),'trade_date'].tolist()
    if len(warm)!=15 or warm!=dates[:15]:raise AssertionError('Warm-up differs from original first 15 decisions')
    transformed=scores.copy()
    transformed['expected_alpha']=np.where(transformed.trade_date.astype(str).isin(warm),0.,.0025*transformed.causal_blend)
    if not np.isfinite(transformed.expected_alpha).all():raise AssertionError('Nonfinite transformed signal')
    pd.testing.assert_frame_equal(scores.drop(columns='expected_alpha'),transformed.drop(columns='expected_alpha'),check_exact=True)
    source_pin=digest(Path(__file__))
    pins={str(p):digest(p) for p in [Path(engine.__file__),Path(engine.__file__).with_name('guarded_impact_optimizer.py'),
        parent/'manifest.json',original_public/'manifest.json',original_public/'causal_weights.csv',
        PROJECT/'analysis/fresh-adjusted-risk-20261210-v5/manifest.json']}
    ap=PROJECT/'analysis'/ALPHA_NAME;dp=PROJECT/'data'/ALPHA_NAME
    ap.mkdir(exist_ok=False);dp.mkdir(exist_ok=False)
    transformed.to_parquet(dp/'scores.parquet',index=False)
    transform_protocol=dict(scope='One observed-development mechanism follow-up; not an unseen holdout',
        identity='expected_alpha=0 for original 15 warm-up decisions; otherwise .0025*frozen causal_blend; every other score/ID/date unchanged',
        fixed_scale=.0025,warmup_training_weeks=13,warmup_dates=warm,parent_scores_sha256=original_manifest['scores_sha256'],
        parent_manifest_sha256=digest(original_public/'manifest.json'),source_sha256=source_pin,all_other_columns_exact=True,
        reserved_partitions_opened=0)
    (ap/'protocol.json').write_text(json.dumps(transform_protocol,indent=2)+'\n')
    alpha_manifest=dict(protocol='derived_rank_scale_alpha_v1',scores_sha256=digest(dp/'scores.parquet'),
        basket_source_sha256=original_manifest['basket_source_sha256'],reserved_partitions_opened=0,
        parent_manifest_sha256=digest(original_public/'manifest.json'),files={'protocol.json':digest(ap/'protocol.json')})
    (ap/'manifest.json').write_text(json.dumps(alpha_manifest,indent=2)+'\n')
    protocol=dict(scope='Single prespecified follow-up after observing v3, development only',candidate='newrank_guarded',
        control='passive_weekly',paired_frozen_comparator='newalpha_guarded',first='2020-01-02',last='2024-12-31',capital_cny=1e9,
        hypothesis='Separate ranking signal strength from return-unit calibration after ranking IC exceeded calibrated-return IC; one candidate, no grid',
        signal_transform=transform_protocol,engine_runtime_arms=['passive_weekly','newalpha_guarded'],
        published_alias={'newalpha_guarded':'newrank_guarded'},
        runtime_override='Only immutable engine ARMS selection and derived alpha package path; price/solver/risk/cost functions unchanged',
        common_risk='fresh v5, value excluded; common legacy price beta; same SOC/cost/cash/budgets as frozen expected-alpha guarded',
        primary_multiplicity_family_size=7,combined_report='All six frozen active cells plus this one follow-up versus the same passive',
        windows=['2020-2024','2021-2024']+[str(y) for y in range(2020,2025)],
        training_or_parameter_search=False,holdout_accessed=False,formal_trading_admission=False,
        source_pins=pins,wrapper_source_sha256=source_pin,derived_alpha_manifest_sha256=digest(ap/'manifest.json'))
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Protocol locked:',output/'protocol.json',flush=True)
    work=PROJECT/'data'/NAME/'work';work.mkdir(parents=True,exist_ok=False)
    private_engine_output=work/(NAME+'-engine')
    args=SimpleNamespace(baseline=PROJECT/'data/csi1000-adjusted-baseline-20261210-v7',
        panel=PROJECT/'data/causal-adjusted-quotes-20261210-v1',alpha_package=dp,
        risk_package=PROJECT/'data/fresh-adjusted-risk-20261210-v5',output=private_engine_output)
    old_arms=engine.ARMS
    try:
        engine.ARMS=('passive_weekly','newalpha_guarded')
        engine.run(args)
    finally:engine.ARMS=old_arms
    for name in ['daily.csv','decisions.csv','execution_summary.csv','coverage.csv']:
        raw=(private_engine_output/name).read_text()
        (output/name).write_text(raw.replace('newalpha_guarded','newrank_guarded'))
    daily=pd.read_csv(output/'daily.csv');prior=pd.read_csv(parent/'daily.csv')
    keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(daily.loc[daily.strategy.eq('passive_weekly')].sort_values(keys).reset_index(drop=True),
        prior.loc[prior.strategy.eq('passive_weekly')].sort_values(keys).reset_index(drop=True),check_exact=True)
    combined=pd.concat([prior,daily.loc[daily.strategy.eq('newrank_guarded')]],ignore_index=True)
    if combined.duplicated(keys).any():raise AssertionError('Duplicate comparison paths')
    combined.to_csv(output/'combined_daily.csv',index=False)
    windows=[('development','2020-01-01','2024-12-31'),('post_warmup_2021_2024','2021-01-01','2024-12-31')]+[(str(y),f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)]
    metrics=pd.concat([paired_metrics(combined,'passive_weekly',start=a,end=b,label=label) for label,a,b in windows],ignore_index=True)
    metrics=metrics.rename(columns={'holm_p_within_this_experiment':'holm_p_all_seven_active'})
    metrics.to_csv(output/'combined_holm7_metrics.csv',index=False)
    metrics.loc[metrics.strategy.isin(['passive_weekly','newrank_guarded'])].to_csv(output/'metrics.csv',index=False)
    direct=[]
    for label,start,end in windows:
        wide=combined.loc[combined.trade_date.between(start,end)].pivot(index='trade_date',columns='strategy',values='net_return')
        a=wide.newrank_guarded.to_numpy();b=wide.newalpha_guarded.to_numpy();e=a-b;vol=e.std(ddof=1)*np.sqrt(252)
        direct.append(dict(window=label,days=len(wide),geometric_increment=np.expm1(252*(np.log1p(a)-np.log1p(b)).mean()),
            differential_te=vol,differential_sharpe=252*e.mean()/vol if vol else np.nan,scope='descriptive paired mechanism increment, no new independent holdout'))
    pd.DataFrame(direct).to_csv(output/'paired_vs_calibrated.csv',index=False)
    shutil.copyfile(private_engine_output/'comparison.png',output/'comparison.png')
    for path,value in pins.items():
        if digest(Path(path))!=value:raise AssertionError('Frozen source/result changed: '+path)
    if digest(Path(__file__))!=source_pin:raise AssertionError('Wrapper changed')
    summary=dict(holdout_accessed=False,wrapper_source_sha256=source_pin,engine_private_output=str(private_engine_output),
        engine_summary_sha256=digest(private_engine_output/'summary.json'),parent_manifest_sha256=digest(parent/'manifest.json'),
        passive_daily_exactly_equal=True,transform_identity_verified=True,frozen_source_pins=pins,
        output_sha256={p.name:digest(p) for p in output.iterdir() if p.is_file()})
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(metrics.loc[metrics.window.eq('development')].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=PROJECT/'analysis'/NAME)
    p.add_argument('--parent',type=Path,default=PROJECT/'analysis/csi1000-alpha-allocation-20261210-v3')
    a=p.parse_args();run(a.output,a.parent)
