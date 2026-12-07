"""Diagnose and compare a fixed set of improvements with immutable, bounded input caches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.execution_costs import CostModel, public_rates
from index_build.retrospective import cost_project_target, paired_metrics, expanding_variance_calibration
from index_build.sources import digest
from index_build.weekly_enhancement import risk_bound
from enhancement_families import active_weights, exposures_capped
from export_factor_covariance import loadings
from research_csi1000_optimizer import ranked
from study_frozen_scores import FIELDS, SOURCE, load_scores
from study_index_execution import market_data, replay
from study_retrospective_enhancement import FIRST, LAST, RISK, dated_risk, delisting_valuation_policy
from build_factor_risk import PROJECT, STOCKS
from sweep_index_enhancement import PANEL


SPEC = PROJECT / 'config/targeted-20261207.json'
OLD = PROJECT / 'analysis/csi1000-retrospective-enhancement-v6'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def prepare(baseline, output):
    if output.exists():
        raise ValueError('Choose a new immutable cache directory')
    output.mkdir(parents=True)
    files = [baseline / 'weekly_benchmark.parquet', SOURCE / 'manifest.json',
             RISK / 'manifest.json', RISK / 'factor_returns.csv',
             STOCKS / 'a_share_audited_research_v60/release.json', Path(__file__), SPEC]
    files += [RISK / f'stock_risk/{y}.parquet' for y in range(2019, 2025)]
    files += [STOCKS / 'daily_factors_amount_verified_v1' / f'daily/year={y}/data.parquet' for y in range(2019, 2025)]
    source_hashes = {str(p): digest(p) for p in files}
    write_json(output / 'preparation.json', dict(scope='bounded_2020_2024_inputs',
        holdout_accessed=False, source_sha256=source_hashes))
    release = json.loads(files[4].read_text())
    history = STOCKS / 'a_share_audited_research_v60/history.parquet'
    if digest(history) != release['files']['data/processed/a_share_audited_research_v60/history.parquet']:
        raise ValueError('Audited history differs from the release')
    calendar = pd.Index(pd.read_csv(PANEL / 'calendar.csv', dtype=str).trade_date)
    basket = pd.read_parquet(baseline / 'weekly_benchmark.parquet')
    basket = basket.loc[basket.trade_date.between(FIRST, LAST)]
    dates = sorted(basket.trade_date.unique())
    names, risks, covariance, risk_dates = dated_risk(dates, calendar, all_covariances=True)
    scores, score_manifest = load_scores(FIRST, LAST, verify_digest=True)
    signal_dates = {d: calendar[calendar.get_loc(d)-2] for d in dates}
    beta_frames = []
    for year in sorted({d[:4] for d in signal_dates.values()}):
        days = [pd.Timestamp(d).date() for d in set(signal_dates.values()) if d.startswith(year)]
        f = pd.read_parquet(STOCKS / 'daily_factors_amount_verified_v1' / f'daily/year={year}/data.parquet',
            columns=['trade_date','available_date','security_id','market_beta_60d'],
            filters=[('canonical_security_day','=',True),('trade_date','in',days)])
        f['trade_date'], f['available_date'] = f.trade_date.astype(str), f.available_date.astype(str)
        beta_frames.append(f)
    betas = {d: g.set_index('security_id', verify_integrity=True) for d,g in pd.concat(beta_frames).groupby('trade_date')}
    panels, coverage, weekly_scores = [], [], {}
    for day, block in basket.groupby('trade_date', sort=True):
        risk = risks[day].reindex(block.instrument_id)
        if risk.security_id.isna().any() or not risk.specific_variance_daily.gt(0).all():
            raise ValueError(f'Missing historical risk on {day}')
        ids, b = pd.Index(risk.security_id), block.benchmark_weight.to_numpy()
        stamp = signal_dates[day]
        s = scores.get(stamp, pd.DataFrame(columns=[*FIELDS,'available_date'])).reindex(ids)
        s = s[list(FIELDS)].where(s.available_date.lt(day), axis=0)
        minimum = float(s.notna().mean().min())
        xgb, _, rf, ridge = [ranked(s[k]) for k in FIELDS]
        week = pd.Timestamp(day).to_period('W-SUN')
        earlier = [w for w in weekly_scores if w < week]
        previous = weekly_scores[max(earlier)].reindex(ids).fillna(0).to_numpy() if earlier else xgb
        smooth = (xgb+previous)/2
        weekly_scores.setdefault(week, pd.Series(xgb,index=ids))
        h = risk.industry.to_numpy()[:,None] == np.asarray([n.removeprefix('industry_') for n in names if n.startswith('industry_')])
        raw = betas[stamp].reindex(ids)
        beta = raw.market_beta_60d.where(raw.available_date.lt(day))
        beta = beta.fillna(beta.median()).fillna(1.).to_numpy()
        row = pd.DataFrame(dict(trade_date=day,security_id=ids,instrument_id=block.instrument_id.to_numpy(),
            benchmark_weight=b,raw_beta=beta,industry=risk.industry.to_numpy(),
            specific_variance=risk.specific_variance_daily.to_numpy(),
            size=risk['size'].to_numpy(),value=risk['value'].to_numpy(),momentum=risk.momentum.to_numpy()))
        for label, score in [('tail',xgb),('smooth',smooth),('blend',(xgb+rf+ridge)/3)]:
            tail = np.sign(score)*np.maximum(np.abs(score)-.6,0)
            a = active_weights(tail,b,h.argmax(axis=1)) if minimum >= .8 else np.zeros(len(b))
            row[f'aim_{label}'] = exposures_capped(a,h,beta)
        for label, key in [('slow','ewma120'),('regime','fast_vol20_corr120')]:
            eigen, vector = np.linalg.eigh(covariance[day][key])
            if eigen.min() < -1e-12:
                raise ValueError('Invalid covariance')
            root = (np.sqrt(eigen.clip(0))[:,None]*vector.T) @ loadings(risk,names).T
            for i, values in enumerate(root): row[f'{label}_root_{i}'] = values
        panels.append(row)
        coverage.append(dict(trade_date=day,signal_date=stamp,risk_date=risk_dates[day],
            maximum_exposure_date=risk.exposure_date.max(),minimum_score_coverage=minimum))
    context = pd.concat(panels,ignore_index=True)
    context.to_parquet(output / 'contexts.parquet',index=False)
    stub = context[['trade_date','security_id','benchmark_weight']].rename(columns={'benchmark_weight':'target_weight'}).assign(strategy='passive_weekly')
    market = market_data(stub,opening_only=True,audited_history=history,calendar=calendar)
    pd.concat(market.values(),ignore_index=True).to_parquet(output / 'market.parquet',index=False)
    _, evidence = delisting_valuation_policy(market)
    evidence.to_csv(output / 'delistings.csv',index=False)
    pd.DataFrame(coverage).to_csv(output / 'coverage.csv',index=False)
    raw = pd.read_csv(PANEL / 'index_daily.csv',dtype={'index_code':str})
    official = raw.loc[raw.index_code.eq('000852') & raw.trade_date.between(dates[0],LAST),['trade_date','total_return_daily_return']]
    official.to_csv(output / 'official.csv',index=False)
    manifest = dict(scope='conditional_research_inputs',holdout_accessed=False,first=dates[0],last=LAST,
        factor_names=names,training_last_known=score_manifest['training_last_known'],
        source_sha256=source_hashes,files={p.name:digest(p) for p in output.glob('*') if p.is_file()})
    write_json(output / 'manifest.json',manifest)
    print(f'Prepared {len(context):,} dated stock inputs and {len(market)} market sessions',flush=True)


def run(inputs, output, spec_path=SPEC, risk_audit=None):
    if output.exists(): raise ValueError('Choose a new immutable experiment directory')
    output.mkdir(parents=True)
    spec = json.loads(spec_path.read_text())
    defaults = {
        'cost_reference':dict(aim='tail',calibrated=False),
        'smooth_cost':dict(aim='smooth',calibrated=False),
        'blend_cost':dict(aim='blend',calibrated=False),
        'style_neutral_cost':dict(aim='tail',calibrated=False,neutral=['size','value','momentum']),
        'regime_cost':dict(aim='tail',calibrated=False,root='regime'),
        'calibrated_risk_cost':dict(aim='tail',calibrated=True),
        'smooth_calibrated_cost':dict(aim='smooth',calibrated=True),
    }
    rules = spec.get('rules', defaults)
    if set(spec['candidates']).difference(rules):
        raise ValueError('Every candidate must have an explicit implementation rule')
    manifest = json.loads((inputs / 'manifest.json').read_text())
    if manifest['holdout_accessed'] or manifest['last'] > LAST:
        raise ValueError('Input cache crosses the research boundary')
    for name, expected in manifest['files'].items():
        if digest(inputs / name) != expected: raise ValueError(f'Cached input changed: {name}')
    import index_build.retrospective as optimizer_code
    import study_index_execution as engine_code
    write_json(output / 'protocol.json', {**spec,'spec_sha256':digest(spec_path),
        'risk_audit_sha256':digest(risk_audit/'paired_forecasts.csv') if risk_audit is not None else None,
        'inputs_manifest_sha256':digest(inputs/'manifest.json'),
        'code_sha256':{str(p):digest(p) for p in [Path(__file__),Path(optimizer_code.__file__),Path(engine_code.__file__)]}})
    all_context = pd.read_parquet(inputs / 'contexts.parquet')
    contexts = dict(iter(all_context.groupby('trade_date',sort=True)))
    calibration=None
    if any(rules[name].get('calibrated') for name in spec['candidates']):
        if risk_audit is None:raise ValueError('The calibrated candidate requires fixed-book risk observations')
        forecasts=pd.read_csv(risk_audit/'paired_forecasts.csv')
        forecasts=forecasts.loc[forecasts.model.eq('slow')]
        if forecasts.label_end.max()>LAST:raise ValueError('Calibration crosses the research boundary')
        calibration=expanding_variance_calibration(forecasts,pd.read_csv(inputs/'coverage.csv'))
        calibration.to_csv(output/'risk_calibration.csv',index=False)
        calibration=calibration.set_index('trade_date')
    raw = pd.read_parquet(inputs / 'market.parquet')
    market = dict(iter(raw.groupby('trade_date',sort=True)))
    official = pd.read_csv(inputs / 'official.csv').set_index('trade_date').total_return_daily_return
    delistings = pd.read_csv(inputs / 'delistings.csv',dtype={'security_id':str})
    zero_marks = dict(zip(delistings.security_id,delistings.delisting_date,strict=True))
    names = ['passive_weekly',*spec['candidates']]
    stubs = pd.concat([all_context[['trade_date','security_id','benchmark_weight']].rename(
        columns={'benchmark_weight':'target_weight'}).assign(strategy=name) for name in names],ignore_index=True)
    sectors = {name.removeprefix('industry_'):i for i,name in enumerate(
        n for n in manifest['factor_names'] if n.startswith('industry_'))}
    h_by_day = {d:(f.industry.to_numpy()[:,None] == np.asarray(list(sectors))) for d,f in contexts.items()}
    model = CostModel(add_exchange_fees=True)
    books, audits, contributions = [], [], []
    groups = {}

    def target(day, strategy, holding, cash, instruments):
        f = contexts[day]
        ids = pd.Index(f.security_id)
        pos = instruments.get_indexer(ids)
        b, h = f.benchmark_weight.to_numpy(), h_by_day[day]
        d, beta = f.specific_variance.to_numpy(),f.raw_beta.to_numpy()
        rule=rules[strategy] if strategy!='passive_weekly' else dict(aim='tail',calibrated=False)
        root_prefix = rule.get('root','slow')
        root = f[[c for c in f if c.startswith(root_prefix+'_root_')]].to_numpy().T
        multiplier=float(calibration.at[day,'variance_multiplier']) if rule.get('calibrated') else 1.
        root=root*np.sqrt(multiplier)
        d=d*multiplier
        key = rule['aim']
        raw_aim=f[f'aim_{key}'].to_numpy()
        aim=raw_aim if rule.get('joint_risk') else risk_bound(raw_aim,b,h,beta,root,d)
        nav = holding.sum()+cash
        if strategy == 'passive_weekly': w,status=b,'passive'
        else:
            quotes=market[day].set_index('security_id').reindex(ids)
            adv,vol=quotes.prior_adv.to_numpy(),quotes.prior_volatility.to_numpy()
            q=np.abs(b+aim-holding[pos]/nav)*nav
            participation=np.divide(q,adv,out=np.zeros(len(b)),where=np.isfinite(adv)&(adv>0))
            stamp,transfer=public_rates(day)
            costs=(model.effective_commission_bp(day)+model.half_spread_bp+transfer+stamp/2)/1e4
            impact=None
            if rule.get('exact_impact'):
                ratio=np.divide(nav,adv,out=np.zeros(len(b)),where=np.isfinite(adv)&(adv>0))
                impact=model.impact_coefficient*np.nan_to_num(vol,nan=0)*np.sqrt(ratio)
                costs=np.full(len(b),costs)
            else:
                costs=costs+model.impact_coefficient*np.nan_to_num(vol,nan=0)*np.sqrt(participation)
            neutral=f[rule['neutral']].to_numpy() if rule.get('neutral') else None
            try:
                w,status=cost_project_target(b,aim,holding[pos]/nav,h,beta,root,d,costs,
                    retention_bp=spec['retention_bp'],neutral_exposure=neutral,
                    risk_penalty_bp=rule.get('risk_penalty_bp',0.),impact_cost=impact)
            except RuntimeError as error:
                np.savez(output/'failed_target.npz',benchmark=b,aim=aim,current=holding[pos]/nav,
                         industry=h,beta=beta,root=root,specific=d,cost=costs,
                         impact=np.zeros(len(b)) if impact is None else impact)
                write_json(output/'failure.json',dict(trade_date=day,strategy=strategy,error=str(error)))
                raise RuntimeError(f'{day} {strategy}: {error}') from error
        a=w-b
        exposures=a @ f[['size','value','momentum']].to_numpy()
        audits.append(dict(trade_date=day,strategy=strategy,status=status,active_share=np.abs(a).sum()/2,
            predicted_te=np.sqrt(252*(np.square(root@a).sum()+d@a**2)),
            variance_multiplier=multiplier,
            size=exposures[0],value=exposures[1],momentum=exposures[2]))
        books.append(pd.DataFrame(dict(trade_date=day,strategy=strategy,security_id=ids,
            benchmark_weight=b,target_weight=w)))
        size_groups=np.minimum((f['size'].rank(pct=True).to_numpy()*5).astype(int),4)
        for sid,industry,band in zip(ids,f.industry,size_groups,strict=True):groups[sid]=(industry,f'size_{band+1}')
        full=np.zeros(len(instruments));full[pos]=w
        return full

    def observe(day,strategy,instruments,prior_weights,pnl,cost):
        group=[groups.get(s,('UNKNOWN','size_unknown')) for s in instruments]
        frame=pd.DataFrame(dict(industry=[v[0] for v in group],size_band=[v[1] for v in group],pnl=pnl,
                                prior_weight=prior_weights))
        for kind in ('industry','size_band'):
            for label,g in frame.groupby(kind,sort=False):
                contributions.append(dict(trade_date=day,strategy=strategy,group_type=kind,group=label,
                                          gross_return=g.pnl.sum(),prior_weight=g.prior_weight.sum()))

    print(f'Replaying {len(names)} fixed arms',flush=True)
    daily=replay(stubs,market,official,'open',0,cost_model=model,prior_close_sizing=True,
                 capital_cny=spec['capital_cny'],target_builder=target,delisting_zero_marks=zero_marks,
                 account_observer=observe)
    old=pd.read_csv(OLD/'daily.csv').pivot(index='trade_date',columns='strategy',values='net_return')
    current=daily.pivot(index='trade_date',columns='strategy',values='net_return')
    if (not current.index.equals(old.index)
            or not np.allclose(current.cost_reference,old.cost_projected_tails,rtol=0,atol=2e-12)
            or not np.allclose(current.passive_weekly,old.passive_weekly,rtol=0,atol=2e-12)):
        raise ValueError('The reference or passive arm changed; diagnose the input pipeline first')
    daily.to_csv(output/'daily.csv',index=False)
    pd.DataFrame(audits).to_csv(output/'target_audit.csv',index=False)
    pd.concat(books).to_parquet(output/'targets.parquet',index=False)
    pd.DataFrame(contributions).to_parquet(output/'attribution.parquet',index=False)
    windows={'development_2020_2021':('2020-01-01','2021-12-31'),
             'diagnostic_2022_2023':('2022-01-01','2023-12-31'),
             'diagnostic_2022_2024':('2022-01-01',LAST),
             **{f'year_{y}':(f'{y}-01-01',f'{y}-12-31') for y in range(2020,2025)}}
    metrics=pd.concat([paired_metrics(daily,'passive_weekly',start=a,end=z,label=k) for k,(a,z) in windows.items()])
    metrics.to_csv(output/'metrics.csv',index=False)
    choice=metrics.loc[metrics.window.eq('development_2020_2021') & metrics.strategy.isin(spec['candidates'])]
    selected=choice.sort_values(['active_sharpe','strategy'],ascending=[False,True]).strategy.iloc[0]
    official_arm=pd.DataFrame(dict(trade_date=official.index,strategy='official',net_return=official.to_numpy(),
                                    turnover_one_way=0.,cost_fraction=0.))
    off=pd.concat([daily,official_arm],ignore_index=True)
    official_metrics=pd.concat([paired_metrics(off,'official',start=a,end=z,label=k) for k,(a,z) in windows.items()])
    official_metrics.to_csv(output/'official_metrics.csv',index=False)
    summary=dict(scope=spec['scope'],formal_trading_admission=False,holdout_accessed=False,
        selected_on_development=selected,reference_reproduced=True,
        metrics=metrics.astype(object).where(metrics.notna(),None).to_dict('records'),
        files={p.name:digest(p) for p in output.glob('*') if p.is_file()})
    write_json(output/'summary.json',summary)
    print(metrics[metrics.window.isin(['development_2020_2021','diagnostic_2022_2024','year_2024'])][
        ['window','strategy','geometric_net_excess','active_sharpe','tracking_error']].to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--baseline',type=Path,default=PROJECT/'data/csi1000-retrospective-v1')
    parser.add_argument('--inputs',type=Path)
    parser.add_argument('--spec',type=Path,default=SPEC)
    parser.add_argument('--risk-audit',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.prepare:prepare(args.baseline,args.output)
    elif args.inputs:run(args.inputs,args.output,args.spec,args.risk_audit)
    else:parser.error('--inputs or --prepare is required')


if __name__=='__main__':main()
