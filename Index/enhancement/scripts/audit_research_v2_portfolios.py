"""Independent development-only audit of twelve funded v2 accounts.

Never calls a production target, optimizer, account step or execute_funded.
--prepare reads code/preregistration only. --run requires the COMPLETE study
manifest. Each attempt and output is exclusive-create; failures are retained.
"""
import argparse
import hashlib
import json
import pickle
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from index_paths import ENHANCEMENT as ROOT
# Only these already-independent pure arithmetic tools are reused. Import does
# not read final-period data and none of that module's loaders/runners are used.
from audit_final_reserved import close, fee_components, fill_audit, risk_exposures

INDEX = ROOT.parent
NAME = 'csi1000-research-v2-portfolios-20261211-v1'
PUB, DATA = ROOT/'analysis'/NAME, ROOT/'data'/NAME
OUT = ROOT/'analysis/csi1000-research-v2-portfolios-audit-20261211-v1'
CONFIG = ROOT/'analysis/csi1000-research-v2-protocol-20261211-v1'
QUOTE = ROOT/'data/causal-adjusted-quotes-20261210-v1'
RISK = ROOT/'data/fresh-adjusted-risk-20261210-v5/risk_contexts.pkl'
BASKET = ROOT/'data/csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
OLD = 'csi1000-consensus-portfolios-20261211-v1'
MEAN, PASSIVE, HORIZON = 'hgb_mean_fast20', 'passive_weekly', 'old_mean_horizon5'
CONTROLS = [PASSIVE, MEAN]
NEW = [HORIZON, *[f'N{i}' for i in range(9)]]
ARMS = CONTROLS + NEW
KEY = ['trade_date', 'strategy']
REG_PIN = 'aa4ace494a868844e66aeec23c29b3ccf1ae18174446c1fe433ec769a1e3b1d0'
ADD_PIN = '9b3e294055a11b5e273a4e1dbec31af331d48cb91a46dafa274abd7a435e81e6'
WEIGHT_TOL, CNY_TOL = 2e-6, 1e-4
MARKET_COLS = ['trade_date','security_id','instrument_id','available_date','adjustment_segment',
    'reference_proxy_return','amount','execution_eligible','open','close','pre_close','is_st','modeled_volume_capacity']
CONTROL_PLAN_COLS = ['trade_date','security_id','benchmark_weight','target_weight','current_weight',
    'benchmark_open_weight','current_open_weight','postfill_weight','buy_cny','sell_cny','prior_nav_cny',
    'prior_cash_cny','postfill_nav_cny','postfill_cash_cny','expected_alpha','outside','locked',
    'risk_stale','prior_adv_cny','prior_volatility','execution_capacity_cny','risk_multiplier','slow_k',
    'overnight_factor','signal_date','risk_date']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def put(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def independent_market(q, ids, day):
    """Dated exchange limits, prior-mark overnight split and explicit carry flags."""
    g = q.reindex(ids)
    r = g.reference_proxy_return.to_numpy(float)
    op, cl, ref = [g[k].to_numpy(float) for k in ['open','close','pre_close']]
    eligible = g.execution_eligible.eq(True).fillna(False).to_numpy(bool) & g.is_st.notna().to_numpy()
    real = eligible & np.isfinite(r) & (op > 0) & (cl > 0)
    intra = np.divide(cl, op, out=np.ones(len(g)), where=real)
    over = (1 + np.nan_to_num(r, nan=0.)) / intra
    code = g.instrument_id.fillna('').astype(str)
    star = code.str.startswith(('sh.688','sh.689')).to_numpy()
    growth = code.str.startswith('sz.30').to_numpy() & (day >= '2020-08-24')
    limit = np.where(star | growth, .2, np.where(g.is_st.eq(1), .05, .1))
    upper = np.floor(ref*(1+limit)*100+.5+1e-9)/100
    lower = np.floor(ref*(1-limit)*100+.5+1e-9)/100
    present = ids.isin(q.index)
    return dict(over=over, intra=intra, buy=real & (op < upper-1e-8), sell=real & (op > lower+1e-8),
        cap=np.nan_to_num(g.modeled_volume_capacity.to_numpy(float)*op*.05, nan=0.),
        missing=~np.isfinite(r), absent=~present, invalid_existing=present & ~np.isfinite(r),
        st_unknown=g.is_st.isna().to_numpy(), st=g.is_st.eq(1).to_numpy(), present=present)


def direct_objective(a, current_active, alpha, raw_factor, raw_specific, k, horizon, trade, adv, vol, nav, day):
    """Exact solver objective in NAV units, including its omitted stamp constant.

    Economic utility uses five-day risk and one payment of expected trade cost.
    Solver q uses -stamp*a/2; physical sell duty instead depends on a-current_a.
    Therefore the solver objective is economic objective-stamp*sum(current_a)/2.
    """
    assert horizon in (1, 5) and np.isfinite(k) and k > 0
    buys = np.maximum(trade, 0)*nav
    sells = np.maximum(-trade, 0)*nav
    fee = (fee_components(buys, adv, vol, False, day).sum() +
           fee_components(sells, adv, vol, True, day).sum())/nav
    stamp = .0005 if day >= '2023-08-28' else .001
    risk = 25*k*horizon*(raw_factor+raw_specific)
    expected_alpha = float(alpha@a)
    offset = -stamp*float(np.sum(current_active))/2
    return dict(risk=risk, alpha=expected_alpha, fee=float(fee), offset=offset,
        economic=float(risk-expected_alpha+fee), solver=float(risk-expected_alpha+fee+offset))


def ledger_bridge(g, passive):
    x = g.set_index('trade_date'); y = passive.set_index('trade_date')
    assert x.index.is_unique and x.index.equals(y.index)
    prior = x.prior_stock_cny+x.prior_cash_cny
    prior_b = y.prior_stock_cny+y.prior_cash_cny
    gross = (x.overnight_pnl_cny+x.intraday_pnl_cny)/prior - (y.overnight_pnl_cny+y.intraday_pnl_cny)/prior_b
    fees = x.fees_cny/prior-y.fees_cny/prior_b
    net = x.net_return-y.net_return
    close(gross-fees, net, 'independent daily gross-fees=net', 1e-12, 0)
    for field, value in [('gross_active',gross),('incremental_cost',fees),('net_active',net)]:
        close(x[field], value, 'published '+field, 1e-12, 0)
    return float(np.max(np.abs(gross-fees-net)))


def source_paths():
    return [Path(__file__), Path(__file__).with_name('audit_final_reserved.py'),
            ROOT/'tests/test_audit_research_v2_portfolios.py']


def prepare():
    assert digest(CONFIG/'registry.json') == REG_PIN
    assert digest(CONFIG/'calibration-addendum.json') == ADD_PIN
    OUT.mkdir(parents=True, exist_ok=False)
    put(OUT/'protocol.json', dict(development_only=True, outcome_access_before_prepare=False,
        first='2020-01-02', last='2024-12-31', quote_years=list(range(2019,2025)),
        accounts=ARMS, expected_days=1212, expected_decisions=257,
        registry_sha256=REG_PIN, addendum_sha256=ADD_PIN,
        source_pins={str(p.relative_to(INDEX)):digest(p) for p in source_paths()},
        independence='No production target/optimizer/account step/execute_funded calls. Independent dated market and full ledger reconstruction; only prior independent fee/fill/risk arithmetic reused.',
        tolerances=dict(cny=CNY_TOL, weight=WEIGHT_TOL, equation_absolute=1e-12,
                        certificate_economic_gap_nav=1e-8, certificate_direct_objective_nav=1e-8),
        interpretation='Audits frozen valuation/execution proxy, not true missing-leg returns, live auction fills, industry vintage PIT or economic delisting recoveries.'))
    print('PREPARED independent source; no candidate outcome loaded')


def prepared():
    p = read(OUT/'protocol.json')
    assert p['registry_sha256'] == digest(CONFIG/'registry.json') == REG_PIN
    assert p['addendum_sha256'] == digest(CONFIG/'calibration-addendum.json') == ADD_PIN
    for rel, pin in p['source_pins'].items():
        assert digest(INDEX/rel) == pin, rel
    return p


def relocated(path):
    """Resolve recorded Index paths against THIS checkout; no old-root fallback."""
    value = str(path)
    if '/Index/' in value:
        return INDEX/value.split('/Index/',1)[1]
    rel = Path(value)
    if rel.is_absolute():
        raise ValueError('Unrecognized source root')
    return INDEX/rel


def verify_sources():
    mf = read(PUB/'manifest.json')
    assert mf['passed'] and mf['development_only']
    for name, pin in mf['files_sha256'].items():
        assert digest(PUB/name) == pin, name
    lock = read(PUB/'inputs.json')
    assert digest(PUB/'inputs.json') == mf['inputs_sha256']
    assert lock['development_only'] and lock['economic_attempts_permitted'] == 1
    for path, pin in lock['files_sha256'].items():
        assert digest(relocated(path)) == pin, path
    summary = read(PUB/'summary.json')
    assert summary['passed'] and summary['days'] == 1212 and summary['decisions_per_account'] == 257
    assert set(summary['arms']) == set(ARMS)
    parts = summary['private_parts_sha256']
    expected = {f'plans/{arm}/{year}/data.parquet' for arm in ARMS for year in range(2020,2025)}
    assert set(parts) == expected
    for name, pin in parts.items():
        assert digest(DATA/name) == pin, name
    return mf, parts


def load_quotes(ids):
    frames = []
    for year in range(2019,2025):
        q = pd.read_parquet(QUOTE/f'year={year}/data.parquet', columns=MARKET_COLS,
                            filters=[('security_id','in',list(ids))])
        q.trade_date=q.trade_date.astype(str);q.available_date=q.available_date.astype(str)
        assert q.trade_date.str.startswith(str(year)).all()
        frames.append(q)
    q = pd.concat(frames,ignore_index=True)
    calendar = pd.Index(sorted(q.trade_date.unique()))
    assert calendar[-1] == '2024-12-31'
    following = dict(zip(calendar[:-1],calendar[1:]))
    timely = q.available_date.le(q.trade_date.map(following).fillna(''))
    def grid(field):
        return q.assign(value=q[field].where(timely)).pivot(index='trade_date',columns='security_id',values='value').reindex(index=calendar,columns=ids)
    adv=grid('amount').rolling(20,min_periods=20).mean().fillna(0)
    segment=grid('adjustment_segment')
    vol=grid('reference_proxy_return').rolling(60,min_periods=60).std(ddof=1).where(segment.eq(segment.shift(60)))
    return {day:g.set_index('security_id',verify_integrity=True) for day,g in q.groupby('trade_date')},calendar,adv,vol


def load_scores():
    tables=[]
    for suffix, arms in [('signals',list(range(7))),('calibration',[7,8])]:
        name=f'csi1000-research-v2-{suffix}-20261211-v1'
        mf=read(ROOT/'analysis'/name/'manifest.json'); assert mf['passed']
        path=ROOT/'data'/name/'scores.parquet'
        assert digest(path)==mf['private_files_sha256']['scores.parquet']
        cols=['trade_date','security_id','feature_date','model_fit_date']
        cols += [prefix+f'N{i}' for i in arms for prefix in ['alpha_','fallback_']]
        if suffix=='signals':cols+=['training_label_known_max']
        scores=pd.read_parquet(path,columns=cols)
        assert len(scores)==257000 and not scores.duplicated(['trade_date','security_id']).any()
        assert scores.trade_date.between('2020-01-02','2024-12-31').all()
        assert scores.model_fit_date.eq(scores.trade_date.str[:4]+'-01-01').all()
        assert scores.model_fit_date.le(scores.feature_date).all() and scores.feature_date.lt(scores.trade_date).all()
        if suffix=='signals':assert scores.training_label_known_max.lt(scores.model_fit_date).all()
        tables.append(scores)
    combined=tables[0].merge(tables[1],on=['trade_date','security_id','feature_date','model_fit_date'],validate='one_to_one')
    shape_path=ROOT/'data/csi1000-alpha-shapes-20261211-v1/scores.parquet'
    shape=pd.read_parquet(shape_path,columns=['trade_date','security_id','signal_date','alpha_hgb_cardinal','alpha_hgb_blend_cubic'])
    shape[HORIZON]=(shape.alpha_hgb_cardinal+shape.alpha_hgb_blend_cubic)*.5
    combined=combined.merge(shape[['trade_date','security_id','signal_date',HORIZON]],on=['trade_date','security_id'],validate='one_to_one')
    return {day:g.set_index('security_id',verify_integrity=True) for day,g in combined.groupby('trade_date')}


def check_plan(g, row, account, risk, scores, bench, liquidity, market, k, sk):
    day, arm = row.name
    new=arm in NEW
    g=g.set_index('security_id',verify_integrity=True);ids=g.index
    b=bench.reindex(ids).fillna(0).to_numpy();w=g.target_weight.to_numpy();cur=g.current_weight.to_numpy()
    post=g.postfill_weight.to_numpy();over=g.overnight_factor.to_numpy()
    close(g.benchmark_weight,b,'benchmark weights',1e-15,0)
    bo=b*over/(b@over);close(g.benchmark_open_weight,bo,'opening benchmark',1e-14,0)
    assert np.array_equal(g.outside,b==0)
    loc=pd.Index(risk['ids']).get_indexer(ids);assert (loc>=0).all()
    stamp=str(risk['risk_date'])[:10]
    assert str(risk['signal_date'])[:10]<stamp<day and row.risk_date==row.signal_date==stamp
    assert g.risk_date.eq(stamp).all() and g.signal_date.eq(stamp).all()
    source=scores.reindex(ids);members=source.feature_date.notna()
    assert source.loc[members,'feature_date'].eq(stamp).all() and source.loc[members,'signal_date'].eq(stamp).all()
    assert np.array_equal(members.to_numpy(),b>0)
    if arm in [MEAN,HORIZON]:alpha=source[HORIZON].fillna(0).to_numpy();fallback=np.zeros(len(ids),bool)
    elif arm==PASSIVE:alpha=np.zeros(len(ids));fallback=np.zeros(len(ids),bool)
    else:
        alpha=source['alpha_'+arm].fillna(0).to_numpy()
        fallback=source['fallback_'+arm].astype('boolean').fillna(False).to_numpy(bool)
        assert (alpha[fallback]==0).all()
    assert np.isfinite(alpha).all()
    np.testing.assert_array_equal(g.expected_alpha,alpha)
    np.testing.assert_array_equal(g.fallback,fallback)
    assert row.fallback_members==int(fallback.sum())
    assert row.execution_mode==('optimized' if new else 'archived_target_replay')
    assert row.score_units==('expected_simple_return_5_sessions' if arm.startswith('N') else 'none' if arm==PASSIVE else 'legacy_scaled_score')
    assert row.objective_covariance_sessions==(5 if new else 1)
    if arm!=PASSIVE:assert row.model_fit_date==day[:4]+'-01-01'
    assert np.array_equal(g.optimizer_lock_applies, np.repeat(arm!=PASSIVE,len(g)))
    li=liquidity.reindex(ids);mv=market.reindex(ids)
    close(g.prior_adv_cny,li.adv,'prior ADV',1e-5,0)
    for field in ['prior_volatility','impact_daily_volatility']:
        close(g[field],li.vol,field+' unscaled',1e-10,2e-9,True)
    np.testing.assert_array_equal(g.locked,li.locked)
    close(over,mv.over,'overnight marks',1e-14,0)
    for side in ['buy','sell']:np.testing.assert_array_equal(g[side+'_allowed'],mv[side])
    close(g.execution_capacity_cny,np.minimum(.05*li.adv,mv.cap),'execution capacities',1e-5,0)
    for key, value in [('risk_multiplier',k),('slow_k',sk)]:close(g[key],value,key,1e-13,0)
    close(row.effective_k,k,'row k',1e-13,0);close(row.risk_multiplier,k,'row risk multiplier',1e-13,0)
    pcash=1-w.sum();ecash=float(account.post_trade_cash_cny/(account.post_trade_cash_cny+account.post_trade_stock_cny))
    close(g.planned_cash,pcash,'target cash');close(row.planned_cash,pcash,'row target cash')
    close(g.postfill_cash_weight,ecash,'actual cash');close(row.postfill_cash_weight,ecash,'row actual cash')
    planned=risk_exposures(risk,loc,w-b,pcash,k)
    actual=risk_exposures(risk,loc,post-bo,ecash,k)
    for stage, stats in [('planned',planned),('postfill',actual)]:
        for name,scale in [('base_forecast_te',1),('slow_forecast_te',sk),('forecast_te_used',k)]:
            te=np.sqrt(252*stats['variance']*scale)
            close(g[stage+'_'+name],te,stage+name,1e-12,0);close(row[stage+'_'+name],te,stage+name,1e-12,0)
        for field in ['share','name','industry','beta_style']:
            key=('planned_whole_' if stage=='planned' else 'postfill_')+field
            close(row[key],stats[field],key,1e-12,0)
    close(row.outside_weight,post[b==0].sum(),'outside weight',1e-12,0)
    close(row.postfill_stale_risk_weight,post[np.asarray(risk['stale'])[loc]].sum(),'stale risk',1e-12,0)
    np.testing.assert_array_equal(g.risk_stale,np.asarray(risk['stale'])[loc])
    close(row.planned_turnover,np.abs(w-cur).sum()/2,'target turnover',1e-12,0)
    close(row.target_alpha,alpha@(w-b),'target alpha',1e-12,0)
    close(row.postfill_alpha,alpha@(post-bo),'postfill alpha',1e-12,0)
    close(row.filled_cost_fraction,account.cost_fraction,'reported filled fee fraction',1e-12,0)
    retained=str(row.status).endswith('_retain_actual')
    objective_error=0.;objective={key:0. for key in ['risk','alpha','fee','offset','economic','solver']}
    if new:
        trade=w-cur;nav=g.prior_nav_cny.iat[0]
        assert (w[b==0]<=cur[b==0]+WEIGHT_TOL).all()
        close(w[li.locked],cur[li.locked],'locked targets',WEIGHT_TOL,0)
        if retained:np.testing.assert_array_equal(w,cur)
        else:
            assert min(w)>=-WEIGHT_TOL and (w<=np.maximum(b,.01)+WEIGHT_TOL).all()
            assert planned['name']<=.004+WEIGHT_TOL and planned['share']<=.04+WEIGHT_TOL
            assert planned['industry']<=.016+WEIGHT_TOL and abs(planned['beta_style'])<=.04+WEIGHT_TOL
            assert planned['used']<=.0064+WEIGHT_TOL and -WEIGHT_TOL<=pcash<=.005+WEIGHT_TOL
            turn_limit=1. if cur.sum()<1e-8 else .15
            assert np.abs(trade).sum()/2<=turn_limit+WEIGHT_TOL
            assert (np.abs(trade)<=.05*np.nan_to_num(li.adv.to_numpy())/nav+WEIGHT_TOL).all()
            assert row.solver_cone_form=='soc' and max(row.solver_primal_residual,row.solver_dual_residual)<=1e-7
            assert row.solver_economic_objective_gap<=1e-8
            close(row.solver_objective_gap/1e4,row.solver_economic_objective_gap,'economic duality gap units',1e-14,0)
            objective=direct_objective(w-b,cur-b,alpha,planned['factor'],planned['specific'],k,5,
                trade,li.adv.to_numpy(),li.vol.to_numpy(),nav,day)
            close(row.guarded_expected_cost,objective['fee'],'one expected transaction cost',1e-8,0)
            close(row.expected_trade_cost_fraction,objective['fee'],'expected cost bridge',1e-8,0)
            assert objective['fee']<=pcash+WEIGHT_TOL
            objective_error=abs(row.solver_objective_value/1e4-objective['solver'])
            assert objective_error<=1e-8,('direct economic objective',day,arm,objective_error)
    flags=dict(used_risk_breach=actual['used']>.008+1e-6,base_risk_breach=actual['base']>.008+1e-6,
        whole_share_breach=actual['share']>.05+1e-6,whole_name_breach=actual['name']>.005+1e-6,
        whole_industry_breach=actual['industry']>.02+1e-6,whole_beta_breach=abs(actual['beta_style'])>.05+1e-6)
    for key,value in flags.items():assert bool(row[key])==value,(day,arm,key)
    return dict(trade_date=day,strategy=arm,stock_rows=len(g),new=new,retain=retained,
        outer_flags=sum(flags.values()),objective_error_nav=objective_error,
        raw_factor_variance=planned['factor'],raw_specific_variance=planned['specific'],
        planned_annual_te=planned['used'],postfill_annual_te=actual['used'],
        planned_active_share=planned['share'],postfill_active_share=actual['share'],
        planned_name=planned['name'],postfill_name=actual['name'],
        planned_industry=planned['industry'],postfill_industry=actual['industry'],
        planned_beta_style=planned['beta_style'],postfill_beta_style=actual['beta_style'],
        planned_cash=pcash,postfill_cash=ecash,cash_above_planned_cap=ecash>.005,
        target_alpha=float(alpha@(w-b)),postfill_alpha=float(alpha@(post-bo)),
        objective_risk=objective['risk'],objective_fee=objective['fee'],objective_stamp_offset=objective['offset'],**flags)


def run():
    spec=prepared()
    put(OUT/'attempt.json',dict(attempt=1,protocol_sha256=digest(OUT/'protocol.json')))
    mf,parts=verify_sources()
    daily=pd.read_csv(PUB/'daily.csv',float_precision='round_trip')
    decisions=pd.read_csv(PUB/'decisions.csv',float_precision='round_trip').set_index(KEY,verify_integrity=True)
    assert len(daily)==12*1212 and len(decisions)==12*257 and set(daily.strategy)==set(ARMS)
    assert daily.trade_date.between('2020-01-02','2024-12-31').all() and not daily.duplicated(KEY).any()
    parent=pd.read_csv(ROOT/'analysis'/OLD/'daily.csv',float_precision='round_trip')
    old_parts=read(ROOT/'analysis'/OLD/'summary.json')['private_parts_sha256']
    original_decisions=pd.read_csv(ROOT/'analysis'/OLD/'decisions.csv',float_precision='round_trip').set_index(KEY,verify_integrity=True)
    for arm in CONTROLS:
        x=daily.loc[daily.strategy.eq(arm),parent.columns].reset_index(drop=True)
        y=parent.loc[parent.strategy.eq(arm)].reset_index(drop=True)
        pd.testing.assert_frame_equal(x,y,check_exact=True)
    bm=pd.read_parquet(BASKET)
    baskets={day:g.set_index('security_id',verify_integrity=True).benchmark_weight.sort_index() for day,g in bm.groupby('trade_date')}
    assert len(baskets)==257 and all(len(b)==1000 and np.isfinite(b).all() and (b>0).all() for b in baskets.values())
    ids=pd.Index(sorted(bm.security_id.unique()))
    quotes,calendar,adv,vol=load_quotes(ids)
    days=calendar[calendar>='2020-01-02'];assert len(days)==1212 and days[0] in baskets
    with RISK.open('rb') as f:risks=pickle.load(f)
    for day in baskets:
        c=risks[day]
        assert str(c['risk_date'])[:10]==calendar[calendar.get_loc(day)-1]
        assert str(c['signal_date'])[:10]<str(c['risk_date'])[:10]
        assert np.isfinite(c['root']).all() and np.isfinite(c['d']).all() and (c['d']>0).all()
        np.testing.assert_array_equal(c['beta_style'],c['beta_style_legacy'])
        assert np.isfinite(c['beta_style']).all() and np.all(np.asarray(c['h']).sum(axis=1)==1)
    scores=load_scores()
    market_cache={day:independent_market(quotes[day],ids,day) for day in days}
    liquidity={}
    for day in baskets:
        stamp=calendar[calendar.get_loc(day)-1];q=quotes[stamp].reindex(ids)
        locked=~(q.execution_eligible.eq(True).fillna(False).to_numpy(bool)&q.is_st.notna().to_numpy())
        locked|=~np.isfinite(vol.loc[stamp])|~np.isfinite(adv.loc[stamp])|(adv.loc[stamp]<=0)
        liquidity[day]=pd.DataFrame(dict(adv=adv.loc[stamp],vol=vol.loc[stamp],locked=locked),index=ids)
    ledger=daily.set_index(KEY,verify_integrity=True)
    records=[];quality=[];errors={};control_plan_rows=0
    for arm in ARMS:
        holdings=np.zeros(len(ids));cash=1e9;basket=baskets[days[0]]
        worst={key:0. for key in daily if key not in KEY}
        for year in range(2020,2025):
            file=f'plans/{arm}/{year}/data.parquet'
            table=pd.read_parquet(DATA/file);assert table.strategy.eq(arm).all()
            groups={d:g for d,g in table.groupby('trade_date')}
            assert set(groups)=={d for d in baskets if d.startswith(str(year))}
            if arm in CONTROLS:
                original=ROOT/'data'/OLD/file
                assert digest(original)==old_parts[file]
                prior=pd.read_parquet(original,columns=CONTROL_PLAN_COLS).sort_values(['trade_date','security_id']).reset_index(drop=True)
                current=table[CONTROL_PLAN_COLS].sort_values(['trade_date','security_id']).reset_index(drop=True)
                pd.testing.assert_frame_equal(current,prior,check_exact=True);control_plan_rows+=len(current)
            for day in days[days.str.startswith(str(year))]:
                row=ledger.loc[(day,arm)];prior=float(holdings.sum()+cash);prior_stock=holdings.sum();prior_cash=cash
                m=market_cache[day];opening=holdings*m['over'];open_nav=opening.sum()+cash
                buy=np.zeros(len(ids));sell=np.zeros(len(ids));fees=np.zeros(5)
                if day in groups:
                    basket=baskets[day];g=groups[day].set_index('security_id',verify_integrity=True)
                    gl=ids.get_indexer(g.index);assert (gl>=0).all()
                    assert set(ids[holdings>0])<=set(g.index)
                    close(g.current_weight,holdings[gl]/prior,'prior-close whole account',1e-12,0)
                    close(g.prior_nav_cny,prior,'prior NAV',CNY_TOL,0);close(g.prior_cash_cny,cash,'prior cash',CNY_TOL,0)
                    close(g.current_open_weight,opening[gl]/open_nav,'actual opening stocks',1e-12,0)
                    d=decisions.loc[(day,arm)]
                    src=original_decisions.loc[(day,MEAN if arm in NEW else arm)]
                    k=float(src.effective_k);sk=float(src.slow_k)
                    if arm in NEW:assert k==max(src.cardinal_effective_k,src.blend_effective_k)
                    mkt=pd.DataFrame({key:m[key] for key in ['over','cap','buy','sell']},index=ids)
                    rec=check_plan(g.reset_index(),d,row,risks[day],scores[day],basket,liquidity[day],mkt,k,sk)
                    records.append(rec)
                    buy[gl]=g.buy_cny;sell[gl]=g.sell_cny
                    w=np.zeros(len(ids));w[gl]=g.target_weight
                    target=opening.copy() if rec['retain'] else w*prior*m['over']
                    stamp=calendar[calendar.get_loc(day)-1]
                    capacity=np.minimum(.05*adv.loc[stamp].to_numpy(),m['cap'])
                    fees,cash,partition=fill_audit(opening,cash,target,buy,sell,adv.loc[stamp].to_numpy(),vol.loc[stamp].to_numpy(),capacity,m,day)
                    for field,value in partition.items():close(d[field],value,'fill partition '+field,CNY_TOL,0)
                    close(d.open_nav_cny,open_nav,'opening NAV',CNY_TOL,0)
                    post=opening+buy-sell;postnav=post.sum()+cash
                    assert set(ids[post>0])<=set(g.index)
                    close(g.postfill_weight,post[gl]/postnav,'actual postfill weight',1e-12,0)
                    close(g.postfill_nav_cny,postnav,'postfill NAV',CNY_TOL,0)
                    close(g.postfill_cash_cny,cash,'postfill cash',CNY_TOL,0)
                    if arm in NEW:
                        outside=~ids.isin(basket.index);locks=liquidity[day].locked.to_numpy()
                        assert np.max(buy[outside]/(prior*m['over'][outside]),initial=0)<=WEIGHT_TOL
                        assert np.max((buy+sell)[locks]/(prior*m['over'][locks]),initial=0)<=WEIGHT_TOL
                post=opening+buy-sell;holdings=post*m['intra'];nav=holdings.sum()+cash
                values=dict(nav=nav,net_return=nav/prior-1,prior_stock_cny=prior_stock,prior_cash_cny=prior_cash,
                    opening_stock_cny=opening.sum(),buy_cny=buy.sum(),sell_cny=sell.sum(),fees_cny=fees.sum(),
                    post_trade_stock_cny=post.sum(),post_trade_cash_cny=cash,close_stock_cny=holdings.sum(),
                    overnight_pnl_cny=opening.sum()-prior_stock,intraday_pnl_cny=holdings.sum()-post.sum(),
                    turnover_one_way=(buy.sum()+sell.sum())/prior/2,cost_fraction=fees.sum()/prior,cash_weight=cash/nav,
                    outside_weight=holdings[~ids.isin(basket.index)].sum()/nav,
                    missing_held_return_weight=(opening/m['over'])[m['missing']].sum()/prior)
                for field,value in values.items():
                    worst[field]=max(worst[field],float(abs(row[field]-value)))
                    close(row[field],value,'ledger '+field,CNY_TOL if field.endswith('_cny') or field=='nav' else 1e-12,0)
                assert cash>=-CNY_TOL and np.min(holdings)>=-CNY_TOL and fees.sum()>=0
                quality.append(dict(trade_date=day,strategy=arm,
                    missing_held_return_weight=values['missing_held_return_weight'],
                    absent_source_weight=(opening/m['over'])[m['absent']].sum()/prior,
                    invalid_existing_source_weight=(opening/m['over'])[m['invalid_existing']].sum()/prior,
                    st_unknown_weight=holdings[m['st_unknown']].sum()/nav,
                    st_weight=holdings[m['st']].sum()/nav,outside_weight=values['outside_weight']))
        errors[arm]=worst
    passive=daily.loc[daily.strategy.eq(PASSIVE)].sort_values('trade_date')
    bridge_errors={arm:ledger_bridge(daily.loc[daily.strategy.eq(arm)].sort_values('trade_date'),passive) for arm in ARMS}
    realized=pd.read_csv(PUB/'realized_rolling_risk.csv',float_precision='round_trip')
    for arm in ARMS:
        g=daily.loc[daily.strategy.eq(arm)].set_index('trade_date').sort_index()
        r=realized.loc[realized.strategy.eq(arm)].set_index('trade_date').sort_index()
        assert g.index.equals(r.index)
        for span in [20,252]:
            expected=g.net_active.rolling(span,min_periods=span).std(ddof=1)*np.sqrt(252)
            close(r[f'trailing{span}_tracking_error'],expected,'complete realized rolling risk',1e-12,0,True)
    result=pd.DataFrame(records);q=pd.DataFrame(quality)
    assert len(result)==3084 and len(q)==14544
    result.to_csv(OUT/'decisions.csv',index=False,mode='x');q.to_csv(OUT/'quality.csv',index=False,mode='x')
    receipt=dict(passed=True,development_only=True,post2024_access=False,
        study_manifest_sha256=digest(PUB/'manifest.json'),protocol_sha256=digest(OUT/'protocol.json'),
        accounts=12,account_days=14544,decision_groups=3084,optimized_groups=int(result.new.sum()),
        stock_rows=int(result.stock_rows.sum()),retained_decisions=int(result.retain.sum()),
        outer_flags=int(result.outer_flags.sum()),control_plan_rows_exact=control_plan_rows,
        controls_daily_exact=True,maximum_objective_error_nav=float(result.objective_error_nav.max()),
        ledger_max_errors=errors,bridge_max_errors=bridge_errors,
        quality_scope='Missing source, invalid existing source, ST unknown and basket-outside exposures remain explicit; audit is not a no-gap or live-trading certification.',
        private_plan_parts_sha256=parts,source_pins=spec['source_pins'])
    put(OUT/'receipt.json',receipt)
    put(OUT/'manifest.json',dict(passed=True,development_only=True,study_manifest_sha256=receipt['study_manifest_sha256'],
        source_pins=spec['source_pins'],files_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))
    print('PASS complete independent v2 financial audit')


def check():
    prepared();mf=read(OUT/'manifest.json');assert mf['passed'] and mf['development_only']
    for name,pin in mf['files_sha256'].items():assert digest(OUT/name)==pin,name
    assert digest(PUB/'manifest.json')==mf['study_manifest_sha256']
    print('PASS public receipts (does not publicly reconstruct private stock rows)')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare','run','check']:g.add_argument('--'+name,action='store_true')
    a=p.parse_args()
    if a.prepare:prepare()
    elif a.check:check()
    else:
        try:
            with threadpool_limits(limits=1):run()
        except BaseException:
            if OUT.exists() and not (OUT/'failure.log').exists():
                with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
