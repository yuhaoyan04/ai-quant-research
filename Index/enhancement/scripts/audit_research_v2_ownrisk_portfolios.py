"""Independent ownrisk financial adapter; no account execution at preparation.

Unchanged v3 independent mathematical checks, alpha exactly frozen N1 and only
k from locked ownrisk scalars. Separate three-account audit, no economic replay.
"""
import argparse
import pickle
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import audit_research_v2_portfolios as base
from audit_research_v2_portfolios_v2 import validate_score_clock
from audit_research_v2_portfolios_v3 import CORE_CONTROL_COLS
from audit_research_v2_portfolios import (ROOT,INDEX,CONFIG,QUOTE,RISK,BASKET,OLD,MEAN,PASSIVE,HORIZON,
    KEY,REG_PIN,ADD_PIN,WEIGHT_TOL,CNY_TOL,digest,read,put,close,fill_audit,
    independent_market,risk_exposures,load_quotes,check_plan,ledger_bridge)

NAME='csi1000-research-v2-ownrisk-portfolios-20261211-v1'
PUB,DATA=ROOT/'analysis'/NAME,ROOT/'data'/NAME
OUT=ROOT/'analysis/csi1000-research-v2-ownrisk-portfolios-audit-20261211-v1'
CALIB=ROOT/'analysis/csi1000-research-v2-ownrisk-20261211-v1'
FIRST=ROOT/'analysis/csi1000-research-v2-portfolios-20261211-v1'
NEW=['N1_ownrisk20']
CONTROLS=[PASSIVE,MEAN]
ARMS=CONTROLS+NEW
CONTROL_PLAN_COLS=CORE_CONTROL_COLS
RISK_ADD_PIN='72c60ef7e561f39e83ac71c0b52d987607c1a15266554b50c883b667b540f5fc'
BASE_PIN='7d83ffded71f86e2cfd23c65e939d993c5893a661e9f5a4c480c28295873c0e8'
FIRST_PIN='aaf3c2a5520a61b1c56087720008c7b60608aa55e1a4b662acce76c819797a0a'


def source_paths():
    script=Path(__file__).parent
    names=['audit_research_v2_ownrisk_portfolios.py','audit_research_v2_portfolios.py',
           'audit_research_v2_portfolios_v2.py','audit_research_v2_portfolios_v3.py','audit_final_reserved.py']
    tests=['test_audit_research_v2_ownrisk_portfolios.py','test_audit_research_v2_portfolios.py',
           'test_audit_research_v2_portfolios_v2.py','test_audit_research_v2_portfolios_v3.py']
    return [script/name for name in names]+[ROOT/'tests'/name for name in tests]


def prepare():
    assert digest(CONFIG/'registry.json')==REG_PIN
    assert digest(CONFIG/'risk-addendum.json')==RISK_ADD_PIN
    assert digest(Path(base.__file__))==BASE_PIN
    OUT.mkdir(parents=True,exist_ok=False)
    put(OUT/'protocol.json',dict(development_only=True,scope='2020-01-02..2024-12-31',
        quote_years=list(range(2019,2025)),accounts=ARMS,expected_days=1212,expected_decisions=257,
        registry_sha256=REG_PIN,risk_addendum_sha256=RISK_ADD_PIN,first_study_manifest_sha256=FIRST_PIN,
        source_pins={str(p.relative_to(INDEX)):digest(p) for p in source_paths()},
        new_financial_outcomes_read_before_prepare=False,
        independence='No production target/step/optimizer/execute_funded. Independent full-account replay from marks, intended quantities, directional limits and funded fees. Same frozen v3 equations/tolerances; independent calibration is a separate input gate.',
        unchanged='Native alpha/fallback exactly original N1, five-session soft covariance, annual hard TE, risk axes, budgets, liquidity, price proxy, unscaled impact volatility, funding and controls.',
        scale='Use locked ownrisk effective_k=max(common_k,slow_own,fast_own20) once versus raw daily covariance. Original common slow_k remains comparative diagnostic only.',
        exact_control_columns=CONTROL_PLAN_COLS,derived_bo_equation_tolerance=1e-14,
        tolerances=dict(cny=CNY_TOL,weight=WEIGHT_TOL,equation_absolute=1e-12,economic_gap_nav=1e-8),
        interpretation='Post-first-development risk hypothesis; not independent/unseen verification. Missing/ST/outside and all violations retained.'))
    print('PREPARED ownrisk financial audit; no replay or new account outcomes read')


def prepared():
    p=read(OUT/'protocol.json')
    assert digest(CONFIG/'registry.json')==p['registry_sha256']==REG_PIN
    assert digest(CONFIG/'risk-addendum.json')==p['risk_addendum_sha256']==RISK_ADD_PIN
    for name,pin in p['source_pins'].items():assert digest(INDEX/name)==pin,name
    return p


def verify_sources():
    mf=read(PUB/'manifest.json');assert mf['passed'] and mf['development_only']
    for name,pin in mf['files_sha256'].items():assert digest(PUB/name)==pin,name
    lock=read(PUB/'inputs.json');assert digest(PUB/'inputs.json')==mf['inputs_sha256']
    assert lock['development_only'] and lock['economic_attempts_permitted']==1
    for mapping in ['files_sha256','inherited_files_sha256']:
        for path,pin in lock.get(mapping,{}).items():assert digest(base.relocated(path))==pin,path
    assert lock['files_sha256']
    summary=read(PUB/'summary.json')
    assert summary['passed'] and summary['days']==1212 and summary['decisions_per_account']==257
    assert set(summary['arms'])==set(ARMS) and summary['optimized_decisions']==257
    parts=summary['private_parts_sha256']
    assert set(parts)=={f'plans/{arm}/{year}/data.parquet' for arm in ARMS for year in range(2020,2025)}
    for name,pin in parts.items():assert digest(DATA/name)==pin,name
    # Financial audit consumes the independently accepted calibration packet; it
    # does not claim to rerun raw quote-label covariance estimation itself.
    auth_path=CONFIG/'ownrisk-execution.json'
    assert digest(auth_path)==lock['execution_sha256']
    assert auth_path in {base.relocated(path) for path in lock['files_sha256']}
    auth=read(auth_path)
    assert auth['authorized'] is True and auth['post2024_access'] is False
    package=auth['independent_scale_audit_package']
    assert package=='csi1000-research-v2-ownrisk-audit-20261211-v1'
    audit_manifest=ROOT/'analysis'/package/'manifest.json'
    assert digest(audit_manifest)==auth['independent_scale_audit_manifest_sha256']
    accepted=read(audit_manifest);assert accepted['passed'] is True
    assert accepted['source_manifest_sha256']==digest(CALIB/'manifest.json')
    return mf,parts


def scale_math(row):
    values=np.array([row.common_k,row.slow_own,row.fast_own20,row.effective_k],float)
    assert np.isfinite(values).all() and (values>0).all()
    assert row.effective_k==max(row.common_k,row.slow_own,row.fast_own20)
    if row.slow_n<13:assert row.slow_own==1.
    if row.fast_n<60:assert not row.fast_available
    if not row.fast_available:assert row.fast_own20==1.
    for field,upper in [('slow_last_label_end',row.risk_date),('fast_last_label_day',row.risk_date),
                        ('slow_last_known',row.trade_date),('fast_last_known',row.trade_date)]:
        stamp=row[field]
        assert pd.isna(stamp) or stamp=='' or stamp<upper,field


def load_own_scales():
    mf=read(CALIB/'manifest.json');assert mf['passed'] and mf['addendum_sha256']==RISK_ADD_PIN
    assert mf['parent_manifest_sha256']==FIRST_PIN
    assert mf['raw_risk_payload_sha256']==digest(RISK)
    path=CALIB/'scales.csv';assert digest(path)==mf['scales_sha256']
    original=pd.read_csv(path,float_precision='round_trip')
    public=pd.read_csv(PUB/'risk_scales.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(public,original,check_exact=True)
    assert len(original)==257 and original.trade_date.is_unique
    assert original.source_arm.eq('N1').all() and original.variant.eq(NEW[0]).all()
    assert original.trade_date.between('2020-01-02','2024-12-31').all()
    for _,row in original.iterrows():scale_math(row)
    return original.set_index('trade_date',verify_integrity=True)


def load_scores():
    name='csi1000-research-v2-signals-20261211-v1'
    mf=read(ROOT/'analysis'/name/'manifest.json');assert mf['passed']
    path=ROOT/'data'/name/'scores.parquet';assert digest(path)==mf['private_files_sha256']['scores.parquet']
    scores=pd.read_parquet(path,columns=['trade_date','security_id','feature_date','model_fit_date',
        'training_label_known_max','alpha_N1','fallback_N1'])
    assert len(scores)==257000 and not scores.duplicated(['trade_date','security_id']).any()
    assert scores.trade_date.between('2020-01-02','2024-12-31').all()
    validate_score_clock(scores,scores.training_label_known_max)
    scores=scores.rename(columns={'alpha_N1':'alpha_'+NEW[0],'fallback_N1':'fallback_'+NEW[0]})
    shape=pd.read_parquet(ROOT/'data/csi1000-alpha-shapes-20261211-v1/scores.parquet',
        columns=['trade_date','security_id','signal_date','alpha_hgb_cardinal','alpha_hgb_blend_cubic'])
    shape[HORIZON]=(shape.alpha_hgb_cardinal+shape.alpha_hgb_blend_cubic)*.5
    scores=scores.merge(shape[['trade_date','security_id','signal_date',HORIZON]],on=['trade_date','security_id'],validate='one_to_one')
    return {day:g.set_index('security_id',verify_integrity=True) for day,g in scores.groupby('trade_date')}


def matched_prefix(daily,scales):
    assert digest(FIRST/'manifest.json')==FIRST_PIN
    old=read(FIRST/'manifest.json');assert digest(FIRST/'daily.csv')==old['files_sha256']['daily.csv']
    different=scales.index[scales.effective_k.ne(scales.common_k)]
    end=min(different) if len(different) else '2025-01-01'
    x=daily.loc[daily.strategy.eq(NEW[0])&daily.trade_date.lt(end)].drop(columns='strategy').reset_index(drop=True)
    y=pd.read_csv(FIRST/'daily.csv',float_precision='round_trip')
    y=y.loc[y.strategy.eq('N1')&y.trade_date.lt(end)].drop(columns='strategy').reset_index(drop=True)
    pd.testing.assert_frame_equal(x,y,check_exact=True)
    return dict(first_scale_change=end if len(different) else None,exact_prior_sessions=len(x),
                exact_prior_decisions=int((scales.index<end).sum()))


def run():
    spec=prepared()
    base.NEW=NEW  # Process-local membership for unchanged independent check_plan.
    put(OUT/'attempt.json',dict(attempt=1,protocol_sha256=digest(OUT/'protocol.json')))
    mf,parts=verify_sources()
    own_scales=load_own_scales()
    daily=pd.read_csv(PUB/'daily.csv',float_precision='round_trip')
    decisions=pd.read_csv(PUB/'decisions.csv',float_precision='round_trip').set_index(KEY,verify_integrity=True)
    assert len(daily)==len(ARMS)*1212 and len(decisions)==len(ARMS)*257 and set(daily.strategy)==set(ARMS)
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
                    k=float(own_scales.loc[day,'effective_k']) if arm in NEW else float(src.effective_k)
                    sk=float(src.slow_k)
                    if arm in NEW:assert own_scales.loc[day,'common_k']==float(src.effective_k)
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
    assert len(result)==len(ARMS)*257 and len(q)==len(ARMS)*1212
    result.to_csv(OUT/'decisions.csv',index=False,mode='x');q.to_csv(OUT/'quality.csv',index=False,mode='x')
    receipt=dict(passed=True,development_only=True,post2024_access=False,
        study_manifest_sha256=digest(PUB/'manifest.json'),protocol_sha256=digest(OUT/'protocol.json'),
        accounts=len(ARMS),account_days=len(ARMS)*1212,decision_groups=len(ARMS)*257,optimized_groups=int(result.new.sum()),
        stock_rows=int(result.stock_rows.sum()),retained_decisions=int(result.retain.sum()),
        outer_flags=int(result.outer_flags.sum()),control_plan_rows_exact=control_plan_rows,
        controls_daily_exact=True,maximum_objective_error_nav=float(result.objective_error_nav.max()),
        ledger_max_errors=errors,bridge_max_errors=bridge_errors,engineering_prefix=matched_prefix(daily,own_scales),
        quality_scope='Missing source, invalid existing source, ST unknown and basket-outside exposures remain explicit; audit is not a no-gap or live-trading certification.',
        private_plan_parts_sha256=parts,source_pins=spec['source_pins'])
    put(OUT/'receipt.json',receipt)
    put(OUT/'manifest.json',dict(passed=True,development_only=True,study_manifest_sha256=receipt['study_manifest_sha256'],
        source_pins=spec['source_pins'],files_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))
    print('PASS complete independent v2 ownrisk financial audit')


def check():
    prepared();mf=read(OUT/'manifest.json');assert mf['passed'] and mf['development_only']
    for name,pin in mf['files_sha256'].items():assert digest(OUT/name)==pin,name
    assert digest(PUB/'manifest.json')==mf['study_manifest_sha256']
    print('PASS ownrisk public audit receipts; private stock reconstruction not claimed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','run','check']:g.add_argument('--'+mode,action='store_true')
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
