"""Read-only mechanism diagnosis of four existing fast-risk accounts.

No new alpha, mixed return series, mixed variance, portfolio optimization or Sharpe
is computed. --check reproduces diagnostics from the original public source files.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'analysis/csi1000-fast-risk-portfolios-20261211-v1'
OUTPUT=ROOT/'analysis/csi1000-fast-risk-mechanism-20261211-v1'
SOURCE_PIN='56bf53419fa0a191b19e21607296e8ff59b7ed1b4a9daa84fdf801c6fad6a98d'
ARMS=['hgb_cardinal_fast20','hgb_cardinal_fast60','hgb_blend_cubic_fast20','hgb_blend_cubic_fast60']
PERIODS=['2020-2024','2021-2024']+[str(y) for y in range(2020,2025)]
FILES=['daily.csv','metrics.csv','decisions.csv','realized_rolling_risk.csv']
CAPS={'te':.0064,'share':.04,'name':.004,'industry':.016,'beta':.04,'cash':.005}
PROTOCOL=dict(scope='Mechanism diagnosis of frozen existing accounts only, not a new candidate experiment',source_manifest_sha256=SOURCE_PIN,accounts=ARMS,periods=PERIODS,
    active_return='Daily net_return of each original account minus the same original executed passive_weekly. Correlate existing series only; do not average/combine them into a candidate.',
    pairs='All six unordered pairs of the four existing accounts, all seven fixed periods; Pearson, Spearman, sign and negative-day overlap, existing-account TE/fee/observed-path return differences.',
    risk='Existing account active sample SD ddof1 annualized sqrt252; independently cross-check source metrics. Published trailing20 windows are grouped by endpoint year without resetting on January1; windows overlap, counts are not independent events.',
    fees='Annual mean daily cost_fraction times252 and source annual_one_way_turnover. Observed-path gross arithmetic difference equals existing net arithmetic difference plus existing fee difference, not a frictionless counterfactual.',
    decisions='Use published effective_k/slow_k and target/postfill scalar diagnostics only. No stock risk factor/idiosyncratic decomposition can be inferred from these scalar aggregates.',
    planned_budget_caps=CAPS,near_cap_diagnostic_ratio=.95,turnover='Exclude the initial cash deployment decision from recurring turnover summaries; initial investment is not a standard 15% rebalance.',
    no_new_mixed_return_series=True,no_new_mixed_variance=True,no_new_sharpe=True,no_new_alpha=True,no_optimization=True,no_parameter_search=True,private_inputs_opened=0,holdout_accessed=False,
    inference='Descriptive development diagnostics only, no new significance tests, no claim of independent HGB models or portfolio diversification already realized. Root must lock any later experiment before it is run.')


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def write(p,value):
    with Path(p).open('x') as f:json.dump(value,f,indent=2,allow_nan=False,ensure_ascii=False);f.write('\n')


def choose(frame,period,column='trade_date'):
    if period=='2020-2024':return frame
    if period=='2021-2024':return frame.loc[frame[column].ge('2021-01-01')]
    return frame.loc[frame[column].str.startswith(period)]


def corr(a,b,rank=False):
    if rank:a=pd.Series(np.asarray(a)).rank().to_numpy();b=pd.Series(np.asarray(b)).rank().to_numpy()
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else np.nan


def load(source):
    assert digest(source/'manifest.json')==SOURCE_PIN
    m=json.loads((source/'manifest.json').read_text());assert m['validated'] and not m['holdout_accessed']
    for f in FILES:assert digest(source/f)==m['files_sha256'][f]
    daily=pd.read_csv(source/'daily.csv',float_precision='round_trip');metrics=pd.read_csv(source/'metrics.csv',float_precision='round_trip');decisions=pd.read_csv(source/'decisions.csv',float_precision='round_trip');rolling=pd.read_csv(source/'realized_rolling_risk.csv',float_precision='round_trip')
    for q in [daily,decisions,rolling]:assert q.trade_date.between('2020-01-01','2024-12-31').all() and not q.duplicated(['trade_date','strategy']).any()
    assert np.isfinite(daily.net_return).all()
    return daily,metrics,decisions,rolling


def calculate(source):
    daily,metrics,decisions,rolling=load(source)
    returns=daily.pivot(index='trade_date',columns='strategy',values='net_return');active=returns[ARMS].subtract(returns.passive_weekly,axis=0)
    assert active.shape==(1212,4) and np.isfinite(active).all(axis=None)
    account=[];pairs=[];risk_years=[];dec_stats=[];dec_pairs=[]
    first_decision=decisions.trade_date.min()
    for period in PERIODS:
        selected=choose(daily,period);selected_dec=choose(decisions,period);selected_roll=choose(rolling,period)
        dates=sorted(selected.trade_date.unique());a=active.loc[dates];stats={}
        metric_window='development' if period=='2020-2024' else 'common_2021_2024' if period=='2021-2024' else period
        for arm in ARMS:
            g=selected.loc[selected.strategy.eq(arm)];e=a[arm].to_numpy();te=float(np.std(e,ddof=1)*np.sqrt(252));fee=float(g.cost_fraction.mean()*252);turn=float(g.turnover_one_way.mean()*252)
            original=metrics.loc[metrics.window.astype(str).eq(metric_window)&metrics.strategy.eq(arm)].iloc[0]
            np.testing.assert_allclose([te,fee,turn],[original.tracking_error,original.annual_cost_fraction,original.annual_one_way_turnover],rtol=1e-12,atol=1e-15)
            stats[arm]=dict(period=period,strategy=arm,days=len(g),annual_arithmetic_net_active=float(np.mean(e)*252),existing_geometric_net_excess=float(original.geometric_net_excess),actual_active_te=te,annual_fee_fraction=fee,annual_one_way_turnover=turn,negative_active_days=int((e<0).sum()),cash_weight_mean=float(g.cash_weight.mean()),outside_weight_mean=float(g.outside_weight.mean()),maximum_missing_held_return_weight=float(g.missing_held_return_weight.max()))
            account.append(stats[arm])
            d=selected_dec.loc[selected_dec.strategy.eq(arm)].copy();assert np.isfinite(d[['effective_k','slow_k','planned_forecast_te_used']]).all(axis=None)
            recurring=d.loc[d.trade_date.ne(first_decision)]
            fields={'te':d.planned_forecast_te_used,'share':d.planned_whole_share,'name':d.planned_whole_name,'industry':d.planned_whole_industry,'beta':d.planned_whole_beta_style.abs(),'cash':d.planned_cash}
            result=dict(period=period,strategy=arm,decisions=len(d),mean_effective_k=float(d.effective_k.mean()),median_effective_k=float(d.effective_k.median()),p95_effective_k=float(d.effective_k.quantile(.95)),maximum_effective_k=float(d.effective_k.max()),mean_slow_k=float(d.slow_k.mean()),at_slow_floor_decisions=int(d.effective_k.eq(d.slow_k).sum()),mean_planned_signed_beta=float(d.planned_whole_beta_style.mean()),mean_recurring_planned_turnover=float(recurring.planned_turnover.mean()),maximum_postfill_used_forecast_te=float(d.postfill_forecast_te_used.max()))
            for key,value in fields.items():
                utilization=value/CAPS[key];result['mean_planned_'+key+'_utilization']=float(utilization.mean());result['p95_planned_'+key+'_utilization']=float(utilization.quantile(.95));result['planned_'+key+'_atleast95pct_cap_decisions']=int(utilization.ge(.95).sum())
            dec_stats.append(result)
        for left,right in itertools.combinations(ARMS,2):
            x=a[left].to_numpy();y=a[right].to_numpy();r1=selected_roll.loc[selected_roll.strategy.eq(left)].set_index('trade_date');r2=selected_roll.loc[selected_roll.strategy.eq(right)].set_index('trade_date')
            good=r1.trailing20_available&r2.trailing20_available;b1=r1.trailing20_exceeds_008&good;b2=r2.trailing20_exceeds_008&good
            pairtype='same_shape_different_halflife' if left.rsplit('_fast',1)[0]==right.rsplit('_fast',1)[0] else 'different_shape_same_halflife' if left.rsplit('_fast',1)[1]==right.rsplit('_fast',1)[1] else 'different_shape_different_halflife'
            sa,sb=stats[left],stats[right];net=sa['annual_arithmetic_net_active']-sb['annual_arithmetic_net_active'];fee=sa['annual_fee_fraction']-sb['annual_fee_fraction']
            pairs.append(dict(period=period,account_a=left,account_b=right,pair_type=pairtype,days=len(x),active_pearson=corr(x,y),active_spearman=corr(x,y,rank=True),same_sign_share=float(np.mean(np.sign(x)==np.sign(y))),opposite_sign_share=float(np.mean(x*y<0)),joint_negative_share=float(np.mean((x<0)&(y<0))),annual_te_a=sa['actual_active_te'],annual_te_b=sb['actual_active_te'],annual_te_a_minus_b=sa['actual_active_te']-sb['actual_active_te'],annual_fee_a_minus_b=fee,annual_net_arithmetic_a_minus_b=net,annual_observed_gross_arithmetic_a_minus_b=net+fee,trailing20_joint_available_days=int(good.sum()),trailing20_breach_a_days=int(b1.sum()),trailing20_breach_b_days=int(b2.sum()),trailing20_joint_breach_days=int((b1&b2).sum()),trailing20_either_breach_days=int((b1|b2).sum())))
            d1=selected_dec.loc[selected_dec.strategy.eq(left)].set_index('trade_date');d2=selected_dec.loc[selected_dec.strategy.eq(right)].set_index('trade_date');assert d1.index.equals(d2.index)
            ka=d1.effective_k.to_numpy();kb=d2.effective_k.to_numpy();gap=ka-kb;ratio=ka/kb
            dec_pairs.append(dict(period=period,account_a=left,account_b=right,pair_type=pairtype,decisions=len(ka),k_pearson=corr(ka,kb),k_spearman=corr(ka,kb,rank=True),mean_k_a=float(ka.mean()),mean_k_b=float(kb.mean()),mean_k_a_minus_b=float(gap.mean()),mean_absolute_k_gap=float(np.abs(gap).mean()),maximum_absolute_k_gap=float(np.abs(gap).max()),maximum_gap_date=str(d1.index[np.abs(gap).argmax()]),median_k_a_over_b=float(np.median(ratio)),p05_k_a_over_b=float(np.quantile(ratio,.05)),p95_k_a_over_b=float(np.quantile(ratio,.95)),share_k_a_gt_b=float(np.mean(ka>kb)),mean_planned_te_utilization_a=float((d1.planned_forecast_te_used/.0064).mean()),mean_planned_te_utilization_b=float((d2.planned_forecast_te_used/.0064).mean()),mean_planned_share_utilization_a=float((d1.planned_whole_share/.04).mean()),mean_planned_share_utilization_b=float((d2.planned_whole_share/.04).mean()),mean_planned_name_utilization_a=float((d1.planned_whole_name/.004).mean()),mean_planned_name_utilization_b=float((d2.planned_whole_name/.004).mean())))
    for arm in ARMS:
        total=int(rolling.loc[rolling.strategy.eq(arm),'trailing20_exceeds_008'].sum())
        for year in range(2020,2025):
            g=rolling.loc[rolling.strategy.eq(arm)&rolling.trade_date.str.startswith(str(year))];valid=g.loc[g.trailing20_available];breach=valid.loc[valid.trailing20_exceeds_008];run=longest=0
            for flag in g.trailing20_exceeds_008:
                run=run+1 if flag else 0;longest=max(longest,run)
            risk_years.append(dict(strategy=arm,year=year,calendar_days=len(g),available_trailing20_days=len(valid),breach_days=len(breach),fraction_available_days_above=float(len(breach)/len(valid)),share_of_whole_period_breaches=float(len(breach)/total),maximum_trailing20_te=float(valid.trailing20_tracking_error.max()),peak_window_end_date=str(valid.loc[valid.trailing20_tracking_error.idxmax(),'trade_date']),first_breach_window_end_date=str(breach.trade_date.min()) if len(breach) else '',last_breach_window_end_date=str(breach.trade_date.max()) if len(breach) else '',longest_consecutive_breach_window_end_days=longest))
    return {'existing_accounts.csv':pd.DataFrame(account),'account_pairs.csv':pd.DataFrame(pairs),'short_risk_years.csv':pd.DataFrame(risk_years),'decision_account_stats.csv':pd.DataFrame(dec_stats),'decision_pairs.csv':pd.DataFrame(dec_pairs)}


def recommendation(outputs):
    p=outputs['account_pairs.csv'];d=outputs['decision_account_stats.csv'];years=outputs['short_risk_years.csv']
    cross=p.loc[p.pair_type.eq('different_shape_same_halflife')];within=p.loc[p.pair_type.eq('same_shape_different_halflife')]
    text=['# 原账户机制诊断（未运行新候选）','', '本组只分析冻结四账户，不计算混合收益、混合方差或新Sharpe，不产生新alpha，也不调半衰期或风险参数。', '', '同半衰期的两种HGB变换有中等正相关，存在可验证的持仓/收益互补；同一变换的HL20/60高度相似，不宜当作独立alpha来源。两种变换仍同源于同一HGB模型，不能称独立模型。','']
    for period in PERIODS:
        z=cross.loc[cross.period.eq(period)];text.append(f"- {period}: 两源HL20/60净主动Pearson="+'/'.join(f'{v:.6f}' for v in z.active_pearson)+'.')
    text+=['','## 优先级建议','', '下一次可证伪实验优先固定50/50两源alpha，而非混合同源的两个半衰期；稳健分歧惩罚版本可作为事前锁定的配对机制消融。这里没有构造其收益、风险或最优权重，不能据相关性宣布组合改善。所有金融设定和新实验仍须由root先锁定。', '', '风险估计分解同样值得做，但应先是只读归因：公开decisions只有总预测TE、k和约束标量，无法区分F误差、D误差、股票相关结构或未知退出持仓。不能据这份聚合数据选择新的F/D窗长、因子或股票权重。', '', '主动份额接近4%目标上限，预测TE未在每次都达到0.64%，k变化不等同于持仓按1/sqrt(k)统一缩放。比较等权/稳健alpha时必须保留完整成本、锁仓、篮外和现金路径，不能以原净值简单平均代替重优化/执行。', '', '短20日风险超线在2020、2024集中且窗口重叠；超线端点数不是独立冲击次数。费用差是已实现路径差，净收益加回费用不是无摩擦反事实。', '', '所有结果来自已反复查看的2020–2024开发期，2025–2026未读。固定参考估值carry和历史篮子的条件研究局限继续存在。']
    return '\n'.join(text)+'\n'


def build(output):
    if output.exists():raise FileExistsError('Use a new immutable output directory')
    output.mkdir(parents=True);write(output/'protocol.json',PROTOCOL)
    frames=calculate(SOURCE)
    for name,q in frames.items():q.to_csv(output/name,index=False)
    (output/'RECOMMENDATION.md').write_text(recommendation(frames))
    write(output/'summary.json',dict(passed=True,holdout_accessed=False,accounts=4,periods=7,pair_rows=42,decision_pair_rows=42,short_risk_year_rows=20,new_mixed_return_series_computed=False,new_mixed_variance_computed=False,new_sharpe_computed=False,private_inputs_opened=0,parameter_search=False))
    write(output/'manifest.json',dict(protocol='fast_risk_mechanism_v1',holdout_accessed=False,source_manifest_sha256=SOURCE_PIN,source_files_sha256={f:digest(SOURCE/f) for f in FILES},code_sha256=digest(Path(__file__)),files_sha256={p.name:digest(p) for p in output.iterdir()}))
    check(output);print('READY '+digest(output/'manifest.json'))


def check(output):
    m=json.loads((output/'manifest.json').read_text());assert m['source_manifest_sha256']==SOURCE_PIN and not m['holdout_accessed'] and m['code_sha256']==digest(Path(__file__))
    for f,h in m['source_files_sha256'].items():assert digest(SOURCE/f)==h
    for f,h in m['files_sha256'].items():assert digest(output/f)==h
    assert json.loads((output/'protocol.json').read_text())==PROTOCOL
    actual=calculate(SOURCE)
    for name,expected in actual.items():
        published=pd.read_csv(output/name,float_precision='round_trip');pd.testing.assert_frame_equal(published,expected,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-14)
    assert (output/'RECOMMENDATION.md').read_text()==recommendation(actual)
    s=json.loads((output/'summary.json').read_text());assert not s['new_mixed_return_series_computed'] and not s['new_mixed_variance_computed'] and not s['new_sharpe_computed'] and s['private_inputs_opened']==0
    print('PASS original-account descriptive diagnostics only; no mixed portfolio or private inputs')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUTPUT);p.add_argument('--check',action='store_true');a=p.parse_args();check(a.output) if a.check else build(a.output)
