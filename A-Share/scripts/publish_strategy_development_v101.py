"""One compact report of the implemented system, including negative findings."""
from __future__ import annotations
import json
import os
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256
from quant_research import research_figures_v98 as fig
from build_factors_v82 import save

B = ROOT / 'data/processed/a_share_strategy_development_v101'
S = ROOT / 'data/processed/a_share_final_evaluation_v88'
FIG = ROOT / 'docs/figures/development_v101'


def table(headers, rows):
    return pd.DataFrame(rows, columns=headers).to_markdown(index=False, disable_numparse=True)


def main():
    for name in ['analysis', 'provenance', 'model_audit']:
        path = B / ('model_audit/acceptance.json' if name == 'model_audit' else name + '_acceptance.json')
        require(json.loads(path.read_text())['status'] == 'PASS', 'Missing ' + name)
    require(json.loads((B/'dated_objective_audit/acceptance.json').read_text())['status']=='PASS','Dated-cost primal KKT audit missing')
    model_audit = json.loads((B/'model_audit/audit_report.json').read_text())
    forecast_values = sum(r['prediction_audit']['prediction_rows'] for r in model_audit['records'])
    test_count = int(re.search(r'(\d+) passed',(B/'tests.log').read_text()).group(1))
    decision = json.loads((B / 'decision.json').read_text())
    all_rows = pd.read_csv(B / 'all_trial_metrics.csv')
    dev = all_rows.loc[all_rows.stage == 'development']
    pairs = pd.read_csv(B / 'development_pairs.csv')
    summary = pd.read_csv(B / 'paired_summary.csv')
    best_group = decision['best_observed_admissible_group']
    best = dev.loc[dev.group == best_group].set_index('label')
    candidate_specs = {label: json.loads((ROOT / row.folder / 'receipt.json').read_text())['spec'] for label, row in best.iterrows()}
    candidate = candidate_specs['close5d']
    family = str(best.loc['close5d', 'model_family'])
    description = '4个价格风险因子，不拟合预测模型' if family == 'price_volume_rule' else family + '预测与固定先验'
    description += f"；每袖候选{candidate['names_total']}、ADV门槛{candidate['adv_floor_cny']/1e8:g}亿元、目标个股上限{candidate['stock_cap']:.1%}"
    if 'cost_policy' in candidate:
        cost_name='分方向历史税费' if candidate['cost_policy']=='dated_linear' else '分方向历史税费＋幂冲击'
        reference='实际库存减其他袖目标' if candidate['previous_reference']=='actual_net' else '上次目标仓位'
        description += f"；{cost_name}，起点为{reference}，额外平滑{candidate['extra_smoothing']*1e4:g}bp"
    else:
        description += '；控制版风险与15bp目标换手平滑'
    effective = dict(capital_cny=100000000, long_only=True, sleeves=5, target_gross=.99,
        candidate_names=candidate['names_total'], retain_multiple=candidate['retain_multiple'], resize_band=candidate['resize_band'],
        name_cap=candidate['stock_cap'], beta_cap=candidate['beta_cap'], adv_floor_cny=candidate['adv_floor_cny'],
        signal='-.25 mean(rank(vol60,downside60,residual60))-.30rank(beta60)' if family=='price_volume_rule' else 'model rank plus declared style priors',
        input_factors=4 if family=='price_volume_rule' else (197 if family=='ridge' else 279),
        fitted_model=None if family=='price_volume_rule' else family,
        cost_policy=candidate.get('cost_policy','fixed15bp'), previous_reference=candidate.get('previous_reference','old_target'),
        extra_smoothing=candidate.get('extra_smoothing',0), execution_unchanged=True,
        labels=['close5d','open5d'], model_label_fitting_end_exclusive='2025-01-01')
    save(B / 'candidate_recipe.json', dict(group=best_group, model_family=family, description=description, effective=effective,
        raw_receipt_specs=candidate_specs, inherited_unused_fields=['depth','family','variant82','kind'],
        receipt_sha256={label: row.receipt_sha256 for label, row in best.iterrows()},
        independent_test=False, promoted=bool(decision['promotion_passed'])))
    old = dev.loc[dev.source_cohort == 'sealed_v88'].set_index('label')
    titles = {
        'sealed_v88::catboost::full_catboost': '原冻结策略',
    }
    group_names = {}
    # Representative, explicitly named ablations; full family remains in CSV.
    requests = [
        ('sealed_v88', None, None, '原冻结策略'),
        ('development_v90', 'cov_rank', None, '完整协方差'),
        ('development_v90', 'cal_blend_diagonal', None, '收益校准（暴露不足）'),
        ('conditional_domain_v91_development', 'pool_retrained_m10_full', None, '候选池重训 CatBoost'),
        ('conditional_ridge_v92_development', 'pool_retrained_m10_diagonal', None, '候选池重训 Ridge'),
        ('conditional_rules_v94_development', 'recent5_ic_rule', None, '近五年因子 IC 规则'),
        ('soft_selection_v95_development', 'wide_retrained_cost30', 'catboost', '600候选＋30bp平滑'),
        ('price_only_v97_development', 'model_without_quality', None, '移除质量先验'),
        ('price_only_v97_development', 'price_only', None, '仅价格风险信号'),
    ]
    selected_groups = []
    for cohort, policy, family, title in requests:
        rows = dev.loc[dev.source_cohort == cohort]
        if policy is not None: rows = rows.loc[rows.policy == policy]
        if family is not None: rows = rows.loc[rows.model_family == family]
        groups = rows.group.unique()
        require(len(groups) == 1, 'Ambiguous representative ablation ' + title)
        selected_groups.append(groups[0]); group_names[groups[0]] = title
    for prefix, title in [('ranking_loss_v98', '排序损失（本组局部最佳）'), ('dated_costs_v100', '日期成本优化（本组局部最佳）')]:
        candidates = pairs.loc[pairs.group.str.startswith(prefix) & pairs.admissible]
        if len(candidates):
            group = candidates.iloc[0].group
            selected_groups.append(group); group_names[group] = title
    if best_group not in selected_groups:
        selected_groups.append(best_group); group_names[best_group] = '当前可行候选'
    best_name = group_names[best_group]
    ablation = []
    for group in selected_groups:
        r = pairs.loc[pairs.group == group].iloc[0]
        ablation.append(dict(policy=group_names[group], close5d_sharpe=r.close5d_sharpe,
                             open5d_sharpe=r.open5d_sharpe, admissible=bool(r.admissible)))
    pd.DataFrame(ablation).to_csv(B / 'report_ablation.csv', index=False)
    fig.workflow(FIG / 'workflow', predictor='CatBoost / Ridge / 规则', allocator='风险、换手、日期成本')
    fig.timing(FIG / 'timing')
    fig.ablation(pd.DataFrame(ablation), FIG / 'ablation')
    curve = []
    annual = pd.read_csv(B / 'annual_results.csv')
    for label in ['close5d', 'open5d']:
        row = best.loc[label]; n = pd.read_parquet(ROOT / row.folder / 'nav.parquet')
        curve.extend(dict(date=d, series='当前候选 ' + label, nav=v/1e8) for d, v in zip(n.trade_date, n.nav))
    n = pd.read_parquet(ROOT / old.loc['close5d', 'folder'] / 'nav.parquet')
    curve.extend(dict(date=d, series='原冻结 close5d', nav=v/1e8) for d, v in zip(n.trade_date, n.nav))
    benchmark = pd.read_parquet(S / 'benchmark/csi300_total_return.parquet')
    curve.extend(dict(date=d, series='沪深300全收益（未扣费）', nav=v)
                 for d, v in zip(benchmark.trade_date, np.cumprod(1+benchmark.total_return)))
    fig.nav_drawdown(pd.DataFrame(curve), FIG / 'nav')
    annual_selected = annual.loc[annual.group == best_group].copy()
    annual_selected['series'] = annual_selected.label
    fig.annual(annual_selected, FIG / 'annual')
    cost_points = []
    for group in selected_groups:
        r = dev.loc[(dev.group == group) & (dev.label == 'close5d')].iloc[0]
        cost_points.append(dict(policy=group_names[group], sharpe=r.sharpe, annual_turnover=r.annual_turnover, mean_gross=r.mean_gross))
    # Label only the main mechanisms, avoiding a dense overlapping scatter.
    keep = [0, 2, 6, 8] + ([len(cost_points)-1] if len(cost_points)-1 not in [0, 2, 6, 8] else [])
    fig.cost_risk(pd.DataFrame([cost_points[i] for i in keep]), FIG / 'cost_risk')
    c, o = best.loc['close5d'], best.loc['open5d']
    conclusion = ('达到本轮观察区间和历史配对门槛；仍需未来未见数据确认。' if decision['promotion_passed'] else
                  '尚未达到Sharpe≥1.5及跨区间升级门槛，保留原冻结策略作研究对照，不将局部最优升级为有效策略。')
    report = rf'''# A股横截面选股：从点时数据到可成交组合

## 1. 研究问题与结论

研究收盘后可获得的股票因子，能否预测下一交易日起的五日相对收益，并在1亿元、只多、手续费及分钟容量约束下兑现。2006–2009用于预热，2010–2024用于历史选型；2025-01-02至2026-11-25已经多次查看，本轮明确作为**开发评估区间**，不能称为独立留出测试。模型参数拟合仍只使用2025年前已成熟标签。

原冻结CatBoost策略的close/open净Sharpe为0.859/0.743；本轮可行候选“{best_name}”为**{c.sharpe:.3f}/{o.sharpe:.3f}**，实际平均股票暴露{c.mean_gross:.1%}/{o.mean_gross:.1%}。{conclusion}本轮汇总{decision['current_completed_accounts']}个当前版本完整账户，含对照和数值重放，不是独立策略样本数；全部逐账本审核，全试验及失败修复记录保留。

![图 1 全流程。](docs/figures/development_v101/workflow.png)

*图 1　数据、训练、持仓、成交和净值依次连接；Y仅用于成熟后的训练及评估，不参与当时的股票筛选。*

## 2. 数据：下载、修复与公司行动

日线来自BaoStock及免费公开补档；五分钟原档来自OpenFinMind、StockChina-Minute、neigezhu等归档，按稳定证券标识、交易日历和证券日交叉补缺。保存来源、请求、原文件哈希和修订证据，保留退市历史。五分钟档案用于交易端点与成交模拟，因子仍以日线计算。

采集按证券/年份分片，保存下载状态、校验和及补档队列，限速重试、断点续传。已有五分钟柱直接规范化；一分钟和逐笔按交易时段合并为五分钟的首开、最高、最低、末收，成交量与金额求和。统一结束时刻和沪深交易时钟，不用价格插值伪造交易；股/手按来源及交叉检查换算，不能把所有成交股数强制取整为100股。

**表 1　数据规模及可用边界。**

{table(['数据','规模 / 范围','用途与限制'],[
 ['日线历史','16,426,883行；2006–2026-11-25','公司行动、因子预热、原价记账'],
 ['研究日表','12,448,093行；2010–2024','279候选因子；状态筛选后模型行11,448,840'],
 ['五分钟原档','644,029,909根；32,210分区','坏柱活动视图隔离；早期缺档不填造'],
 ['开发预测矩阵','2,280,693行；458个信号日','2025-01-02至2026-11-24；最后执行日11-25'],
 ['实际账户','459个交易日','初始1亿元现金；不按年度重置，不强制期末清仓']])}

原档有值不等于端点可成交：零成交的延续报价不能生成交易标签；异常股数按真实股数修复，例如80股、368元的均价是4.60元。000018在2013-06-21的错收盘9.92元已按证据改为10.03元，阻止错误连接继续污染复权、因子及标签。分钟量与日线量小幅不一致可接受，价格、股数、金额不允许数量级错配。缺失端点的Y保持缺失，不把该股票从当时预测池删除；这能防止按未来筛池，仍不能消除缺失Y与退市、流动性相关的训练样本选择偏差。

### 2.1 只按真实公司行动连接价格

在真实除权除息生效日，设前收为$C_{{t-1}}$、每股现金红利为$D_t$、送转比例为$b_t$、配股比例和价格为$r_t,K_t$：

$$
R_t=\frac{{C_{{t-1}}-D_t+r_tK_t}}{{1+b_t+r_t}},\qquad a_t=\frac{{R_t}}{{C_{{t-1}}}},\qquad \widetilde P_s^{{(T)}}=P_s\prod_{{u=s+1}}^T a_u.
$$

普通隔夜跳空保留，不能用前收与开盘的差值猜测分红。公告核验生效日及条款，停牌期间累计行动在复牌连接处核对；无法解释的连接建立新价格段，跨段Y缺失。模型使用截至当日的因果尺度计算价格比值，展示曲线才重新锚定；同日所有分钟价使用相同尺度，原始成交股数、金额保留。

茅台2024-06-19：前收1521.50元、每股红利30.876元，理论参考价1490.624元，供应商按分记1490.62元。连接比例为1490.62/1521.50，当日参考价调整收益为$1501/1490.62-1$。实际持股经济收益另由股数、原价和红利到账核算；它与参考价复权收益不严格等同。

![图 2 全历史公司行动影响。](docs/figures/full_v60/moutai.png)

*图 2　茅台2006–2024年全研究期原价、供应商比例复权及公告核验后复权；对数轴帮助比较长期变化，未新增展示2025–2026个股曲线。*

本轮全股票日历补齐769个实际分配事件，余下6项有公告证明不向原股东分配，原775项缺口全部解释。价格连接比例与实际分配比例分别保存；除息日调整参考价，现金到账日才入现金，送转到账及可卖日分别处理。配股按可用现金认购，未认购如实损失。**复权价用于因子和Y，实际权益账本只用原价、真实股数和现金记一次**，避免重复分红。

财务倍数没有逐条公告时间及修订版本。本项目沿用“供应商已处理available date”的研究假设，不能据本地检查证明财务PIT完全无泄露；因此另设完全不使用财务特征或模型的价格风险对照。

## 3. 因子与输入输出预处理

因子库共279列：61列控制、32列价格结构、162列历史候选及24列扩展。不是每个模型都吃279列：线性家族另用197列去冗余池，森林有240列池，价格风险规则仅用4列。去冗余只按2020年前覆盖率和因子间相关性，未按测试IC选因子。[完整定义](config/factor_catalog_v82.json)与源代码对应。

训练前缀抽样中，218列扩展的204列与61控制列的最大绝对秩相关低于0.90；低相关只是减少重复信息，不代表能预测收益。

**表 2　代表性因子；价格比值使用因果复权，市值代理保留原价及股数。**

{table(['类别','示例定义','边界'],[
 ['价值 / 质量代理',r'$1/PE,\ 1/PB,\ PB/PE$','不冒充带公告版本的真实财报质量'],
 ['市值 / 规模代理',r'$\log(C\times volume/turnover)$','使用原价与股数；换手率按小数，零换手不反推'],
 ['动量 / 反转',r'$\widetilde C_t/\widetilde C_{{t-n}}-1$','窗口只向后；短周期可作为反转输入'],
 ['风险',r'$\sigma_{{60}},\ \sigma^{{down}}_{{60}},\ \sigma^{{resid}}_{{60}},\ \beta_{{60}}$','单因子回归、有效连续收益'],
 ['趋势 / 路径',r'$R^2(\log C\sim t),\ \lvert\sum r\rvert/\sum\lvert r\rvert$','线性趋势拟合与路径效率'],
 ['流动性 / 价格结构',r'$\operatorname{{mean}}(\lvert r\rvert/amount),\ \sum gap^2/\sum(gap^2+intra^2)$','Amihud及隔夜方差占比']])}

缺失X按当日有限截面中位数填补，全缺填0；源正负inf保留顺序，模型矩阵显式有限编码。RankX并列取平均秩，Z按当日总体标准差并截断±3；raw保留单位。源值、填补值及模型矩阵分开，Y从不填补。

$$
X^{{rank}}_{{i,t}}=2\frac{{\operatorname{{rank}}(x_{{i,t}})-1}}{{N_t-1}}-1,\qquad Y^{{median}}_{{i,t}}=y_{{i,t}}-\operatorname{{median}}_{{j:\,y_{{j,t}}\ \mathrm{{finite}}}}y_{{j,t}}.
$$

单只股票截面RankX置0。Y的中心化、Z和秩仅在标签成熟后用于拟合；这些未来截面统计不进入预测输入。价格段、滚动窗口、缺失规则已做历史截断与独立公式抽查：双实现交叉检查50,509,809个有限值；新增24列独立标量抽查8,728个值，属于抽查，不声称每个单元独立复算。

**表 3　197列Ridge的XY配对；2010起训练、五个年度切分的净Sharpe中位数，close/open。**

{table(['X / Y','净Sharpe'],[['RankX / 中位数中心化','1.344 / 1.221'],['raw / 中位数中心化','1.279 / 1.250'],['Z / 中位数中心化','1.314 / 1.240'],['RankX / raw','1.330 / 1.224'],['RankX / Z','1.346 / 1.246'],['RankX / RankY','1.345 / 1.278']])}

RankX作为可比控制，不把Ridge结果外推为所有模型最优。新增CatBoost的Z和RankY训练仍未使完整策略通过升级门槛；预处理应按模型及净收益共同验收。

![图 3 因子训练强度的延续性。](docs/figures/research_v82/factor_bins.png)

*图 3　197列因子按训练期绝对IC分10组、训练期定方向，在2020–2024流动性合格股票上评价。组号与研究IC秩相关close/open为0.78/0.81；右图为重叠五日毛收益差，未扣成本，不能当成组合净收益。*

## 4. 标签、成熟时点与模型训练

$$
y_t^{{close5d}}=\frac{{\widetilde P_{{t+6,14:55}}}}{{\widetilde P_{{t+1,14:55}}}}-1,\qquad y_t^{{open5d}}=\frac{{\widetilde O_{{t+6}}}}{{\widetilde O_{{t+1}}}}-1.
$$

close标签端点为结束于14:55的五分钟柱收盘价，要求该柱有成交；实际回测按14:50–14:55窗口VWAP加成本成交，两者存在执行基准偏差，不假设能按柱收盘价无成本成交。t收盘取得X，t+1执行，t+6同一时钟退出；t+7保守成熟。训练严格要求known_date早于切分日，不能简单删5行代替交易日历和成熟时点检查。未成熟尾部仍可预测，不能按未来Y可用性筛股。

![图 4 两种执行时钟。](docs/figures/development_v101/timing.png)

*图 4　标签均覆盖五个交易区间；t+7表示可加入训练的时点。实际缓冲与续持不等于逐笔强制五日清仓。开盘方案按旧库存承担隔夜、新成交库存承担日内收益，统一按收盘净值记账。*

历史五组均从2010开始训练，分别于2020/2021/2022/2023/2024年初静态切分，测试至2024年底；窗口重叠，只描述稳健性。另比较扩展、滚动5/8年及1/3/6个月更新，均只纳入当时成熟Y。Ridge每6个月更新的close/open中位Sharpe：静态1.344/1.221、扩展1.371/1.260、滚动5年1.347/1.284、滚动8年1.356/1.256；局部结果不直接替换整个框架。

回归的基准损失为$L=\frac1T\sum_t\frac1{{n_t}}\sum_i\frac12(Y_{{i,t}}-f_\theta(X_{{i,t}}))^2$，每天总权重相同；线性惩罚、树叶正则和排序损失分别记录参数，不混为同一个正则系数。

**表 4　模型与固定参数；截距不惩罚，按日期等权，无测试期early stopping。**

{table(['模型','配置 / 损失'],[
 ['无参数规则','RankX或Z；训练IC定方向等权 / IC权重，按绝对权重和归一'],
 ['OLS / Ridge / Lasso / ElasticNet','SVD截断1e-8；L2=0.01；L1=2e-5；EN=4e-5且L1比例0.5'],
 ['RF / ExtraTrees','128树，深12，叶最少256；bootstrap=0.1，每节点30变量'],
 ['XGBoost','300轮，深5，lr=0.035，min_child_weight=256；行/列0.75/0.8，L2=100'],
 ['GBDT','240轮，31叶，深6，lr=0.04，叶最少256'],
 ['CatBoost控制','279列；240轮，深6，lr=0.04，L2=100；Bernoulli=0.75，seed42，RMSE'],
 ['条件域 / 排序模型','同279列和CatBoost参数；候选600股训练，RMSE或PairLogit']])}

**表 5　历史模型代表对照；相同执行、风格先验与风险优化，五切分净Sharpe中位数。**

{table(['模型 / 因子池','close / open'],[
 ['OLS / 197','1.318 / 1.221'],['Ridge / 197','1.344 / 1.221'],
 ['Lasso / 197','1.348 / 1.238'],['ElasticNet / 197','1.348 / 1.238'],
 ['RF＋ExtraTrees秩组合 / 240','1.302 / 1.286'],['XGBoost / 240','1.355 / 1.259'],
 ['GBDT / 240','1.326 / 1.253'],['CatBoost / 279','1.334 / 1.335'],
 ['RankX方向等权 / 197','1.099 / 1.080'],['RankX IC加权 / 197','1.098 / 1.055'],
 ['Z方向等权 / 197','1.031 / 1.013'],['Z IC加权 / 197','1.046 / 1.013']])}

模型与因子池共同变化，不把本表当作架构纯对照；RF/ET净值是两者等秩组合，不能冒充单模型结果。扩池也非单调改善：Ridge的61/197/279列分别为1.326/1.298、1.344/1.221、1.393/1.275；各设置仍需完整策略及时间外检查。

规则权重只用成熟训练期每日RankIC的均值：方向等权取sign(IC)，IC加权取IC。目标域实验先按已知流动性和质量/风险先验选600股，RankX仍在当日完整合格截面计算；600股模型不读取未来股票状态或收益。候选域研究期旧/新模型IC：close约0.0546/0.0538、open约0.0533/0.0598；开发期约0.0500/0.0510、0.0517/0.0536。IC为正，仍不保证成本后的组合获利。

排序损失在同一天内配对，每天最多1000对、权重和1000；普通配对与“收益差×赢家前10%权重”配对对照。所有赢家/输家及权重只从切分前成熟标签构造，不在开发收益上拟合参数：

$$
L_{{rank}}=\sum_{{t,(i,j):y_i>y_j}}\omega_{{ij,t}}\log\left(1+\exp\left[-(f_i-f_j)\right]\right).
$$

## 5. 从模型分数到持仓权重

当前可行候选的具体配置：**{description}**。它与原冻结策略分别保存，不把无模型的改善归功于机器学习。

控制策略先将模型预测转全截面秩，配合固定先验：$s_i=0.20m_i+0.25q_i-0.25v_i-0.30b_i$。q为5个估值/质量代理均秩，v为总/下行/残差波动均秩，b为beta秩。纯价格对照只保留$-0.25v_i-0.30b_i$，完全不调用含财务输入的模型；“仅移除质量先验”仍有模型内财务输入，两者区别明确。

1亿元、99%股票目标、五袖每天刷新一袖；每袖200候选，旧股在前400名内保留，股数变化≤10%不调。新买入排除当时已知ST/*ST、停牌、退市、上市不足30自然日及ADV20不足5000万元。600候选软选择、提高ADV门槛、降低个股上限均设配对账户。候选数不是实际持仓数；连续入选和未成交可使持有超过5日。

$$
\max_w\ \alpha^\top w-50w^\top\Sigma w-0.0015\|w-p\|_1,\quad \alpha_i=0.002\operatorname{{rank}}_{{sym}}(s_i),\quad \mathbf1^\top w=1,\quad 0\le w_i\le0.03,\quad \beta^\top w\le0.65.
$$

风险矩阵为60日残差方差对角项加市场单因子项；beta截断[-1,3]、残差日波动[0.5%,15%]、市场日波动[0.3%,4%]。beta不可行时记录最小可行值。p为上次目标权重，区别于真实库存；另比较扣除其他袖目标后的实际净库存。约束针对刷新袖，价格漂移、其他袖和未成交可使账户实际权重偏离，不能声称账户永远满足3%硬上限。

固定61列森林组合的历史权重对照：风险/换手优化的close/open净Sharpe中位数为1.222/1.156，等权为0.779/0.770，按评分秩配权为0.710/0.712。它支持检验风险和换手，而非只优化预测IC；不能直接证明任何模型都用同一权重最优。

完整协方差、用历史OOF预测校准收益量级、实际库存成本及更强平滑均有对照。收益校准方案看似改善Sharpe，但暴露仅74%–76%，未达90%要求，明确拒绝。日期成本优化进一步比较分方向手续费及平方根冲击：

$$
\mathcal C(w)=\sum_i\left[c_i^+(w_i-p_i)_++c_i^-(p_i-w_i)_++\kappa_i|w_i-p_i|^{{3/2}}\right],\qquad \kappa_i=\frac23\times0.5\sigma_{{20,i}}\sqrt{{B/ADV_{{20,i}}}}.
$$

c按执行日税费、已知报价、代表性50万元子订单估算，B为本袖资金；此处是调仓效用中的成本代理，真实账本仍按实际订单扣费一次。近似冲击与未来实际VWAP/分单可能有偏差。所有QP/幂锥结果独立验KKT、可行性和对偶残差，不因求解器返回成功就直接接收。

![图 5 调仓收益与换手。](docs/figures/development_v101/cost_risk.png)

*图 5　close执行时钟的代表方案；颜色为实际平均股票暴露。低换手、低风险和低仓位是不同机制，暴露不足的结果不参与升级。*

## 6. 回测：真实库存、成交与权益

close：14:45已知报价定量，14:50–14:55真实VWAP加不利价差和冲击成交。open：前收及已确认行动定量，官方开盘价加成本成交；首5分钟量的5%作为经批准的竞价容量代理，不能证明真实集合竞价可成交量。

统一参与率5%，T+1、交易单位、涨跌停、停牌及部分成交约束；未成交目标与真实库存分别维护，不强写成交。印花税、过户、经手/证管费按历史日期，券商净佣金2.313bp及每子订单最低5元为合同假设。半价差至少2bp或半个报价单位，波动/ADV平方根冲击系数0.5，执行成本只在成交价与现金中计一次；股息按投资者税前口径，未计投资者特定股息税。

每天按原价收盘计值：旧库存承担昨收至成交的收益，新成交库存承担成交至今收收益；每袖独立归因并与总现金、持股、应收权益守恒。开盘新权重不倒用于隔夜；临近收盘成交后仍计14:55至最终收盘的损益。分红到账、送转、新股可卖日和认购支出分别记账，不能用复权价再加红利。

## 7. 对照结果、净值与可复核结论

![图 6 本轮代表消融。](docs/figures/development_v101/ablation.png)

*图 6　同一开发区间、相同资金与执行约束；灰色方案暴露不足。排序损失、日期成本行注明组内局部最佳，其余明确固定方案；全量试验不因表现差而删除。*

**表 6　代表方案历史五切分与开发期Sharpe；历史缺少五切分时不补造。**

'''
    compare = []
    for group in selected_groups:
        r = pairs.loc[pairs.group == group].iloc[0]; h = summary.loc[summary.group == group].set_index('label')
        values = []
        for label in ['close5d', 'open5d']:
            if label in h.index and bool(h.loc[label, 'five_cuts']):
                z = h.loc[label]; values.append(f'{z.sharpe_median:.3f} [{z.sharpe_min:.3f}, {z.sharpe_max:.3f}]')
            else: values.append('未做完整五组')
        # Frozen strategy history uses the exact replayed V91 controls.
        if group.startswith('sealed_v88'):
            values = []
            for label in ['close5d', 'open5d']:
                z = summary.loc[(summary.group == 'conditional_domain_v91::catboost::control') & (summary.label == label)].iloc[0]
                values.append(f'{z.sharpe_median:.3f} [{z.sharpe_min:.3f}, {z.sharpe_max:.3f}]')
        compare.append([group_names[group], *values, f'{r.close5d_sharpe:.3f} / {r.open5d_sharpe:.3f}', '合格' if r.admissible else '暴露/风险不合格'])
    report += table(['方案','历史close中位数 [最小, 最大]','历史open中位数 [最小, 最大]','开发close / open','可行性'], compare)+'\n\n'
    report += '五组窗口重叠，不能把五组平均当成独立验证；纯价格对照的较好近期结果也不证明模型学到了alpha。更复杂的协方差、候选域训练、排序损失和成本优化，必须同时通过收益、暴露、跨区间和账本检查。\n\n'
    report += '**表 7　当前可行候选的真实净收益、仓位与成本；不是独立测试成绩。**\n\n'
    report += table(['执行','区间收益','CAGR','Sharpe','Calmar','最大回撤','股票暴露','年换手','费用 / 滑点(万元)','有效持股数'],[
        [label, f'{r.total_return:.2%}', f'{r.cagr:.2%}', f'{r.sharpe:.3f}', f'{r.calmar:.3f}', f'{r.max_drawdown:.2%}', f'{r.mean_gross:.1%}', f'{r.annual_turnover:.1f}',
         f'{r.fees/1e4:.1f} / {r.slippage/1e4:.1f}', f'{r.mean_effective_names:.1f}'] for label,r in best.iterrows()])+'\n\n'
    report += '有效持股数为实际权益权重的逆赫芬达尔指数；费用和滑点为累计金额。Sharpe按252交易日、零无风险利率，CAGR按自然时间，Calmar=CAGR/最大回撤。年换手为买卖双边成交额/NAV的日均值乘252；暴露剔除前20个建仓日，净值指标使用全段。\n\n'
    report += f"候选close年换手由原策略{old.loc['close5d','annual_turnover']:.1f}降至{c.annual_turnover:.1f}倍，累计费用及滑点由{(old.loc['close5d','fees']+old.loc['close5d','slippage'])/1e4:.1f}降至{(c.fees+c.slippage)/1e4:.1f}万元。改善伴随更少交易及不同风险暴露，不能全归因于模型；新增模型和排序损失未提供系统性升级。\n\n"
    report += '![图 7 真实净值与回撤。](docs/figures/development_v101/nav.png)\n\n*图 7　候选两种时钟、原冻结close及沪深300全收益指数；策略扣费、指数未扣费。策略账户从现金起步，指数归一展示；不拼接不同训练账户，不假设期末无成本清仓。*\n\n'
    report += '![图 8 自然年度拆解。](docs/figures/development_v101/annual.png)\n\n*图 8　同一连续账户，按真实年初市值计算；2026只截至11月25日，未年化、未重置持仓。*\n\n'
    ci = pd.read_csv(B / 'selected_uncertainty.csv').set_index('label')
    a = pd.read_csv(B / 'attribution.csv'); a = a.loc[(a.group == best_group) & (a.label == 'close5d')].iloc[0]
    u = ci.loc['close5d']
    report += f'当前候选close市场β={a.beta:.2f}，年化CAPM截距{a.alpha_annual:.2%}、HAC(20)t={a.alpha_hac_t:.2f}。20日循环区块、2000次重采样的描述性Sharpe区间[{u.sharpe_low:.2f}, {u.sharpe_high:.2f}]，α区间[{u.alpha_low:.2%}, {u.alpha_high:.2%}]。这不是选型校正后的区间；本轮所有候选采用共同重采样，另对配对日收益均值的最大标准化统计量校正，仍不能覆盖此前全部搜索。\n\n'
    local = pd.read_csv(B/'local_family_comparisons.csv')
    report += f"本轮{len(local)}个账户/时钟对照（含数值重放）的局部多重校正最小p值为{local.local_family_max_p.min():.3f}，未形成显著胜出的证据。{len(model_audit['records'])}份模型逐块重算共{forecast_values:,}个预测值，与落盘向量逐值一致；原始优化输入另经独立KKT审核。代码通过{test_count}项测试，测试通过不等于策略经济门槛通过。\n\n"
    report += f'**最终判断：{conclusion}** 当前成果是有证据链的量化研究系统：公司行动与错价修复、279因子工程、成熟标签隔离、跨模型配对、实际持仓优化及独立现金/股数/权益守恒审核。未达目标的结果也是结论，不能靠调低仓位、换基准、删年份或理想成交包装达标。\n\n'
    report += '尚需补足：财务公告/修订版本、真实竞价量、订单级冲击校准、借券库存和真正未见的未来样本。当前只多框架不因假设可自由融券而提高指标，不宣称实盘稳定盈利。\n\n'
    report += '[本轮协议](config/development_v89.yaml) · [全量试验](data/processed/a_share_strategy_development_v101/all_trial_metrics.csv) · [五切分配对](data/processed/a_share_strategy_development_v101/paired_fold_effects.csv) · [完整判定](data/processed/a_share_strategy_development_v101/decision.json)。本地行情、模型和逐笔账本不上传Git。\n'
    require(len(report.splitlines()) <= 300 and len(report) <= 19000, 'Concise report budget exceeded')
    (ROOT / 'PROJECT.md').write_text(report)
    readme = f'''# A股横截面选股研究

[研究报告](PROJECT.md) · [公式与图表阅读版](docs/PROJECT.html)

免费行情、真实公司行动、279因子、严格成熟标签、模型/组合配对实验及分钟成交权益账本。资金1亿元，只多，五袖滚动，保留真实部分成交。

2025–2026已观察开发区间：当前可行候选close/open净Sharpe **{c.sharpe:.3f}/{o.sharpe:.3f}**；原冻结策略为0.859/0.743。{conclusion}不称为独立留出验证或实盘产品。

安装（Python3.12）：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,full-study]" -r requirements-development-v90.txt
```

无数据算法与账本测试：

```bash
PYTHONPATH=src:scripts PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

本地只读封存校验（需匹配版本的行情、模型及归档）：

```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/run_current_research.py --phase audit
```

数据、模型权重与账本不分发。代码测试验证边界及算法，完整净值复现需要按报告来源重建匹配版本的数据。协议、全部试验和失败修复记录保留；默认入口不启动训练或调参。

实现入口：[数据与标签](scripts/prepare_final_evaluation_v88.py)、[因子定义](config/factor_catalog_v82.json)、[模型训练](scripts/train_conditional_domain_v91.py)、[风险与换手](src/quant_research/convex_risk_weights.py)、[日期成本优化](src/quant_research/dated_cost_weights_v100.py)、[实际库存回测](scripts/replay_final_evaluation_engine_v88.py)、[独立审核](scripts/audit_new_forecasts_v101.py)。
'''
    (ROOT / 'README.md').write_text(readme)
    current = yaml.safe_load((S / 'publication/config/current_research.yaml').read_text())
    current.update(version='strategy_development_v101', status=decision['status'],
        active_research_entry='scripts/verify_strategy_development_v101.py', active_execution_entry=None,
        active_evaluation_entry='scripts/verify_strategy_development_v101.py', active_research_protocol='config/development_v89.yaml',
        active_evaluation_protocol='config/development_v89.yaml',
        delivery_release=str((B / 'delivery_release.json').relative_to(ROOT)), report_evidence=str(B.relative_to(ROOT)),
        report_publisher='scripts/publish_strategy_development_v101.py', report_renderer='scripts/render_strategy_development_v101.js',
        best_observed_candidate_group=best_group, selected_strategy=json.loads((S / 'final_strategy.json').read_text()),
        observed_candidate_recipe=str((B / 'candidate_recipe.json').relative_to(ROOT)),
        reference_strategy_preserved=True, strategy_promoted=bool(decision['promotion_passed']), production_approved=False,
        protocol_resolution='config/development_v89.yaml')
    current['holdout'].update(model_selection_enabled=True, model_fitting_enabled=False,
        outcome_evaluation_enabled=True, pristine_independent_validation=False, previously_observed=True,
        classification='observed_development', authorization='config/development_v89.yaml')
    (ROOT / 'config/current_research.yaml').write_text(yaml.safe_dump(current, sort_keys=False, allow_unicode=True))
    subprocess.run(['node', 'scripts/render_strategy_development_v101.js', os.environ.get('QUANT_REPORT_NODE_MODULES', '/tmp/quant-report-math/node_modules')], cwd=ROOT, check=True)
    save(B / 'publication_acceptance.json', dict(status='PASS', source_sha256=sha256(__file__),
        report_sha256=sha256(ROOT / 'PROJECT.md'), report_lines=len(report.splitlines()), report_characters=len(report),
        independent_validation=False, goal_reached=decision['development_goal_reached']))
    print('Published', len(report.splitlines()), 'lines', len(report), 'characters', flush=True)


if __name__ == '__main__':
    main()
