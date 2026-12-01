"""Update one human report from audited results, retaining the frozen reference."""

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.feature_expansion import NAMES

P = ROOT / "data/processed/a_share_platform_study_v28"


def table(frame, columns, formats=None):
    formats = formats or {}
    lines = [
        "| " + " | ".join(columns.values()) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in frame.iterrows():
        cells = []
        for c in columns:
            v = row[c]
            cells.append(formats[c](v) if c in formats else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run():
    audit = json.loads((P / "audit.json").read_text())
    protocol = json.loads((P / "protocol.json").read_text())
    assert not audit["holdout_accessed"]
    results = pd.read_csv(P / "comparison.csv")
    pairs = pd.read_csv(P / "factor_pool_pairs.csv")
    raw = json.loads(
        (
            ROOT / "data/processed/a_share_feature_expansion_v28/manifest.json"
        ).read_text()
    )
    later = json.loads(
        (
            ROOT
            / "data/processed/a_share_feature_expansion_v28/later_formula_audit.json"
        ).read_text()
    )
    cov = (
        pd.read_csv(ROOT / "data/processed/a_share_feature_expansion_v28/coverage.csv")
        .groupby("factor")[["finite", "rows"]]
        .sum()
    )
    redundant = pd.read_csv(P / "training_redundancy.csv")
    ic = pd.read_csv(P / "pool_training_ic.csv")
    effect = audit["factor_pool_effect"]
    known_dates = "；".join(
        f"{h} 日标签：{protocol['last_known'][str(h)][:10]}" for h in (1, 5, 10)
    )
    tests = int(
        re.search(
            r"(\d+) passed", (P / "tests.txt").read_text().splitlines()[-1]
        ).group(1)
    )
    ci = effect["conditional_bootstrap_95_interval"]
    fm = {
        "base_sharpe": lambda v: f"{v:.3f}",
        "pool_sharpe": lambda v: f"{v:.3f}",
        "delta_sharpe": lambda v: f"{v:+.3f}",
        "delta_cagr": lambda v: f"{v*100:+.2f}",
        "delta_turnover": lambda v: f"{v:+.2f}",
    }
    matched = table(
        pairs,
        dict(
            model="方法",
            base_sharpe="61 因子 Sharpe",
            pool_sharpe="93 因子 Sharpe",
            delta_sharpe="差值",
            delta_cagr="CAGR 差（百分点）",
            delta_turnover="年总换手差（倍）",
        ),
        fm,
    )
    extra = results.loc[
        results.variant.eq("reference")
        & ~results.model.str.startswith(("base_", "pool_"))
    ]
    extras = table(
        extra,
        dict(
            model="候选设置",
            sharpe="Sharpe",
            cagr="CAGR",
            max_drawdown="最大回撤",
            calmar="Calmar",
            annual_gross_turnover="年总换手",
        ),
        dict(
            sharpe=lambda v: f"{v:.3f}",
            cagr=lambda v: f"{v:.2%}",
            max_drawdown=lambda v: f"{v:.2%}",
            calmar=lambda v: f"{v:.3f}",
            annual_gross_turnover=lambda v: f"{v:.2f}",
        ),
    )
    controls = (
        results.loc[results.model.isin(["pool_ridge", "pool_rf", "pool_xgboost"])]
        .pivot(index="variant", columns="model", values="sharpe")
        .reindex(
            [
                "reference",
                "band_edge",
                "liquid100m",
                "name_cap",
                "smooth20",
                "smooth40",
                "spread_stress",
            ]
        )
        .reset_index()
    )
    control_table = table(
        controls,
        dict(
            variant="持仓 / 成交设置",
            pool_ridge="Ridge Sharpe",
            pool_rf="RF Sharpe",
            pool_xgboost="XGBoost Sharpe",
        ),
        {c: lambda v: f"{v:.3f}" for c in ["pool_ridge", "pool_rf", "pool_xgboost"]},
    )
    excess = pd.read_csv(P / "benchmark_excess.csv")
    selected = results.loc[
        results.variant.eq("reference")
        & results.model.isin(
            ["pool_ridge", "pool_rf", "pool_xgboost", "ensemble_balanced"]
        ),
        ["strategy", "model"],
    ]
    relative = excess.loc[excess.period.eq("all")].merge(selected, on="strategy")
    excess_table = table(
        relative,
        dict(
            model="预设代表",
            benchmark="全收益指数",
            relative_return="相对净值年化收益",
            information_ratio="信息比率",
        ),
        dict(
            relative_return=lambda v: f"{v:+.2%}",
            information_ratio=lambda v: f"{v:.3f}",
        ),
    )
    formulas = {
        "high_gap": lambda n: f"Cₜ / max(H, {n}) − 1",
        "low_gap": lambda n: f"Cₜ / min(L, {n}) − 1",
        "channel_position": lambda n: f"(Cₜ − min(L, {n})) / (max(H, {n}) − min(L, {n}))",
        "path_efficiency": lambda n: f"abs(log(Cₜ/Cₜ₋{n})) / Σ{n} abs(log(1+r))",
        "skew": lambda n: f"m₃ / m₂^(3/2)，窗口 {n}",
        "excess_kurtosis": lambda n: f"m₄ / m₂² − 3，窗口 {n}",
        "lower_tail_mean": lambda n: f"{n} 个收益中最小 {int(np.ceil(.2*n))} 个的平均值",
        "return_q10": lambda n: f"{n} 个收益的 10% 分位数，线性插值",
        "return_amount_corr": lambda n: f"corr{n}(r, log(A))",
        "return_amount_change_corr": lambda n: f"corr{n}(r, Δlog(A))",
        "signed_amount_balance": lambda n: f"Σ{n}(sign(r) × A) / Σ{n} A",
        "amount_close_location": lambda n: f"Σ{n}(((2C−H−L)/(H−L)) × A) / Σ{n} A",
        "body_share": lambda n: f"mean{n}((C−O)/(H−L))",
        "wick_imbalance": lambda n: f"mean{n}(((H−max(O,C))−(min(O,C)−L))/(H−L))",
        "gap_intraday_corr": lambda n: f"corr{n}(O/pre_close−1, C/O−1)",
        "return_autocorr": lambda n: f"corr{n}(rₜ, rₜ₋₁)",
    }
    factor_rows = []
    for name in NAMES:
        base, n = name.rsplit("_", 1)
        n = int(n[:-1])
        c = cov.loc[name]
        factor_rows.append(
            dict(
                name=f"`{name}`",
                formula=formulas[base](n),
                coverage=c.finite / c.rows,
                ic=float(ic.loc[ic.factor.eq(name), "mean_train_ic"].iloc[0]),
            )
        )
    factor_table = table(
        pd.DataFrame(factor_rows),
        dict(
            name="新增因子",
            formula="公式",
            coverage="填补前覆盖",
            ic="训练期平均 RankIC",
        ),
        dict(coverage=lambda v: f"{v:.2%}", ic=lambda v: f"{v:+.4f}"),
    )
    text = f"""## 8. 数据、模型、持仓与成交的配对研究（v28）

### 8.1 要回答的问题和实验边界

本轮不围绕一个最高 Sharpe 选配方，而是检验“同一套改动能否帮助多类模型”。正式参考仍为 v27；以下是单独版本化的候选研究，不能直接替换正式策略，也不能与旧训练样本的最高值简单相减。

共 **33 个拟合任务、39 种分数、{audit['cases']} 组完整账户回放**。股票训练截止 2020 年，研究回放为 2020–2024 年。2025、2026 没有新拟合、选型或收益评估。全部配方在对应回放前固定；这是反复使用的研究区间，实验越多越需要警惕历史选型偏差。

原 61 因子与新增 32 因子组合分别跑方向等权、IC 加权、OLS、Ridge、Lasso、ElasticNet、RF、ExtraTrees、XGBoost。新增四组分别只加入 Ridge，做信息分支增量；X 变换分别在 Ridge 和 XGBoost 上比较。另有目标、loss、树深和固定集成对照。每个候选均使用同一市场 Ridge 仓位头、0.65 低波动倾斜、1 亿元、五袖与统一税费/执行规则。

为了隔离期限效应，训练集合取 1/5/10 日标签都已成熟且符合原基线标签条件的交集，共 **{protocol['training_rows']:,} 行、{protocol['training_dates']:,} 个日期**。训练样本最后可知日分别为 {known_dates}，全部严格早于 2020-01-01。未来标签缺档只决定训练/评分可用性，绝不反向删除预测日的候选股票；研究期仍对完整当日股票池输出分数。五日新标签逐行复核了 **{json.loads((ROOT/'data/processed/a_share_platform_labels_v28/manifest.json').read_text())['verified_5d_rows']:,} 行**，与修订版一致。

另用交易日历独立检查全部标签的入场、退出和可知日；对有共同端点的样本验证“连续五笔 1 日毛收益的乘积＝5 日毛收益”“相邻两笔 5 日毛收益的乘积＝10 日毛收益”，共 {sum(x['identities'] for x in audit['label_quality']['return_composition'].values()):,} 个恒等式成立，最大误差小于 10⁻¹⁵。这里按证券标识及交易所日期连接，不把停牌后下一条记录当作下一交易日。

共同完整样本用于公平对照，不代表标签缺失是随机的：训练更偏向未来端点可观测的股票。这是完整案例训练的选择偏差，需要与信息泄露分开说明；实际预测不据此筛池，回放仍承担停牌、受阻成交和退市风险。不能将本轮共同样本与原先更大的五日训练集合的差异解释成新因子收益。

### 8.2 特征工程：先证明算对，再问有没有用

新增四组为价格结构、收益分布、价格与成交额关系、日内 K 线结构；每组 8 列，共 93 个输入。全部只需当前已有价量信息，没有新增未经时点核验的财报科目。更多技术变换不等于更多独立信息，更不等于完整的基本面因子库。

2006–2009 只用于预热。新窗口按同一稳定证券、同一复权连续段的有效成交观测滚动，遇复权断点重开；停牌不填造价格。这里的 20/60 指有效观测数，持仓标签则严格按交易所日历计日，二者不能混用。全部因子截至信号日收盘可知。缺失原因保留在原值中，模型输入仍用同日中位数、全空补零；±inf 原值不变，RankX 保留其顺序。此次新旧实际输入未发现 ±inf；z 类变换遇到它会明确拒绝，避免默默改写。

验收包括 **{audit['feature_quality']['cells']:,} 个新增因子单元格**的缺失、非法值及理论区间检查，最低原值覆盖率 **{raw['minimum_coverage']:.2%}**；序列前段独立复算 {raw['independently_verified_cells']:,} 个有限值，另选 50 只股票、84 个较晚历史窗口复算 {later['verified_later_finite_cells']:,} 个有限值，空值位置一致。最大绝对误差 {max(later['maximum_absolute_errors'].values()):.2g}。单元测试另验证截断未来数据、复权锚点平移和拆股缩放不改变历史输出。

冗余度只用训练期 RankX 的固定等距样本计算，绝不使用研究期收益决定删因子。93 列中有 {int((redundant.max_abs_train_corr>.995).sum())} 列与另一列的绝对相关大于 0.995；保留它们用于完整配对，**不把高度相关的多个变换冒充多个独立发现**。方向和 IC 权重也只由训练期逐日 RankIC 均值确定。

### 8.3 X、Y、loss 与模型的固定定义

同一日期先形成可交易候选截面并填补 X，再按未来标签的成熟情况筛训练行，不能反过来计算截面统计。

| X 处理 | 具体公式 |
|---|---|
| RankX | `2(rank(x)−1)/(N−1)−1`；并列取平均秩，单股票为 0 |
| 截面 z-score | `clip((x−mean(x))/std₀(x), −3, 3)` |
| 稳健 MAD z-score | `clip((x−median(x))/(1.4826 median(abs(x−median(x)))), −5, 5)` |
| 高斯秩 | `Φ⁻¹((rank(x)−0.5)/N)`；保留次序，拉开截面尾部 |

z/MAD 分母退化时该列归零；MAD 为零而少数值不同时也会损失这部分区分度，这是本次候选的明示选择。两种裁剪变换会改变极端值之间的细粒度差异，原值另存不改。

训练权重 `wᵢₜ=N_train/(D_train nₜ)`，每个训练日期具有相同总权重。默认回归目标为同日中位数去中心后的未来五日收益。排序目标改为同日收益的 `[-1,1]` 平均秩，改变了目标尺度与所学内容，不能当作只换损失而其他影响为零。稳健损失为 `δ²(√(1+(e/δ)²)−1)`，`δ=0.03`、初始预测 0，用于减小极端收益残差的影响。

三个持有期都按 `V*(t+1+h)/V*(t+1)−1`，其中 V* 为复权后的 14:50–14:55 成交 VWAP，保守可知日为 t+h+2。1/10 日模型也用五袖回放，所以比较的是预测期限；并未声称它们实际强制持有 1/10 日。缓冲可以延长实际持有时间。

各模型输出的日度 IC 统一对同窗 5 日标签评分，便于横向比较；不把不同期限各自的 IC 混排。

年总换手为 `252 × mean((买入金额+卖出金额)/下单前净值)`，是买卖双边之和。它不是仅统计买入或取双边一半的单边换手口径。

原模型参数沿用 v24。深树候选只设一组：RF/ExtraTrees 为 160 棵、深 12、叶节点至少 256、bootstrap 样本 50%；XGBoost 为 400 棵、深 7、学习率 0.025、最小子节点权重 512、L2 40，其余沿用。Lasso/ElasticNet 的目标与惩罚定义保持一致并检查收敛，没有按结果搜索参数。

本轮模型输出统一每日转秩，再加入低波动项，借此隔离输入和监督目标的效果。原始输出或输出 z-score 的持仓比较保留在此前研究中，没有宣称在新 93 因子池上又做了所有组合。

固定集成先将各模型预测转成每日秩，再等权：线性组 OLS/Ridge/Lasso/ElasticNet，袋装组 RF/ExtraTrees，提升组 XGBoost；综合集成给三组各 1/3 权重，避免四个相近线性模型自然占据四份权重。没有按 2020–2024 的收益或 IC 拟合集成权重。单成员提升集成与 XGBoost 的每日收益完全一致，作为分数到回测的精确控制。

### 8.4 全模型配对结果：新增因子是不是系统性改善

{matched}

9 种方法中 {effect['improved_models']} 种 Sharpe 提升。按因子、线性、袋装、提升四个模型家族等权，Sharpe 变化为 **{effect['family_balanced_delta_sharpe']:+.3f}**；同步 60 日区块、2,000 次重采样的条件 95% 区间为 **[{ci[0]:+.3f}, {ci[1]:+.3f}]**。家族和模型互有相关，不能把九种方法当作九次独立试验；这个区间也不能消除此前多轮选型的偏差。

![共同样本的因子池增量与事前固定代表曲线](data/processed/a_share_platform_study_v28/figures/pool_and_nav.png)

其他处理、目标、loss、深树与集成全部列出，避免只展示最高结果。`family_*` 表示 61 因子加对应 8 个新因子，其余候选默认用全部 93 因子；其对照分别为 `base_ridge` 或 `pool_同模型`。

{extras}

Sharpe 衡量绝对收益风险比，不自动等同于超额收益。另用研究期已归档的中证 500/1000 全收益指数对齐全部回放日期；相对年化为 `(策略净值/指数净值)^(1/年数)−1`，信息比率用逐日策略减指数收益的均值/波动计算。这里仍包含市场仓位控制的贡献，不把它全归因于选股。

{excess_table}

### 8.5 持仓与成交：把假设和真实约束分清

基础成交仍为窗口 VWAP 加至少半个价位的单边价差、历史税费、涨跌停约束、T+1、最大窗口参与率 5%、窗口前现金预算、部分成交后撤销剩余订单。ST、停牌、已知退市限制和上市年龄按既有时点规则处理。流动性筛选改为读取本次指定的修订数据源，修复了原函数写死旧目录的问题。

`band_edge` 超出目标权重缓冲后只交易到缓冲边缘，减少往返；`liquid100m` 仅从信号日已知的 20 日平均成交额至少 1 亿元的股票中选买入候选；`name_cap` 把五袖合计的单只股票目标上限设为账户净值 1.5%，按整数股在各袖分摊削减，剩余预算留现金。未知参考报价不增仓。目标上限不代表实际持仓始终达标：锁跌停、停牌或价格变化仍会造成超限，账本保留实际风险，不虚构卖出。

本轮发现并修复一个候选池边界错误：流动性筛选后仍强制要求 1,300 只候选，把退出排名缓冲误当成最低股票数。现在分数候选覆盖完整当日截面（归档上限 6,000，实际未截断），流动性准入不足时按有效数量使用原规划槽位的预算，剩余留现金，不把少数股票放大到满仓。失败记录保留在 `backtest/failure.json`，有效结果另存 `backtest_full_v2/`；{audit['full_prefix_regular_reference_exact_controls']} 个普通参考的五张账本与修复前完全一致。

新增连续冲击情景的边际成本为 `k√(q/V)` bp。已使用股数 u、这笔成交 q、窗口实际成交股数 V，则这笔平均冲击为 `2k((u+q)^(3/2)−u^(3/2))/(3q√V)` bp；与原超过基础容量的冲击项相加。k 取 20/40 两档，因此参与率低于 5% 也有成本。例如首笔参与率 1%、k=20 时平均冲击为 1.33bp，另计价差和税费。它连续、单调，理论冲击金额在拆单后可加总，不能通过拆单免费降低冲击；子单最低佣金和金额取整仍另行处理。**k 是压力假设，不是用真实委托簿校准得到的参数。** 最小价位、历史税费和容量上限继续执行。

{control_table}

![持仓和执行成本的匹配对照](data/processed/a_share_platform_study_v28/figures/portfolio_and_cost.png)

五分钟柱能约束该窗口的已发生成交量、成交均价和锁板情形，不能还原排队位置、主动成交方向或同一柱内的精确先后。本轮没有声称模拟了逐笔队列，也没有把一个五分钟均价假装成已完成 TWAP/VWAP 算法拆单。多窗口执行需要独立维护每个子窗口的现金、成交与委托；当前仍以一个明确窗口为研究合同。

### 8.6 验收和怎样解释这项研究

全套 **{tests} 项测试通过**；另复核 {audit['orders']:,} 条委托、{audit['fills']:,} 笔成交，检查历史费用到分、委托数量恒等式、部分成交撤单、现金与持仓估值、5% 容量、执行价不利取整、信号/参考/提交时间和连续冲击独立积分。新加功能在关闭时，重放旧参考的净值、持仓、成交、委托、五袖账本五表完全一致。

本轮的选择不是拿最高一行替换正式策略：

| 环节 | 观察到什么 | 本轮结论 |
|---|---|---|
| 因子整池 | 5/9 方法 Sharpe 增加，家族等权变化 −0.028，条件区间跨零 | 32 个新因子的计算验收通过，但 93 因子整体未通过普遍绩效改善要求；只入候选库 |
| 因子分支 | Ridge 单加收益分布 8 列为 1.512，原 61 列为 1.460 | 值得跨模型复核；目前仅是 Ridge 分支证据，不能称全平台增益 |
| X 处理 | 93 因子 z-score 下 Ridge 为 1.505，XGBoost 为 1.445；各自 RankX 为 1.477/1.496 | 不统一替换预处理；架构与尺度有交互 |
| 模型复杂度 | 深 RF/ExtraTrees 为 1.472/1.437，原预设为 1.400/1.382；深 XGBoost 1.482 低于原 1.496 | 加深对袋装树有帮助，不能推广为所有树越深越好 |
| 固定集成 | 综合集成 Sharpe 1.504、CAGR 17.00%、回撤 9.83%；相对同池 XGBoost，年总换手 7.63→5.44，下降 28.7% | 保留为低换手候选；0.008 的 Sharpe 差不是确定的预测优势，回撤也没有全面改善 |
| 流动性门槛 | RF 的 Sharpe 1.400→0.519，实际平均持股 203.6→58.5、平均现金 49.9%→32.9% | 自适应广度同时缩小、资金投入变多，过滤效果混合了集中度与暴露变化；不是单独证明大成交额股票无 alpha，更不能直接推广这一硬门槛 |
| 账户单股上限 | 1.5% 目标上限令 XGBoost Sharpe 1.496→1.527，RF 不变，Ridge 降低 | 风险约束实现通过，绩效改善不普遍；它也不能保证受阻卖出后实际仓位永不超限 |
| 缓冲带边缘 | 三个模型换手都降低，Ridge/RF Sharpe 降低，XGBoost 略升 | 降换手不自动等于提高净收益；必须同时看 CAGR、回撤和资金闲置 |

连续冲击和价差情景中，整体 Sharpe 不必按成本系数严格单调：每个情景重新经过现金、整数股数、部分成交和后续调仓，持仓路径会变化。逐笔定量冲击本身保持单调并独立验算，不能把较高成本情景偶然获得的较好曲线解释成“更高成本创造 alpha”。纯成本归因还需要固定成交的影子账本，当前没有冒充已完成这一归因。

后续优先验证新增分支的跨模型增量、训练期去冗余，以及在相同持仓数量/风险暴露下比较流动性过滤；这样能区分信号、集中度与执行能力的影响。窗口收益是毛收益监督信号，不保证每笔都可成交，训练标签与真实账本之间的差异继续保留。公告修订版本、真实企业行动结算和委托簿校准仍是数据与执行边界，没有因这次新增因子而被解决。

面试中应讲清楚四条证据链：数据从公开档案到稳定证券标识和复权修订；信息从信号日到标签成熟日的时序；因子/模型改动在共同样本上的增量与失败；目标仓位经容量、现金、费用和状态约束后如何变成真实账本。研究价值来自这些可证伪的机制与记录，不能把一个重复研究区间的最高 Sharpe 当作未来业绩保证。

[完整结果与失败项](data/processed/a_share_platform_study_v28/comparison.csv) · [配对效应](data/processed/a_share_platform_study_v28/factor_pool_pairs.csv) · [验收记录](data/processed/a_share_platform_study_v28/audit.json) · [预设方案](config/feature_platform_v28.yaml)

### 8.7 新增 32 个因子逐项公式

以下 O/H/L/C 的跨日比较使用同段共同基准复权价；当日比例用原始价等价计算。`r=C/pre_close−1`，A 为原始人民币成交额，mₖ 为窗口收益相对均值的 k 阶总体中心矩。相关系数退化、尾部窗口未满或必要字段缺失时原值留空；偏度/峰度要求方差大于 10⁻¹⁶。H=L 时实体、影线、收盘位置的日内比例定义为 0，价格通道分母为零仍留空。窗口含信号日，不含未来行。

{factor_table}

以上 IC 只作训练期诊断，未据此在研究区间挑选新因子。覆盖率和冗余度明细单独以机器表保存，人工说明始终只维护本报告。

"""
    report = ROOT / "PROJECT.md"
    body = report.read_text()
    start = "<!-- platform_v28:start -->"
    end = "<!-- platform_v28:end -->"
    block = start + "\n" + text + end + "\n\n"
    if start in body:
        a = body.index(start)
        b = body.index(end) + len(end)
        body = body[:a] + block.rstrip() + body[b:]
    else:
        body = body.replace(
            "## 附录 A：原始数据、复权与财务时点",
            block + "## 附录 A：原始数据、复权与财务时点",
        )
    body = body.replace(
        "**数据和模型不换，先把交易语义固定。**", "**正式参考与候选研究分开。**"
    )
    body = body.replace("本轮共 **81 组**", "执行封板阶段共 **81 组**")
    body = body.replace(
        "这轮没有重训模型，也不能把交易成本假设变化当作新 alpha。",
        "执行封板阶段没有重训模型；第 8 节另列 v28 的重训与共同样本对照，不能把交易成本假设变化当作新 alpha。",
    )
    body = body.replace("**证据分两层。**", "**原框架与执行证据。**")
    body = body.replace("\n\n| 跨层再研究（v28） |", "\n| 跨层再研究（v28） |")
    body = body.replace(
        "本轮新增 45 组执行对照与 27 组价差情景",
        "执行封板阶段另有 45 组执行对照与 27 组价差情景",
    )
    body = body.replace("## 7. 验收、版本与下一步", "## 7. 执行封板记录（v25–v27）")
    if "| 跨层再研究（v28） |" not in body:
        marker = "完整的逐阶段设置、失败原因和历史数值保留在附录 E。"
        row = "| 跨层再研究（v28） | 新因子、深模型不普遍有效，流动性筛选会连带改变集中度 | 93 列候选、四种 X、33 个拟合与 66 组回放；整池不晋升，固定集成保留为低换手候选 |\n\n"
        body = body.replace(marker, row + marker)
    if "候选 v28 已完成" not in body:
        body = body.replace(
            "**2025、2026 年保持封存。**",
            f'候选 v28 已完成 32 个新因子、33 个拟合任务和 {audit["cases"]} 组匹配回放，结果与失败项见第 8 节。正式参考不因候选历史最高值自动切换。\n\n**2025、2026 年保持封存。**',
            1,
        )
    if "共同样本下的固定综合集成" not in body:
        body = body.replace(
            "正式参考不因候选历史最高值自动切换。",
            "正式参考不因候选历史最高值自动切换。共同样本下的固定综合集成 Sharpe 为 1.504、CAGR 17.00%、最大回撤 9.83%、Calmar 1.728，年总换手 5.44 倍；全量加因子未取得普遍改善。",
            1,
        )
    report.write_text(body)


if __name__ == "__main__":
    run()
