# 指数增强策略清单

**2026-12-11最终状态。** 冻结候选为`hgb_mean_fast20`，周频、固定两个同源HGB打分均值、因果风险反馈和成本约束优化。唯一2025–2026历史验证IR0.779755、几何年化净超额+0.624485%、TE0.665104%，未达到IR≥2；研究结论已归档。下表及原周频双尾规格为开发历史，不是当前最终策略。[完整方法与结果](PROJECT.md) · [最终封板](FINAL_EVALUATION.md)

## 历史策略档案

范围为中证1000、中证500及沪深300。搜集公开论文、指数机构规则和交易所产品资料，按策略机制归并。同一机制的窗口、模型深度、求解器等参数可以继续扩展。当前结果以截至 2026-11-25 的本地数据为准。

该阶段冻结主规格为中证1000周频双尾。每周使用上一交易日可用的分数，限主动风险，按同调仓日被动基准配对评估。双周 A、B 与下列历史方案保留为研究对照。 [周频运行入口](enhancement/scripts/study_frozen_scores.py) · [执行演进与对照](PROJECT.md#4-从目标到成交)

## 已有回放

| 研究方向 | 已落地方法 | 回放入口 |
| --- | --- | --- |
| 基准内选股 | 规模、估值、质量、现金流、动量和反转、低波动和低极值收益、流动性和成交冲击代理 | [第一轮](enhancement/scripts/sweep_index_enhancement.py) · [扩展](enhancement/scripts/study_strategy_families.py) |
| 无拟合序数打分与预期收益校准 | 四组中位数打分、同配权家族消融、历史同行业二十日超额分档和统计收缩、目标规模与换手边界对照 | [实验入口](enhancement/scripts/study_calibrated_alpha.py) · [约束结果](enhancement/analysis/csi1000-alpha-constraints-v1/cost-10/metrics.csv) |
| 残差和风险暴露 | 行业内选股、行业/Beta/规模中性化、市场残差动量和反转、PCA 风险方向剔除 | [扩展](enhancement/scripts/enhancement_families.py) |
| 统计预测 | 等权、历史 Rank IC、岭回归、Elastic Net | [第一轮](enhancement/scripts/sweep_index_enhancement.py) · [扩展](enhancement/scripts/enhancement_families.py) |
| 树模型和神经网络 | 浅梯度提升树、随机森林、单隐藏层网络、预测排名平均、F1 和浅树混合 | [浅树](enhancement/scripts/study_tree_overlay.py) · [扩展](enhancement/scripts/enhancement_families.py) · [预测方法](https://doi.org/10.1093/rfs/hhaa009) |
| 全市场五日模型的指数迁移 | 冻结 XGBoost、随机森林、岭回归等历史预测，比较原始、行业及风格处理、周频、尾部、双周相位和换手缓冲 | [迁移及逐轮改进](enhancement/scripts/study_frozen_scores.py) · [主动 Sharpe 的最新证据](enhancement/analysis/ir-frontier-v1/paired_ir.csv) |
| 时序、图与在线学习 | 两层网络读取最近三期特征，行业和风格近邻图平滑，最近 36 期滚动岭回归，根据已结算观察窗动态组合因子策略 | [自适应模型](enhancement/scripts/adaptive_enhancement.py) |
| 行业与因子择时 | 行业动量、近 12 个已结束观察窗的因子动量、波动率调整主动仓位 | [扩展](enhancement/scripts/enhancement_families.py) · [因子动量](https://doi.org/10.1111/jofi.13131) |
| 基准叠加 | 基准权重 × 排名、等额主动分配、尾部集中、流动性调整、特异波动率倒数调整 | [扩展](enhancement/scripts/enhancement_families.py) |
| 指数外选股 | 用中证500中的非中证1000成分构建价值和动量卫星仓。由同业中证1000成分提供资金，并比较与 F1 混合 | [卫星组合](enhancement/scripts/study_index_satellite.py) |
| 成分调整 | 用过去两个月已观察篮子识别新进入成分，至少滞后一轮再倾斜。可检验后续漂移 | [成分代理](enhancement/scripts/study_index_satellite.py) · [指数纳入事件研究](https://static1.squarespace.com/static/5e6033a4ea02d801f37e15bb/t/5f6246569d7a1247b45cb93d/1600276058968/shleifer_demand_curves_jf.pdf) |
| 资产采样 | 从权重最大的成分中保留 90% 或 95%，按行业再分配。另试用信号影响再分配比例 | [稀疏采样](enhancement/scripts/study_sparse_replication.py) · [指数跟踪与稀疏采样](https://palomar.home.ece.ust.hk/papers/2018/BenidisFengPalomar-FnT2018.pdf) |
| 均值与协方差 | 惩罚主动风险和换手的二阶锥、保留排序效用后最小化风险、按 F1 风险缩放浅树、因子子组合最小方差 | [二阶锥](enhancement/scripts/research_csi1000_optimizer.py) · [基准相对优化](https://docs.mosek.com/portfolio-cookbook/benchmarkrel.html) |
| 风险预算 | 因子子组合等权、等风险贡献、最大分散化，对照单只股票特异风险缩放 | [扩展](enhancement/scripts/enhancement_families.py) · [等风险贡献](https://doi.org/10.3905/jpm.2010.36.4.060) |
| 贝叶斯与稳健 | 因子子组合使用零超额先验和观测观点构建后验。稳健版本惩罚收益估计误差的椭球范数 | [扩展](enhancement/scripts/enhancement_families.py) · [Black–Litterman](https://people.duke.edu/~charvey/Teaching/BA453_2006/Black_Litterman_Global_Portfolio_Optimization_1992.pdf) · [稳健优化](https://doi.org/10.1287/moor.28.1.1.14260) |
| 尾部风险 | 用过去 126 日的组合情景，在因子子组合层面权衡预测收益与最差 10% 日主动损失的均值 | [扩展](enhancement/scripts/enhancement_families.py) · [CVaR 优化](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) |
| 交易成本 | 周频部分调仓、权重缓冲、流动性限额。固定目标试开盘、开盘重试、三日分批、全天 VWAP、尾盘 VWAP | [周频](enhancement/scripts/study_short_horizon.py) · [执行对照](enhancement/scripts/study_index_execution.py) · [动态交易](https://w4.stern.nyu.edu/facdir/lpederse/papers/DynamicTrading.pdf) |

贝叶斯、稳健与 CVaR 在六个因子子组合的权重上求解。采样对照固定股票数并单列实现跟踪误差。执行对照锁定目标持仓，采用上一日可得的成交额约束和经复核的尾盘价格。日线与尾盘 VWAP 均为成交近似。

## 需要另外验收的输入

| 策略族 | 缺少的可核验输入或比较口径 |
| --- | --- |
| 精确调样抢跑或生效日前后套利 | 完整的正式公告发布时间、临时调整与生效列表。滞后篮子的结果只支持观察后续漂移。 |
| 财报或业绩超预期、分析师上修、现金分红和回购事件 | 用于研究的历史公告时间、发布前预期、首次发布版本，以及拆分后的现金和股票动作。现有估值代理和复权因子可支撑价格与财务风格实验。 [公告后漂移](https://doi.org/10.2307/2491062) |
| ESG、情绪、新闻文本、北向或机构持仓、另类数据 | 可证明当时已公开的时点数据、历史披露口径、完整覆盖与改码映射。价格和成交量可先用作低频代理。 |
| 融券、多空、股指期货基差与展期、期现套利、期权备兑与保护 | 成交和结算价、可借券量与费用、合约链、保证金、行权和展期规则。使用单独的衍生品或空头账本。 [中证1000期货和期权](https://english.scio.gov.cn/pressroom/2022-07/19/content_78330079.htm) · [备兑规则](https://www.cboe.com/us/indices/dashboard/BXM/) |
| IPO、配售、打新与证券出借 | 可参与资格、限额、中签或配售、实际资金冻结、费率与交收记录。股票日线可用于上市后观察。 |
| 实时冲击、盘口队列和高频执行 | 经统一验收的盘口快照、订单队列与成交回执。现有分钟和部分逐笔档可用于成交价格近似和容量估计。 |
| 逐笔强化学习、公告或供应链图模型 | 低频在线学习与行业风格图已有回放。精细状态要补实际订单和成交反馈，公告、供应链图需要点时关系。 [潜在因子自编码器](https://doi.org/10.1016/j.jeconom.2020.07.009) |

## 共同结果与复跑

25 个扩展策略共用预测风险上限、目标主动份额 5%、两档成本和 20 日配对分块区间。2021 年用对 B0 和 F1 的主动 Sharpe 中较小的一项排名。2022–2023 和 2025–2026-11-25 留作中证1000内部比较，后一个区间同时比较固定规则迁移。每个指数、时期、费率和参照下对 25 项检验使用 Holm 校正。成分和开盘成交仍按历史归档篮子做条件回放。

在 Index 目录执行以下命令。汇总器读取固定的实验目录名，重跑时可通过 --analysis-root 指向相同结构。

~~~bash
.venv/bin/python enhancement/scripts/study_strategy_families.py --output enhancement/analysis/csi1000-families-v1
.venv/bin/python enhancement/scripts/study_strategy_families.py --index 000905 --freeze enhancement/analysis/csi1000-families-v1/selection.json --output enhancement/analysis/csi500-families-v1
.venv/bin/python enhancement/scripts/study_strategy_families.py --index 000300 --freeze enhancement/analysis/csi1000-families-v1/selection.json --output enhancement/analysis/csi300-families-v1
.venv/bin/python enhancement/scripts/study_strategy_families.py --adaptive --output enhancement/analysis/csi1000-adaptive-v1
.venv/bin/python enhancement/scripts/study_strategy_families.py --adaptive --index 000905 --freeze enhancement/analysis/csi1000-adaptive-v1/selection.json --output enhancement/analysis/csi500-adaptive-v1
.venv/bin/python enhancement/scripts/study_strategy_families.py --adaptive --index 000300 --freeze enhancement/analysis/csi1000-adaptive-v1/selection.json --output enhancement/analysis/csi300-adaptive-v1
.venv/bin/python enhancement/scripts/study_index_execution.py --study enhancement/analysis/csi1000-families-v1 --output enhancement/analysis/csi1000-execution-methods-v1
.venv/bin/python enhancement/scripts/study_index_satellite.py --control-study enhancement/analysis/csi1000-families-v1 --output enhancement/analysis/csi1000-satellite-v1
.venv/bin/python enhancement/scripts/study_index_satellite.py --membership-only --index 000852 --control-study enhancement/analysis/csi1000-families-v1 --output enhancement/analysis/csi1000-membership-v1
.venv/bin/python enhancement/scripts/study_index_satellite.py --membership-only --index 000905 --control-study enhancement/analysis/csi500-families-v1 --output enhancement/analysis/csi500-membership-v1
.venv/bin/python enhancement/scripts/study_index_satellite.py --membership-only --index 000300 --control-study enhancement/analysis/csi300-families-v1 --output enhancement/analysis/csi300-membership-v1
.venv/bin/python enhancement/scripts/study_sparse_replication.py --control-study enhancement/analysis/csi1000-families-v1 --output enhancement/analysis/csi1000-sparse-v1
.venv/bin/python enhancement/scripts/report_enhancement_library.py --output enhancement/analysis/enhancement-library-v1
~~~

[统一指标表](enhancement/analysis/enhancement-library-v1/strategy_metrics.csv) · [25 个策略的相对 F1 净超额](enhancement/analysis/enhancement-library-v1/paired_family_comparison.png) · [稀疏采样的主动份额下界](enhancement/analysis/enhancement-library-v1/sparse_replication_bounds.csv)
