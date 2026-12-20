# 研究结果与复核底稿

| 目录 / 文件 | 口径与内容 |
| --- | --- |
| **research_v2/daily.csv** | 当前费用简化研究账户，2020—2024；4账户×1,212日，完整资金账本 |
| research_v2/metrics.csv | 3个候选×全开发/前段/后段，共9个窗口 |
| research_v2/spec.json、audit.json | 预声明候选、执行假设、输入摘要、状态与估值沿用统计 |
| research_v2/decisions.csv | HGB和先验的514次优化证书与预测TE |
| research_v2/inference.json | 已开发样本的配对块区间，不是全新留出显著性 |
| research_v2/prices_manifest.json | 1,642万行前复权层的年度摘要与收益恒等校验 |
| research_v2/universe_summary.json、data_audit.json | 名单、官网分页缺口、正常/退市采集回执及原数据检查 |
| research_v2/qfq_example.csv、fee_schedule.csv | 当前真实价格样例与费率阶梯，图表可重画 |
| strategy/ | 原含成交限制账户的冻结结果、seal及审计；没有被新研究覆盖 |
| replication/ | 已归档的官方对照、成分重合和指数误差，新归一化不改变同段收益 |
| data/ | 原权益和成本示例，保留作旧口径溯源，非新账户全部使用 |
| provenance.json、code-lineage.json、manifest.json | 原结果来源、原函数AST、当前发行版摘要 |

当前主候选hgb_mean_fee_only，详情见[主报告](../PROJECT.md)。指数权重组合passive_fee_only是相同费用的基准，不是无成本官方点位。旧目标对照和先验也保留，避免只发布最优一条曲线。2025—2026原检验仍属旧口径，不与新开发结果拼接。

## 最新数据核验与模型对照

research_v3/保留：dataset_manifest.json（固定价格分区摘要）、snapshot_coverage*（周频快照匹配）、daily_coverage*与no_quote_days.csv（每日生命周期与停牌解释）、data_quality.json、identity_and_lifecycle.json和adjustment_cases.json。代码集合、真实K线、估值行及特殊假设分别计数，不能把“无未解释缺口”改写成“所有原始报价绝对正确”。

model_spec.json在训练前固定三个候选；training_receipt.json记录10次年度拟合、成熟时钟与输入摘要。model_daily.csv仅含3个新方案×1,212日，旧基准与指数权重账户复用research_v2/；model_metrics.csv含12个窗口，model_rank_ic_daily.csv使平均RankIC可公开重算，model_comparison.json记录配对块比较和主策略保留结论。全属开发研究，原冻结历史检验未重跑。

## 固定HGB的2025—2026历史验证

research_evaluation/独立保留本次费用简化账户的测试结果：daily.csv为两账户×459日；metrics.csv含全期、2025及2026部分年度；decisions.csv为98次主策略求解证书；inference.json为20/60日配对块描述区间。protocol.json与attempt.json在执行前固定候选、输入摘要和验收条件，warmup_check.json证明测试计算前已核对2020—2024的2,424条账户记录。

seal.json保留本次真实结论：年化净超额为正、IR低于2，区间检查未全部通过；旧口径暴露仍存在。pre_evaluation_technical_abort.json记录首次预热检查因0.001873元数值差异停止，零个测试交易日被计算；修正为一分钱的预热对账容差后才开始唯一一次测试回放，未更改经济参数。audit.json覆盖完整预热和测试，test结果单独计数。原strategy/、research_v2/和research_v3/结果未改写。
