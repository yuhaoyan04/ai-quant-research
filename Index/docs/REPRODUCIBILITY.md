# 复核与计算接口

## 公开复核

按README安装后运行：

```bash
python -m pytest -q
python verify_public.py --output /tmp/index-verification
```

测试使用临时或合成数据，覆盖未来行情扰动不改变当前X、标签成熟、真实权益跳空、因子收缩、成熟风险反馈、优化证书及约束、现金不足、历史费用、收益统计和重复执行保护。结果复核检查文件摘要、代码函数谱系、两账户日记账、开发/检验衔接、9个统计窗口及报告链接。

这能复核已发布的结果，不替代从私有原始输入重跑股票级研究。未在本次整理中训练、选型或重跑任何经济账户。

## 计算接口与输入

| 阶段 | 接口 | 输入 / 输出 |
| --- | --- | --- |
| 篮子事件 | events.schedule、open_target、delisting_loss | 历史收盘快照、定期与临时生效名单、当时股本代理 → 生效篮子与退出估值调整；不将生效日收盘权重回填开盘 |
| 连续行情 | prices.adjust_year | 已核对参考价、状态和上一年尾状态 → 复权OHLC、收益、连续段 |
| 特征与标签 | features.calculate、rank_and_label | 全市场分批证券行情、会话日历、决策日期 → 18列X、资格、open5d及成熟日期 |
| 模型 | model.fit_model | 当前拟合日前四年、已成熟周频训练锚 → 固定参数HGB；日期等权 |
| 评分 | signals.features、score_vectors、score_components | 前收连续行情生成三腿先验；模型预测、当前资格、先验 → 两个头及等权alpha |
| 风险 | risk.fit_cross_section、shrink_factor、specific_shrink | 历史行业/规模/动量暴露与收益 → 因子收益、残差、F与D |
| 反馈 | feedback.Feedback | 严格更早的未缩放目标簿、已成熟收益 → 慢/快方差倍率 |
| 组合 | account.target、optimizer.solve_consensus | 基准、当前实际持仓、评分、风险、流动性与锁仓 → 目标与求解证书 |
| 执行 | market.Market、account.step | 开盘可成交状态、容量、实际现金 → 日损益与更新持仓 |
| 统计 | statistics.metrics、bootstrap | 同日历策略与被动收益 → 净超额、IR、TE、回撤及区间 |

这些接口保留冻结实现的函数/类；函数AST指纹见results/code-lineage.json。整理仅删除文件式实验入口并统一包导入；最终参数见config/strategy.json。调用时使用带日期、稳定ID及完整列的本地数据，不以示例少量行情替代真实研究。

完整股票级执行仍需历史成分/权重事件、证券映射、逐日参考价/状态/可用日期、复权行情、成熟训练样本、F/D上下文、两个参考簿及真实起始持仓现金。数据读取应按证券分批，避免将全市场全历史同时展开为稠密矩阵。数据格式和单位见DATA.md与字段字典。

## 保持研究边界

2020—2024曾做多轮开发；2025—2026历史检验已经完成，且部分旧实验曾查看该时段，不能称全新独立留出期。原始单次经济尝试、统计、失败对照和输入锁仍可在归档核查。results/strategy/seal.json保留原封存结论：目标IR≥2未通过，结果整理不改变它，也不把其他开发赢家替换为主策略。

新代码没有自动解封、重试或在2025—2026选优的命令；governance提供开发日期门槛与原子执行标记。原始本地输入及研究证据保持不变。正式实盘还缺盘前篮子证据、逐户权益现金流、整数股/T+1、竞价量与券商回报。

## 归档与环境

原发布树固定在[2536a1c](https://github.com/yuhaoyan04/ai-quant-research/tree/2536a1c8ad3e95d88b719c5a6dc3d398fa46b00a/Index)，包含完整探索记录与封存链；本地另存压缩归档。本发行版只保留最终算法、必要数据与一份主报告。

requirements.lock保留生成结果时的锁定科学计算环境。Index独立CI模板在ci/，当前发布凭据缺workflow权限，未宣称Index已启用远端CI。仓库已有A-Share测试独立运行，本次不改动它。
