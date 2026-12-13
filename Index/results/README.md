# 最终结果

| 目录 / 文件 | 内容 |
| --- | --- |
| strategy/daily.csv | 最终增强与同执行指数账户，2020—2026连续日汇总，共3342行 |
| strategy/metrics.csv | 9个窗口的最终指标 |
| strategy/inference.csv | 已完成的配对循环块统计 |
| strategy/seal.json、audit.json | 原封存结论与股票级独立审计回执；不把本次整理当成新回测 |
| replication/ | 官方对照、主要复现口径、重合度和事件核验汇总 |
| data/ | 费用与权益示例底稿 |
| provenance.json | 旧归档提交、源文件摘要、筛选/合并处理记录 |
| code-lineage.json | 原冻结函数到当前模块的AST指纹 |
| manifest.json | 当前发行版文件摘要 |

仅保留主策略hgb_mean_fast20及passive_weekly。日频数据从原汇总选择对应账户并拼接不重叠区间，没有重新计算交易或选择其他策略。原始统计结论与参考价估值假设保持不变。
