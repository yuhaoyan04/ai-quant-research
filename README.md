# ai-quant-research

**从金融数据到可执行组合的量化研究。**

[![Tests](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml/badge.svg)](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Research](https://img.shields.io/badge/Research-Data%20%C2%B7%20Signals%20%C2%B7%20Execution-245C89)
[![Dashboard](https://img.shields.io/badge/Index-Interactive%20dashboard-237A57)](https://yuhaoyan04.github.io/ai-quant-research/)

## 研究项目

| 项目 | 研究问题 | 阅读入口 |
|---|---|---|
| **A 股横截面选股** | 历史点时数据、因子研究、风险与成本优化、分钟成交与权益记账 | [项目概览](A-Share/README.md) · [完整报告](A-Share/PROJECT.md) |
| **指数复现与增强** | 历史篮子复现、前复权、HGB与因子风险、历史费税研究账户 | [项目概览](Index/README.md) · [完整报告](Index/PROJECT.md) · [最终数据](Index/results/README.md) · [交互看板](https://yuhaoyan04.github.io/ai-quant-research/) |

## A 股项目速览

1 亿元只多组合，279 列候选因子，最终采用四因子价格风险评分、五袖滚动与交易成本优化。

| 执行方式 | 净 Sharpe | CAGR | 最大回撤 |
|---|---:|---:|---:|
| 尾盘 close5d | 1.083 | 11.96% | 9.99% |
| 开盘 open5d | 1.073 | 11.88% | 9.90% |

2025-01-02 至 2026-11-25 为已观察开发评估期；收益包含模拟手续费、价差、冲击及实际容量约束。该结果不代表独立样本验证或已确认的稳定 alpha。

[策略原理与数据处理](A-Share/PROJECT.md) · [最终配置](A-Share/config/strategy.yaml) · [净值与成本数据](A-Share/docs/results/factor_group_metrics.csv) · [代码导航](A-Share/README.md#阅读与代码导航)

## 指数项目速览

保留历史点时股票池与退市证券，用原价/前复权、HGB截面评分及因子风险优化研究周频指数增强。当前采用开盘理想成交，只扣历史手续费与印花税，不设置滑点、冲击、容量及可成交性限制。

| 2020—2024开发比较 | 几何年化净超额 | 主动IR | 年化实际TE |
|---|---:|---:|---:|
| 沿用旧目标，同费用执行 | +1.3674% | 2.0562 | 0.6229% |
| HGB重新优化，同费用执行 | +1.8633% | 2.3043 | 0.7733% |

两者相对相同费用的指数权重组合。开发后段2023—2024的HGB主动IR为1.8610；结果不等同样本外或10亿元实盘业绩。原含成交限制账户和2025—2026冻结结论另存，未被覆盖。

[当前算法](Index/src/index_research/) · [数据与复核](Index/docs/REPRODUCIBILITY.md) · [可编辑流程图](Index/diagrams/index_research.drawio)

## 开发与复核

各项目在自己的目录中维护环境和研究入口：

- A 股：按 [开发说明](A-Share/README.md#快速开始)安装；`python research.py check` 复核文档、依赖与公开净值，`python research.py test` 运行算法和账本测试。
- 指数：按 [开发说明](Index/README.md)安装；`python verify_public.py --output /tmp/index-verification` 复核最终数据与指标，`python -m pytest -q` 运行时点、风险、优化及执行测试。

仓库保留当前实现、最终报告及相应汇总结果。大体量行情与训练产物在本地管理，旧版本由 Git 历史保存。根目录 `pyproject.toml` 为现有 A 股 CI 提供安装兼容入口。
