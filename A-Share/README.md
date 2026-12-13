# A 股横截面选股研究

[![Tests](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml/badge.svg)](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Portfolio](https://img.shields.io/badge/Portfolio-Long%20only-237A57)
![Capital](https://img.shields.io/badge/Capital-CNY%20100M-245C89)

**从历史点时数据出发，检验横截面信号能否在真实交易约束下转化为组合收益。**

[研究报告](PROJECT.md) · [公式与图表阅读版](docs/PROJECT.html) · [最终策略配置](config/strategy.yaml) · [结果数据](docs/results/factor_group_metrics.csv)

## 最终方案与结果

279 列候选因子用于研究；最终方案使用四个价格风险因子，经截面 RankX 打分，以风险与交易成本优化构建 1 亿元只多组合。五袖轮换、持有缓冲和实际库存参考共同控制换手。

| 执行方式 | 净 Sharpe | CAGR | 最大回撤 | 平均股票仓位 | 年双边换手 |
|---|---:|---:|---:|---:|---:|
| 尾盘 close5d | 1.083 | 11.96% | 9.99% | 98.9% | 3.7 倍 |
| 开盘 open5d | 1.073 | 11.88% | 9.90% | 98.5% | 3.9 倍 |

2025-01-02 至 2026-11-25 为**已观察的开发评估期**。收益计入历史税费、模拟价差与冲击、成交量上限及部分成交；仓位统计剔除前 20 个建仓日。当前证据支持风险与换手控制，尚未证明稳定的增量 alpha。

![最终策略的净值、回撤与股票仓位](docs/figures/strategy.png)

## 阅读与代码导航

| 环节 | 核心实现 | 重点问题 |
|---|---|---|
| 数据与身份 | [日频点时表](src/quant_research/daily_pit.py) · [分钟下载](scripts/download_minute_archive.py) | 稳定证券标识、退市历史、单位与交易日历 |
| 公司行动 | [证据核验](src/quant_research/corporate_action_evidence.py) · [复权](src/quant_research/daily_qfq.py) | 真实除权除息日连接，普通跳空保留 |
| 因子与预处理 | [完整因子定义](config/factor_catalog_v82.json) · [因子构建](scripts/build_factors_v82.py) | 当日填补、因果窗口、训练期去冗余 |
| 标签与训练 | [执行时序](src/quant_research/execution_timeline.py) · [基线训练](scripts/train_metadata_safe_v82.py) | t+1 建仓、t+6 退出、成熟标签 purge |
| 评分与组合 | [四因子评分](scripts/replay_price_only_v97.py) · [日期成本优化](src/quant_research/dated_cost_weights_v100.py) | 风险、实际库存与非对称买卖成本 |
| 成交与记账 | [成交引擎](src/quant_research/intraday_backtest.py) · [权益账本](scripts/replay_final_evaluation_engine_v88.py) | T+1、涨跌停、容量、股息与送转 |
| 独立检查 | [账本守恒](src/quant_research/account_audit_v89.py) · [优化目标审核](scripts/audit_dated_objectives_v103.py) | 现金/持股/权益一致，独立 KKT 验证 |

`scripts/` 保留最终数据、基线和回测链条实际调用的脚本。部分依赖名中的版本号用于识别实现来源，不代表仍保留各轮实验结果。

## 快速开始

在 `A-Share/` 下运行，推荐 Python 3.12：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,full-study,market-data]"
.venv/bin/python research.py check
.venv/bin/python research.py test
```

`check` 不下载行情：检查源码依赖、报告链接，并用已发布的每日净值重新计算全部 22 个账户的 Sharpe、CAGR、回撤与 Calmar。`test` 覆盖复权、缺失值、时序、优化、成交及账本边界。

## 目录

```text
A-Share/
├── PROJECT.md               # 唯一研究正文
├── README.md                # 项目入口与复现导航
├── research.py              # 离线检查与测试入口
├── config/strategy.yaml     # 最终主策略设置
├── src/quant_research/      # 数据、因子、组合、成交与账本组件
├── scripts/                 # 最终处理、训练、回放链条及报告构建
├── tests/                   # 对应实现的算法与边界测试
└── docs/
    ├── PROJECT.html         # 同一报告的公式阅读版
    ├── diagrams/            # Mermaid、SVG、可编辑 draw.io
    ├── figures/             # 正文使用的最终图表
    └── results/             # 报告引用的账户汇总与每日净值
```

## 数据与结果复核

[报告第 2 节](PROJECT.md#2-数据与公司行动)记录公开数据源、schema、样本和质量边界。完整行情、分钟柱及原始权益凭证按该来源在本地构建；仓库保留报告使用的汇总指标和净值，不上传大体量行情或模型文件。

[账户汇总](docs/results/factor_group_metrics.csv)和[每日净值](docs/results/factor_group_nav.csv)包含主策略及十组固定因子对照，`group=0` 为主策略。分组对照使用相同日期、资金和执行规则；高训练 IC 没有形成更高净收益的递增关系。

财务倍数依赖供应商可用日期假设；主策略不使用财务因子。开盘容量用首五分钟量代理，冲击系数需要真实订单数据校准。复权价用于因子与标签，原价、真实股数与现金用于账户记账。

## 更新报告

```bash
npm ci
npm run report
```

报告中的两张流程图使用可编辑的 [Mermaid](docs/diagrams/workflow.mmd) 与 [draw.io](docs/diagrams/workflow.drawio) 节点；修改节点后需同步更新 SVG。公式使用 LaTeX，经 KaTeX 检查后生成阅读版。
