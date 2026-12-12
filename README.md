# ai-quant-research

量化研究工作区，包含 A 股截面选股、宽基指数复现和指数增强。各项目保留独立的研究报告、开发入口和可公开的实验对照。

[![tests](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml/badge.svg)](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-306998)](Index/README.md#开发环境)
[![指数看板](https://img.shields.io/badge/指数研究-交互看板-096652)](https://yuhaoyan04.github.io/ai-quant-research/)

| 项目 | 研究文档 | 开发与复现 |
|---|---|---|
| A 股截面选股 | [研究报告](A-Share/PROJECT.md) | [开发入口](A-Share/README.md) |
| 指数复现与周频增强 | [研究报告](Index/PROJECT.md) · [成交与成本对照](Index/PROJECT.md#4-从目标到成交) · [技术选型](Index/TECHNICAL_DESIGN.md) | [开发入口](Index/README.md) · [验证合同](Index/VALIDATION.md) · [交互看板](https://yuhaoyan04.github.io/ai-quant-research/) |

仓库只分发代码、配置、文档与报告展示图表，不包含本地行情、训练数据、模型权重、预测或逐股账户账本（提供可审计的日频账户汇总）。自动化测试使用临时与合成样本，可以在没有历史数据的克隆中运行；完整历史研究需要先采集和构建相应本地数据。

A 股截面选股已更新为279因子库、严格滞后标签、1亿元只多五袖持仓、分钟成交与实际权益账本。2025-01-02至2026-11-25已经用于查看和选型，明确标记为开发评估期；当前可行候选close/open净Sharpe为1.083/1.073，尚未达到1.5目标，也未确认稳定alpha。完整过程见[A股研究报告](A-Share/PROJECT.md)及[公式与图表阅读版](A-Share/docs/PROJECT.html)。

指数项目v1历史验证主动IR0.7798、几何年化净超额+0.6245%、TE0.6651%，目标未通过。v2完成14个新候选的开发机制对照：原生HGB开发IR2.378但超风险，专属风险校准后IR2.310、TE0.7519%，滚动风险仍超限；未对新候选重开2025–2026。指数基线新增区间TE0.1191%。[项目主报告](Index/PROJECT.md) · [v2完整对照与图表](Index/RESEARCH_V2.md) · [原历史验证](Index/FINAL_EVALUATION.md)。

旧的根目录单项目布局已迁移到 `A-Share/`，历史版本保留在 Git 历史中。

根目录 `pyproject.toml` 保留现有 CI 的安装与测试兼容入口；A股项目常规开发按 `A-Share/README.md` 在子目录安装，推荐 Python 3.12。指数项目使用独立依赖锁和 Python 3.12，运行入口见其开发说明。

现有 GitHub CI 使用 Python 3.11 和根目录兼容入口；测试采用合成样本，不下载行情、不执行历史训练或回测。1121项本地及无数据独立代码包测试已通过；完整历史研究仍需要匹配版本的本地数据与封存清单。
