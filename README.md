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

A 股截面选股已完成原快照的五组时间切分和条件账户回放，历史评估止于 2024。本轮补证公司行动日期，并修复600387历史日线截断；新增数据仍待全市场合并、重新训练和回放，原结果不作为修订后的绩效。2025–2026 年保留期继续封存。指数项目已完成冻结版本的2025–2026历史保留期验证：中证1000条件增强主动IR0.7798、几何年化净超额+0.6245%、年化TE0.6651%，未达到IR≥2，研究结论已归档。指数基线新增区间TE0.1191%；完整方法、统计与实盘边界见[最终报告](Index/FINAL_EVALUATION.md)。

旧的根目录单项目布局已迁移到 `A-Share/`，历史版本保留在 Git 历史中。

根目录 `pyproject.toml` 仅兼容现有 CI 的根目录安装与测试命令；常规开发仍按 `A-Share/README.md` 在子目录安装。指数项目使用独立依赖锁和 Python 3.12，运行入口见其开发说明。

现有 CI 使用 Python 3.11，因此根兼容入口在该版本下解析可兼容的 XGBoost 3.x；完整研究请使用子项目说明中的 Python 3.12 与固定依赖。CI 的兼容环境不用于生成历史研究业绩。
