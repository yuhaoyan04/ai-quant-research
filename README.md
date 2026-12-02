# ai-quant-research

量化研究工作区，包含 A 股截面选股、宽基指数复现和指数增强。各项目保留独立的研究报告、开发入口和可公开的实验对照。

[![tests](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml/badge.svg)](https://github.com/yuhaoyan04/ai-quant-research/actions/workflows/tests.yml)

| 项目 | 研究文档 | 开发与复现 |
|---|---|---|
| A 股截面选股 | [研究报告](A-Share/PROJECT.md) | [开发入口](A-Share/README.md) |
| 指数研究 | [研究报告](Index/PROJECT.md) | [开发入口](Index/README.md) · [策略清单](Index/STRATEGY_CATALOG.md) |

仓库只分发代码、配置、文档与报告展示图表，不包含本地行情、训练数据、模型权重、预测或账户账本。自动化测试使用临时与合成样本，可以在没有历史数据的克隆中运行；完整历史研究需要先采集和构建相应本地数据。

A 股截面选股使用从 2010 年扩展的五组成熟样本训练，历史回放均止于 2024；另完成逐年换模型、账户不重置的连续回放与全链审核。2025–2026 年保留期继续封存。指数复现覆盖和指数增强各轮回放的区间、成本与限制见对应报告。

旧的根目录单项目布局已迁移到 `A-Share/`，历史版本保留在 Git 历史中。

根目录 `pyproject.toml` 仅兼容现有 CI 的根目录安装与测试命令；常规开发仍按 `A-Share/README.md` 在子目录安装。现有 workflow 保持原样。

现有 CI 使用 Python 3.11，因此根兼容入口在该版本下解析可兼容的 XGBoost 3.x；完整研究请使用子项目说明中的 Python 3.12 与固定依赖。CI 的兼容环境不用于生成历史研究业绩。
