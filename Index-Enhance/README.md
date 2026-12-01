# 指数增强研究

[项目报告](PROJECT.md)按指数复现、信号、组合权重、成交和验收展开。[策略清单](STRATEGY_CATALOG.md)记录已做的对照及数据缺口。历史回放采用同口径被动组合和官方全收益对照，并披露成本、时期和执行假设。

## 开发环境

在 Index-Enhance 目录使用 Python 3.12 和锁定的依赖。

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python scripts/study_calibrated_alpha.py --help
.venv/bin/python scripts/study_frozen_scores.py --help
~~~

## 本地研究输入

公开仓库提供代码、配置、报告、汇总表和图。报告中标为“本地路径”的内容由数据准备及历史回放生成。完整回放需要另备对应的本地历史数据与使用权限。

| 输入 | 本地位置 |
| --- | --- |
| 官方指数日收益、历史月末篮子 | Index-Enhance 下的 data/baseline/csi1000-20261125 |
| 交易日历及核验档案 | Index-Enhance 下的 data/inception/20261125 |
| 因子协方差、逐股风险与特异方差 | Index-Enhance 下的 data/risk/csi1000-calibrated-v2 |
| 日行情与点时因子 | A-Share 下的 data/processed/daily_qfq_amount_verified_v1 和 daily_factors_amount_verified_v1 |
| 冻结的五日股票预测，仅用于信号迁移 | A-Share 下的 data/processed/a_share_framework_transfer_scores_repaired_v24 |
| 中证500、沪深300的对照数据 | Index-Build 下的 data/broad_v1 |

数据准备、研究口径和复跑命令见[指数复现](../Index-Build/README.md)和[项目报告](PROJECT.md)。原始数据、逐股权重、模型预测与逐日账户明细在本地保留。
