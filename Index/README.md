# A 股指数研究

一个项目覆盖历史指数复现、独立指数编制和指数增强。先复现可核验的被动基线，再比较信号、风险模型、配权、执行和成本。

| 模块 | 入口 |
| --- | --- |
| 统一研究报告 | [PROJECT.md](PROJECT.md) |
| 指数复现、规则和自编股票池 | [开发指南](replication/GUIDE.md) · [详细报告](replication/REPORT.md) |
| 指增信号、组合与回测 | [策略清单](STRATEGY_CATALOG.md) · [运行脚本](enhancement/scripts) |

## 开发环境

从仓库根目录进入 Index。两个模块共用 Python 3.12、依赖锁和虚拟环境。

~~~bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
SETUPTOOLS_USE_DISTUTILS=local .venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pytest -q
.venv/bin/python enhancement/scripts/study_calibrated_alpha.py --help
~~~

复现指南中的相对数据和配置路径以 Index/replication 为运行目录。增强脚本可从 Index 调用，输出路径及输入说明见[统一报告](PROJECT.md)。

## 本地研究输入

报告中的“本地路径”指完整回放需要的归档数据或产物。公开仓库提供代码、配置、报告、汇总指标和图。完整历史回放另需以下数据与使用权限。

| 输入 | 从工作区根目录定位 |
| --- | --- |
| 历史指数收益、月末篮子、交易日历 | Index/enhancement/data/baseline 和 Index/enhancement/data/inception |
| 因子风险和个股特异方差 | Index/enhancement/data/risk |
| 其他宽基篮子、事件、股本 | Index/replication/data |
| A 股原始行情与点时因子 | A-Share/data/processed 下的对应版本 |
| 冻结的五日股票预测，仅用于信号迁移 | A-Share/data/processed/a_share_framework_transfer_scores_repaired_v24 |

策略结果基于历史回放。不同指数、时期和试验的成本、风险、成分可用性与执行假设见研究报告。
