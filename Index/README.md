# A 股指数研究

[![Python 3.12](https://img.shields.io/badge/Python-3.12-306998)](#开发环境)
[![指数看板](https://img.shields.io/badge/指数研究-交互看板-096652)](https://yuhaoyan04.github.io/ai-quant-research/)

一个项目覆盖历史指数复现、独立指数编制和指数增强。先复现可核验的被动基线，再比较信号、风险模型、配权、执行和成本。

中证1000在已核验的近期全收益窗口内，年化跟踪误差为 **0.118%**。2022–2024 年历史指增候选在单边 10 bp 下主动 Sharpe 为 **2.30**。当前归档中，沪深300和中证1000合计 **404** 个调仓窗口里有 **0** 个满足全部正式回放条件，主要缺口是委托前权重可用性的证据。

| 模块 | 入口 |
| --- | --- |
| 统一研究报告 | [PROJECT.md](PROJECT.md) |
| 时点、样本切分与实盘前准入 | [验证合同](VALIDATION.md) |
| 交互证据看板 | [在线展示](https://yuhaoyan04.github.io/ai-quant-research/) · [源码与数据构建](dashboard/) |
| 指数复现、规则和自编股票池 | [开发指南](replication/GUIDE.md) · [详细报告](replication/REPORT.md) |
| 指增信号、组合与回测 | [策略清单](STRATEGY_CATALOG.md) · [运行脚本](enhancement/scripts) |

![指数研究证据看板预览](dashboard/preview.png)

## 开发环境

从仓库根目录进入 Index。两个模块共用 Python 3.12、依赖锁和虚拟环境。

~~~bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
SETUPTOOLS_USE_DISTUTILS=local .venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pytest -q
.venv/bin/python dashboard/build.py --check
node --check dashboard/app.js
.venv/bin/python enhancement/scripts/study_calibrated_alpha.py --help
~~~

复现指南中的相对数据和配置路径以 Index/replication 为运行目录。增强脚本可从 Index 调用，输出路径及输入说明见[统一报告](PROJECT.md)。

从 Index 目录运行 `python -m http.server 8765 --bind 127.0.0.1 --directory dashboard`，打开本地 `http://127.0.0.1:8765` 即可切换 63／126 日滚动窗口、历史区间、费用和指数。看板使用公开汇总数据，可离线运行。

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
