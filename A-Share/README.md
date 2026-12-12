# A股横截面选股研究

[研究报告](PROJECT.md) · [公式与图表阅读版](docs/PROJECT.html)

免费行情、真实公司行动、279因子、严格成熟标签、模型/组合配对实验及分钟成交权益账本。资金1亿元，只多，五袖滚动，保留真实部分成交。

2025–2026已观察开发区间：当前可行候选close/open净Sharpe **1.083/1.073**；原冻结策略为0.859/0.743。尚未达到Sharpe≥1.5及跨区间升级门槛，保留原冻结策略作研究对照，不将局部最优升级为有效策略。不称为独立留出验证或实盘产品。

安装（Python3.12）：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,full-study]" -r requirements-development-v90.txt
```

无数据算法与账本测试：

```bash
PYTHONPATH=src:scripts PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

本地只读封存校验（需匹配版本的行情、模型及归档）：

```bash
PYTHONPATH=src:scripts .venv/bin/python scripts/run_current_research.py --phase audit
```

数据、模型权重与账本不分发。代码测试验证边界及算法，完整净值复现需要按报告来源重建匹配版本的数据。协议、全部试验和失败修复记录保留；默认入口不启动训练或调参。

实现入口：[数据与标签](scripts/prepare_final_evaluation_v88.py)、[因子定义](config/factor_catalog_v82.json)、[模型训练](scripts/train_conditional_domain_v91.py)、[风险与换手](src/quant_research/convex_risk_weights.py)、[日期成本优化](src/quant_research/dated_cost_weights_v100.py)、[实际库存回测](scripts/replay_final_evaluation_engine_v88.py)、[独立审核](scripts/audit_new_forecasts_v101.py)。
