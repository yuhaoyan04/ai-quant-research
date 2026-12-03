# A-Share：A 股截面选股研究

[PROJECT.md](PROJECT.md) 是唯一持续维护的研究报告，按数据、时序、模型、组合、成交、结果和限制展开。本文件只说明开发与复现。

## 当前实验

- 61 列 RankX、冻结的五日相对收益 XGBoost / Ridge 分数；本轮不拟合、不搜参。
- 严格 / 宽松 / 理想成交 × 只多 / 只空 / 多空；1亿元、五袖滚动、统一99%目标总敞口及200总名额。
- 2020–2024 连续年度模型账户，加2020至2024五个扩展训练静态切分，共108个账户。逐条验证标签成熟日和 purge。
- 本轮不访问2025–2026结果；这些年份过去已被旧方案查看，不能称为未见独立验证。
- 做空统一假设目标可借，费率8%/年、额外现金保证金100%；真实历史券源未验证。公司行动采用参考价比例代理。

协议见 [direction_execution_v44.yaml](config/direction_execution_v44.yaml)，活动入口见 [current_research.yaml](config/current_research.yaml)。旧版本保留供追溯，不是当前默认策略；旧报告发布器不会重新拼回统一报告。

## 环境与测试

使用 Python 3.12：

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

测试使用临时/合成样本，无需本地全量行情，不触发下载或预留期评价。

## 目录与复现

| 路径 | 内容 |
|---|---|
| `PROJECT.md` | 研究报告和当前结果 |
| `config/` | 数据、因子、模型、持仓、费用及访问边界 |
| `src/quant_research/` | 数据、时序、因子及基础回测模块 |
| `scripts/` | 采集、实验、独立账本审计、报告发布和代码导出 |
| `tests/` | 算法、边界和协议测试 |
| `docs/figures/` | 报告展示图 |
| 本地 `data/`、`run_logs/` | 行情、模型、预测、账本及机器验收记录；不上传 Git |

复现全量结果需要先取得报告所列免费源、构建历史版本及其哈希清单，单独克隆仓库不会取得行情或冻结模型。具备这些前置文件后：

```bash
python scripts/run_current_research.py --phase execution
python scripts/run_current_research.py --phase audit
python scripts/run_current_research.py --phase analysis
```

`--phase all` 顺序执行以上步骤；有回执的任务验证哈希后复用。当前入口拒绝 `fit`，也不提供预留期评价阶段。独立运行明细：

```bash
python scripts/research_direction_execution_v44.py
python scripts/analyze_direction_execution_v44.py
python scripts/audit_direction_prices_v44.py
python scripts/audit_direction_lineage_v44.py
python scripts/analyze_market_context_v44.py
python scripts/publish_direction_execution_v44.py
```

机器结果保存在本地 `data/processed/a_share_direction_execution_v44_final/`；旧完整报告压缩备份也在该目录。公开仓库只包含代码、配置、报告与图表，不包含行情、模型、预测、逐笔账本或压缩备份。代码导出：

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

公开数据源不保证长期可用；研究中的财务时点、公司行动、借券和五分钟撮合限制见报告最后一节。
