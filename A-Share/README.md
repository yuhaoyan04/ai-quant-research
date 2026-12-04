# A-Share：A 股截面选股研究

[PROJECT.md](PROJECT.md) 是唯一持续维护的研究报告；[公式预渲染阅读副本](docs/PROJECT.html) 可下载后在本地浏览器打开。本文件只说明开发与复现。

## 当前实验

- 最新审核发现6个交易状态矛盾证券日，5个获得源分钟佐证，4条旧复权链接需要改正；冻结旧结果保留，数据准入暂未通过。
- 新增60组X/Y配对诊断；2模型、5切分、固定参数。只报告原预测IC和分组收益，不自动晋级，也不与旧净值混算。
- 新时序组件：t日收盘信号，t+1开盘/尾盘入场，t+6同阶段退出，t+7保守成熟。严格固定到期、逾期退出和原缓冲留仓是不同策略。
- 已重算Open/Close/VWAP的1d/5d及隔夜/日内分量，并按原键关联61列原始因子；候选日频表仍受源数据审核限制，不是已修复可直接训练的数据。
- 61列RankX、冻结的五日相对收益 XGBoost / Ridge；股票模型不重训、不搜参，2025–2026不新增评价。
- 本轮：经济价值换股、单期收益风险成本优化、历史容量约束、多期均匀/衰减规划，共60个新账户，复用12个原严格单多参照。
- 追加经济换股并列择序修订12个账户，以及每日等权维护12个诊断账户，用于定位目标维护频率；明确为结果驱动后续研究，非独立验证。
- 两模型、五个静态切分和连续年度模型账户；1亿元、五个信号袖、严格成交、历史费用、实际现金与T+1。
- 原方向研究108个账户保留在报告：严格/宽松/理想 × 只多/只空/多空。借券仍是假设，不是实盘证明。
- 尚无同时满足近满仓、低换手和系统性Sharpe改善的升级方案；公司行动仍采用比例再投资代理，分袖规划尚未完全联合净额化。

[组合协议](config/portfolio_decisions_v45.yaml)、[后续诊断协议](config/portfolio_frequency_control_v45.yaml)、[活动入口](config/current_research.yaml)。原只多缓冲保留为历史参照，不自动晋级最高回测数字。旧方案曾查看2025–2026，不能称未见独立验证。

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

最新时序与报告审核（不运行2025–2026）：

```bash
python scripts/audit_adjustment_events_v46.py
python scripts/audit_trade_status_v46.py
python scripts/research_preprocessing_v46.py --workers 6
python scripts/build_execution_timeline_v47.py
python scripts/assemble_timed_daily_v47.py
python scripts/check_scheduled_replay_v47.py
python scripts/publish_report_review_v46.py
npm install --prefix /tmp/quant-report-math markdown-it markdown-it-texmath katex
node scripts/render_report_html.js /tmp/quant-report-math/node_modules
```

`scheduled_long_replay.ScheduledLongReplay` 为新逐事件只多引擎，支持 `tail`、需要真实竞价观察的 `open`、显式条件假设的 `open_proxy`。默认买单仅计划入场窗有效，退出失败保留逾期库存。股票、批次、袖、订单、剩余意图和四段PnL分别归档。真实分红/转增须有提交前已知的核验记录；不由开盘或参考价差自动创造权益。

下面为冻结旧研究的复现入口，不会将旧账户自动改名为新时序结果；旧发布器也不会覆盖最新报告：

```bash
python scripts/run_current_research.py --phase execution
python scripts/run_current_research.py --phase audit
python scripts/run_current_research.py --phase analysis
```

`--phase prepare` 准备历史尾盘容量及训练期持续性估计。`--phase all` 顺序准备并执行以上步骤；有回执的任务验证哈希后复用。当前入口拒绝 `fit`，也不提供预留期评价阶段。独立运行明细：

```bash
python scripts/prepare_portfolio_v45.py
python scripts/prepare_frequency_control_v45.py
python scripts/research_portfolio_decisions_v45.py
python scripts/analyze_portfolio_decisions_v45.py
python scripts/audit_portfolio_prices_v45.py
python scripts/audit_portfolio_lineage_v45.py
python scripts/research_frequency_control_v45.py
python scripts/research_rank_tie_control_v45.py
python scripts/analyze_frequency_control_v45.py
python scripts/analyze_rank_tie_control_v45.py
python scripts/audit_all_portfolio_prices_v45.py
python scripts/diagnose_portfolio_calibration_v45.py
python scripts/evaluate_portfolio_uncertainty_v45.py
python scripts/publish_portfolio_decisions_v45.py
```

活动入口的 `all` 包含主矩阵、后续诊断、收益校准诊断和报告；`analysis` 只审计已有结果并更新图表。后续诊断保留其结果驱动属性，不会因为纳入复现入口而变成预注册验证。


机器结果保存在本地 `data/processed/a_share_portfolio_decisions_v45_final/`；旧完整报告压缩备份也在该目录。公开仓库只包含代码、配置、报告与图表，不包含行情、模型、预测、逐笔账本或压缩备份。代码导出：

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

公开数据源不保证长期可用；研究中的财务时点、公司行动、借券和五分钟撮合限制见报告最后一节。
