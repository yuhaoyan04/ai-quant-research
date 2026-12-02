# A 股截面选股研究

日频因子产生信号，次日尾盘执行，通过五袖滚动持仓、排名与权重缓冲控制换手，并在股数级账户中模拟现金、部分成交和历史交易费用。

**研究结论、公式、实验路径、图表与限制统一维护在 [PROJECT.md](PROJECT.md)。** 本文件只说明开发和复现入口。

## 研究边界

- 研究采用 2020、2021、2022、2023、2024 五个切分点；训练从 2010 年扩展，测试均截至 2024 年。2006–2009 年用于历史预热。
- 2025、2026 年保持封存，不参与当前拟合、选型或新增收益评估。旧项目曾查看部分历史结果，当前隔离不等于从未查看的独立验证。
- 当前五组研究入口：[固定协议](config/final_multifold_v32.yaml)；[当前入口](config/current_research.yaml) 与报告均使用 61 列 RankX / VWAP5d 固定参考。261 列保持候选库，旧研究归档不覆盖。
- 财务可用日期采用已约定的供应商假设；企业行动仍有比例代理；五分钟行情不能还原盘口队列。结果属于历史模拟。

## 仓库包含什么

```text
A-Share/
├── PROJECT.md                 # 唯一持续维护的研究报告
├── factors.md                 # 因子设计参考
├── config/                    # 数据、模型、持仓与回测设置
├── src/quant_research/         # 数据处理、因子、时序与回测实现
├── scripts/                   # 下载、构建、实验、诊断与审计入口
├── tests/                     # 使用临时/合成样本的自动化测试
└── docs/
    ├── figures/               # 报告展示图表
    └── archive/               # 历史资料，当前结论以 PROJECT.md 为准
```

**不随 Git 分发**：`data/`、`run_logs/`、虚拟环境、训练模型、预测、原始/处理后行情、标签表、逐笔账本及大型归档。公开文档保留汇总实验结论和展示图表；“本地归档”对应路径见报告 Markdown 注释及 `docs/local-artifacts.json`，该索引不包含数据记录。

## 环境

使用 Python 3.12。安装时启用股票模型及绘图依赖：

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

`requirements-dev.lock` 记录研究环境依赖约束；XGBoost 和 Matplotlib 版本由 `pyproject.toml` 的 `close1d` 依赖组固定。测试不要求下载本地历史行情，也不会运行全量下载或打开封存期。

## 完整研究入口

完整回放需要先按报告采集、对齐日线与五分钟数据，并构建相应版本清单。仅克隆代码不会得到历史数据或已经拟合的模型；以下命令用于具备前置数据后的执行，不是无数据的快速演示。

| 工作 | 固定设置 | 入口 |
|---|---|---|
| 已授权的预留期评价：2025–2026-11-25，单个固定 XGB/联合现金 QP，2025 前拟合后冻结 | `config/holdout_evaluation_v38.yaml` | `python scripts/evaluate_reserved_period_v38.py` → `python scripts/analyze_reserved_period_v38.py` → `python scripts/publish_reserved_period_v38.py` |
| 输入/输出校准与持仓风险：高斯、条件残差、训练白化、OOF 收益曲线、PCA 风险预算；原 138 组 + 诊断驱动的 42 组量纲对照 + 37 组共同风险修复 | `config/advanced_pipeline_v37.yaml`、`config/advanced_return_units_v37.yaml`、`config/advanced_common_risk_v37.yaml` | `python scripts/research_advanced_platform_v37.py` |
| 模型混合：4 个单模型、6 种配方、训练期 OOF 权重、80 组回放 | `config/model_ensemble_v36.yaml` | `python scripts/research_ensemble_platform_v36.py` |
| 最新全链审核：输入血缘、purge、18 组连续账户、脆弱性与准入门 | `config/framework_review_v35.yaml` | `python scripts/research_review_platform_v35.py` |
| 五组切分、purge、模型/市场头对照、连续回放与报告 | `config/final_multifold_v32.yaml` | `python scripts/research_final_multifold.py` |
| 93 列因子、预处理、模型与持仓对照 | `config/feature_platform_v28.yaml` | `python scripts/run_platform_research.py --phase all` |
| 261 列原始因子库、公式审计与训练期筛选 | `config/rich_factor_library_v29.yaml` | `python scripts/run_factor_library.py --phase all` |
| 61/93/261/220 列的匹配比较 | `config/rich_factor_study_v30.yaml` | `python scripts/run_rich_factor_research.py` |
| 最新持仓/执行研究：联合现金 QP、冲击、150 组对照 | `config/portfolio_execution_v34.yaml` | `python scripts/research_portfolio_platform_v34.py` |
| 市场仓位校准、平滑与纯模型分数倾斜（90 组） | `config/market_allocation_v33.yaml` + `config/market_allocation_v33_controls.yaml` | 下方 v33 分步命令 |
| 模型容量、因子分支与换手归因 | `config/model_attribution_v31.yaml` | 下方分步命令 |

```bash
python scripts/fit_model_attribution.py --phase all --workers 3
python scripts/run_model_attribution.py --workers 12
python scripts/analyze_model_attribution.py
python scripts/publish_model_attribution.py
```

v31 的信号与拟合诊断位于 `scripts/diagnose_model_attribution.py`，实际树容量位于 `scripts/inspect_model_attribution_trees.py`。上述命令不提供留出期自动评估选项。

冻结结果通过模型、输入、源码和账本的散列登记；更改数据或设置应建立新版本，避免覆盖既有归档。v32 按 fit → post-fit → 回放 → 因子诊断 → 账本检查 → 报告顺序执行，避免同一分数文件出现并行写入。中文图可用 `python scripts/publish_final_multifold.py --font /path/to/NotoSansCJKsc-Regular.otf` 生成。

## 本地数据布局

```text
data/
├── a_share_full/                              # 公开源下载原档与参考记录
└── processed/
    ├── a_share_repaired_research_v24/         # 修订日频数据与分钟覆盖层
    ├── a_share_seasoned_inputs_repaired_v24/  # 合格截面、预处理和标签键
    ├── a_share_factor_library_v29/            # 261 列原始因子
    ├── a_share_rich_factor_study_v30/         # 因子池配对研究
    ├── a_share_model_attribution_v31/         # 参数、分支与持仓归因
    └── a_share_final_multifold_v32/           # 五组拟合、95 回放、连续账户和审计
```

分钟数据的不可变基档与修订层通过 `quant_research.repaired_data.read_five_minute` 读取。因子库原值读取示例：

```python
from quant_research.factor_pool_selection import read_pool_year

x = read_pool_year(
    "data/processed/a_share_factor_library_v29",
    2019,
    ["cci_28d", "risk_adjusted_momentum_60d"],
)
```

## 更新公开代码副本

从具备完整本地资料的项目导出到独立空目录：

```bash
python scripts/export_public_project.py --destination /tmp/a-share-code-export
```

导出器只遍历代码、配置和文档的明确目录，将报告引用的展示图表复制至文档目录；不会遍历或复制整个数据目录。仍应在提交前检查暂存文件，确认没有本地数据、模型和凭据。

市场头/股票配权专项（沿用五组股票模型，不打开 2025/2026）：

```bash
python scripts/research_market_allocation.py
python scripts/research_market_recent_control.py
python scripts/analyze_market_allocation.py
python scripts/publish_market_allocation.py --font /path/to/NotoSansCJKsc-Regular.otf
```

原基准与候选分开登记；OOF 校准的 Sharpe 改善伴随现金增加和 CAGR 下降，不自动替换原策略。

联合持仓优化与执行研究（v34）沿用已经冻结的股票模型：先构建截至信号日的风险/成交额缓存，再回放 120 组主情景、30 组收益向量消融，最后审计并更新唯一报告。QP 使用 OSQP 1.0.5，版本已加入依赖和研究锁文件。

`quant_research.multiwindow_execution.MultiWindowReplay` 是单独测试的多窗口事件接口：显式子单、跨柱现金、累计最低佣金和限价约束。v34 的全历史主矩阵仍使用单个 14:50–14:55 窗口，不把接口测试写成完成了全历史多窗口回放。

v35 按“底表/训练输入审核 → 登记方案与源码 → 连续回放 → 独立对账与诊断 → 自动化测试 → 统一报告”执行。五个年度模型按信号日衔接，账户跨年不重置，18 组方案全部保留；收益门槛与最好十日诊断不改变实际账本。已有缓存必须匹配哈希；修改登记方案须建立新版本目录。

审核使用 `PASS / FAIL / ASSUMPTION / OPEN`，区分研究与部署范围。硬错误拒绝继续；财报点时性、公司行动经济账本、状态完整性、真实冲击校准及独立未来证据仍保留待补项，不能因测试通过就宣称实盘就绪。`config/research_governance.yaml` 仅为旧版本快照，当前访问边界以 `config/research_access_policy.yaml` 为准。机器审核结果写到本地 `data/processed/a_share_framework_review_v35/review.json`，不另维护第二份研究报告。

v36 在同一 61 列 RankX / 五日相对收益协议下研究股票头混合：固定比例收益混合、排名混合与仅使用训练期滚动样本外预测的非负凸权重。额外补做 2016–2019 年的 Ridge/XGBoost 预测，各外层切分只取已成熟标签。排名仅用于选股顺序；组合优化始终读取收益率单位的混合预测。五组静态账户、连续账户和冲击压力情景均完整报告，不按外层测试表现挑选年度权重，也不改变市场头或解封 2025/2026。

v37 使用显式 `allocation_bundle` 接口接入带校验码的统计风险与逐策略配置；未提供该接口时沿用原分配器。PCA 风险仅使用过去 120 日、按月末更新；波动预算通过可行线投影实现，无法满足时标记，不声称为精确约束优化或实际风险保证。研究诊断发现收益量纲的二次缩放和共同协方差低估，保留原 138 组，分别另存 42 组、37 组匹配对照；追加由历史诊断触发，不宣称独立验证或最初全部预注册。费用与成交账本共用，2025/2026 封存。已冻结结果应使用对应源码提交复现；新源码/设置另建实验版本，旧归档不覆盖。

v38 登记用户对固定预留期评价的明确授权。历史研究默认边界仍拒绝 2025/2026；新入口须显式传入范围受限的 `evaluation_authorization` 和对应费用配置，不解锁留出标签拟合或选型。61 因子、RankX、XGB、原市场头与联合现金 QP 保持一致，只用 2025 前成熟数据各拟合一次，2026 不重训。新增退市公告归档，原时间点费率延续至实际评价末日；数据和逐笔账本留在本地。模型预测窗口收益率，尾盘执行后按正式收盘估值，每日收益由净资产变化计算，两个针对尾盘记账的测试防止漏算入场当晚及调仓后新仓的盈亏。评价结果不再是未查看样本，且旧项目历史查看的事实仍保留。

用户随后澄清投资要求：低换手须在保持股票投资预算的条件下实现。v38 的自由现金 QP 允许大幅择时留现金，与此不一致，因此仅作为现金版本的固定评价记录，不视作目标策略的最终验收。修订要求已写入当前研究清单和报告：总股票预算独立固定，市场头不再主导该预算；交易限制导致暂时投资不足须单独记录。预算优先版已在 2010–2024 完成历史机械验证；v41 进一步把组合目标与当日过期委托分离，保留有效买入缺口至对应袖下次刷新。完整设置和结果见唯一报告第 8.6–8.7 节，不重新评价 2025/2026，也不把仓位修复等同于收益改善。

当前研究候选的入口由 `config/current_research.yaml` 的 `active_research_entry` / `active_research_protocol` 指定；原顶层 v32 字段仅保留冻结基准，不能混作新候选。预算优先不会取消成交约束：99% 是目标，实际逐日 5% 参与率、可用现金、涨跌停和 T+1 仍限制成交。

```bash
python scripts/research_persistent_targets_v41.py
python scripts/analyze_persistent_targets_v41.py
python scripts/publish_persistent_targets_v41.py
```

该入口需要已有本地冻结模型分数、OOF 证据和历史行情；公开仓库不附这些数据。v39 48 组应使用源码提交 `8c61ffc44cc6920449c5fa9e562ef34921b7baae`，v40 12 组使用 `d083a29c33ec75dac2df93247e29b9492695b880` 复现；v41 为后续 12 组机械修复，保留所有旧结果。更改冻结源码后必须另建实验目录，不覆盖旧计划。持续补单可能推迟实际买入，账户收益始终以实际交易和每日净值计算，不直接套用固定窗口标签。

执行条件诊断 v42 单独运行：

```bash
python scripts/research_execution_counterfactual_v42.py
python scripts/analyze_execution_counterfactual_v42.py
python scripts/publish_execution_counterfactual_v42.py
```

仅用冻结的 2010–2024 研究资料、五组切分和连续账户，比较取消数量限制、理想可成交加原冲击、理想可成交仅扣税费。诊断执行器只在该入口进程中安装，主策略入口和 v41 规划算法保持不变；不增加借款或可卖库存，不放大真实成交量计算冲击。缺少有效尾盘成交价时，理想档使用已知下单参考价并在独立账本标记，不将这种假设当成真实成交。原 12 个严格对照直接复用。代码复现以该轮源码提交和冻结计划为准，不覆盖旧实验；详见唯一报告第 8.8 节。

多空诊断 v43 使用冻结股票分数，单独的有符号股数/借券负债账本和同构排名单多对照；不改动当前单多运行入口。72组覆盖零/8%/12%借券费敏感性、历史ADV流动性券池代理和120%现金保证金/成交压力。不存在历史真实可借库存，因此这些是有条件研究，不宣称实盘可实现。卖空所得锁定，不用于购买股票；借券费按自然日计提，除权同步调整负债与未成交目标，退市不自动清除空头负债。

```bash
python scripts/research_long_short_v43.py
python scripts/analyze_long_short_v43.py
python scripts/audit_long_short_prices_v43.py
python scripts/audit_long_short_lineage_v43.py
python scripts/publish_long_short_v43.py
```

相同训练边界和purge仅复用已冻结预测；2025/2026不再评价。预检失败与其过期进程产物另存并排除，正式结果在本地 `a_share_long_short_v43_final`；唯一报告第8.9节展示全部条件与结果。

已有v43冻结计划时，可用 `python scripts/resume_long_short_v43.py` 调整独立账户的CPU并行调度并复用通过哈希核验的已完成缓存；金融设置、策略源码和账户运算不变，额外调度源码及并行度写入本地清单。连续账户另用 `python scripts/audit_long_short_prices_v43.py` 核验基础成交价与日线价格范围，检查不参与事后选股。
