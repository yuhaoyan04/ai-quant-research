# A 股指数研究

[![Python 3.12](https://img.shields.io/badge/Python-3.12-306998)](#开发环境)
[![指数看板](https://img.shields.io/badge/指数研究-交互看板-096652)](https://yuhaoyan04.github.io/ai-quant-research/)

一个项目覆盖历史指数复现、独立指数编制和周频指数增强。按历史身份、公司行动、有效成分和权重建立基准，再研究选股、因子风险、约束优化和真实交易成本。

**定版结果。** 中证1000在2014–2024年全收益年化TE为0.135306%，最高63日滚动TE为0.363059%；早期两处事件仍含规则推断。增强采用10亿元、历史费用、价差、冲击和容量限制，2020–2024旧三因子约束基线主动Sharpe为0.9573，净年化超额+0.7021%。仅风险尺度校准的IR为0.9977，增量区间跨零。

**本轮：共同风险对照与整向量共识，未刷新纪录。** 四个共同风险单源控制、两个coherent挑战均未超过上轮mean20完整2020–2024主动IR **2.166590**。共同风险保幅度20为2.042984，coherent20/60为1.989265/1.898376、净年化超额+1.3284%/+1.2885%；两块长全部配对Holm36均未通过。保留旧候选，不把最高方法控制点自动晋升。[全部对照、风险与36/82项统计](COHERENT_RESEARCH.md)

固定alpha的保幅度20从原κ的1.968970到共同κ的2.042984，再以同Σ平均alpha得到2.166590；这条开发路径揭示风险混淆，不能将IR非线性点差换算成普适因果占比。共同窗单源2.116529反高于mean2.056174，融合并非稳定胜单源。coherent只改整向量情景惩罚，较box温和但仍逊mean；它不是统计置信集、手续费或动态挑历史赢家。

新两组coherent长252日实际TE均0/961窗超过0.8%，短20日仍105/133窗超线；共同风险融合立方长窗还49/52窗超线。2024-10-08新增成交后预测TE0.800337%/0.819812%两次异常完整保留。累计41×两窗82项对被动检验全期14个通过、共同窗仅共同风险保幅度20通过，不替代增量检验，也不开放最终测试。

**上轮：固定等权与逐股box共识。** 两种同源HGB打分固定50/50平均，并统一同HL下较高k的共同协方差。mean20/60完整2020–2024主动IR为 **2.166590/2.047263**，mean20净年化超额+1.4125%、实际TE0.6129%；共同窗mean20为2.056174。账户总收益Sharpe仅0.270836、年总波动24.6481%、总回撤43.5333%，不把主动IR当作总Sharpe。box20/60 IR1.853979/1.744350，四新均完整保留。[方法、全部对照和风险](CONSENSUS_RESEARCH.md) · [完整流程](PROJECT.md)

对两个同HL源父账户，全期IR/净Holm28均为1，不能称稳定胜父。相同μ/Σ/预算下，box比mean全期相对mean净值比几何年化退步约0.2825%/0.2728%，两块长均检出负效应：该轮不采纳此区间构造，不表示稳健优化普遍无效。累计35候选×两窗70项对被动净超额中，全期四新p均0.034983、共同窗无通过；主要20日与敏感性60日不挑有利结果。

四新252日实际TE均0/961窗超过0.8%，短20日仍有超线；box20在2024-10-08还保留一次成交后预测TE0.842551%的异常，不能宣布全部风险通过。原fast最高全期IR1.968970和更早slow/形状/旧基线仍为父证据。[上轮快速反馈](FAST_RISK_RESEARCH.md)

**研究边界。** 权重部分为后来披露、特殊权益采用参考价代理；日频容量和比例份额不等于真实开盘实股成交。2020–2024已反复用于开发，2025–2026最终策略测试继续封存。早期旧版三年Sharpe2.288已归档，不能作为当前数据版本的结果。

**面试展示路径。** 先讲指数误差修复，再讲分数、风险和费用如何共同决定主动持仓，最后展示未奏效的模型与独立审计。结论与适用边界一并保留，不只展示最高Sharpe。

**表 1｜项目入口。** 研究报告包含指数复现、执行成本和合成验证。

| 模块 | 入口 |
| --- | --- |
| 统一研究报告 | [PROJECT.md](PROJECT.md) |
| 本轮：共同风险与整向量共识 | [六新对照、否证结果及36/82项统计](COHERENT_RESEARCH.md) |
| 上轮：等权与box共识 | [共同协方差、负机制反例及28/70项统计](CONSENSUS_RESEARCH.md) |
| 上轮：快速风险反馈 | [daily标签、HL20/60、完整对照与统计敏感性](FAST_RISK_RESEARCH.md) |
| 上轮：成熟风险校准 | [固定alpha、专属尺度、参考簿与实际风险](SHAPE_RISK_RESEARCH.md) |
| 上轮：分数幅度与尾部 | [保留幅度、固定立方、实际持仓和统计边界](ALPHA_SHAPE_RESEARCH.md) |
| 上轮：定版价量监督选股 | [18特征、成熟标签、四年滚动及全部负结果](SUPERVISED_RESEARCH.md) |
| 全历史数据修复与封板检查 | [两列颠倒、配股公告、全量重建与未解决项](FULL_HISTORY_DATA.md) |
| 上轮：同版数据封板与八个开发方案 | [数据修复、逐步算法与当前验收](DATA_RELEASE.md) |
| 旧版：开盘标签、数据质量与配权迭代 | [23 个新增候选、累计 36 个验收与测试门禁](DEVELOPMENT_RESEARCH.md) |
| 上轮：分数融合与稳定性验收 | [八个候选、滚动结果与未封板原因](STABILITY_RESEARCH.md) |
| 上轮：早期换样补证、平滑与因果风险校准 | [设置、七个候选、反证与复跑命令](TARGETED_RESEARCH.md) |
| 第一轮：官方更正与成本配权 | [原始对照和执行细节](RETROSPECTIVE_RESEARCH.md) |
| 技术选型和替代方案 | [TECHNICAL_DESIGN.md](TECHNICAL_DESIGN.md) |
| 时点、样本切分与实盘前准入 | [验证合同](VALIDATION.md) |
| 为什么是 0/145、如何补证 | [数据准入说明与来源核查](DATA_ADMISSION.md) |
| 交互证据看板 | [在线展示](https://yuhaoyan04.github.io/ai-quant-research/) · [源码与数据构建](dashboard/) |
| 指数复现、规则和自编股票池 | [开发指南](replication/GUIDE.md) · [详细报告](replication/REPORT.md) |
| 保留候选构建：hgb_mean_fast20 | [原共识执行入口](enhancement/scripts/study_consensus_portfolios.py) · [mean/box优化器](enhancement/scripts/consensus_impact_optimizer.py) · [冻结协议](enhancement/analysis/csi1000-consensus-portfolios-20261211-v1/protocol.json) |
| 本轮受控实验：六新均未入选 | [研究执行入口](enhancement/scripts/study_coherent_portfolios.py) · [整向量优化器](enhancement/scripts/coherent_impact_optimizer.py) · [本轮协议](enhancement/analysis/csi1000-coherent-portfolios-20261211-v1/protocol.json) |
| 历史周频规格 | [旧weekly_enhancement规格](replication/src/index_build/weekly_enhancement.py) · [历史策略清单](STRATEGY_CATALOG.md) |

![固定alpha更改风险倍率再固定协方差平均的对照路径](enhancement/analysis/csi1000-coherent-comparisons-20261211-v1/coherent_attribution.png)

**本轮图1｜四面板完整2020–2024路径。** A为保幅度、B为融合立方，各列HL20/60。原alpha/ownκ→原alpha/commonκ→meanalpha/commonκ，纵轴为相对同执行被动净值比减1的百分比；先只改κ，再同时改变alpha方向和幅度，不能当作纯分散收益。

![整向量与冻结mean和box的扣费相对净值](enhancement/analysis/csi1000-coherent-comparisons-20261211-v1/coherent_wealth.png)

**本轮图2｜完整2020–2024扣费相对净值。** 左HL20、右HL60，三条路径为mean/box/coherent；纵轴为相对被动净值比减1的百分比，不是IR。六新没有刷新原mean2.167的开发纪录，结果不随年度表格截短。

![整向量与冻结对照的252日实际TE](enhancement/analysis/csi1000-coherent-comparisons-20261211-v1/coherent_risk.png)

**本轮图3｜滚动252交易日实际净主动TE。** 左HL20、右HL60，同组mean/box/coherent。0.8%红线仅作研究参考，短窗和成交后预测超线另披露；长窗通过不等于所有风险通过。

![同HL下原信号源、等权和box的扣费相对净值](enhancement/analysis/csi1000-consensus-comparisons-20261211-v1/consensus_wealth.png)

**上轮共识图 1｜完整2020–2024相对同执行被动净值。** 左HL20、右HL60；灰/棕是两个原源父账户，蓝为mean，紫为box，纵轴是净值比减1的百分比。图不随年度表格截短，负结果和父源全部保留。

![共识和box的252日滚动实际主动TE](enhancement/analysis/csi1000-consensus-comparisons-20261211-v1/consensus_risk.png)

**上轮共识图 2｜同组账户252交易日滚动实际净主动TE。** 红线0.8%仅作研究参考，短20日与成交后预测超线另行披露，长窗通过不等于所有风险通过。

![固定两种提升树信号slow与fast扣费相对净值](enhancement/analysis/csi1000-fast-risk-figures-20261211-v2/fast_risk_wealth.png)

**上轮图 1｜两面板完整2020–2024扣费相对净值。** 左为保幅度、右为融合立方；灰线是slow父账户，蓝/棕为固定HL20/60。纵轴为相对同执行被动净值比减1的百分比；alpha、周频及执行规则相同，未包含2025–2026。

![两种固定信号的252日滚动实际TE](enhancement/analysis/csi1000-fast-risk-figures-20261211-v2/fast_risk_paths.png)

**上轮图 2｜两面板252交易日滚动实际主动TE。** 0.8%虚线只作预测研究预算对照；保幅度两组下降，融合立方末段仍超线。完整短窗、年度与两种块长结果见[最新报告](FAST_RISK_RESEARCH.md)。

## 开发环境

从仓库根目录进入 Index。两个模块共用 Python 3.12、依赖锁和虚拟环境。

~~~bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
SETUPTOOLS_USE_DISTUTILS=local .venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python verify_public.py --output /tmp/index-public-verification
~~~

复现指南中的相对数据和配置路径以 Index/replication 为运行目录。增强脚本可从 Index 调用，输出路径及输入说明见[统一报告](PROJECT.md)。 本轮完整公开验收入口为 `Index/.venv/bin/python Index/enhancement/scripts/check_coherent_research.py`（从仓库根目录并按报告设置PYTHONPATH）。完整账户重跑需私有数据，先用 `prepare_coherent_run.py --output <fresh-dir>` 准备新目录，已有目录拒绝覆盖；[完整命令及范围](COHERENT_RESEARCH.md#11-当前代码与公开复核)。

已提供[公开验证 CI 模板](ci/)，当前 OAuth 凭据缺少工作流写权限，尚未启用远端 Index 工作流；本地与干净代码副本的公开检查均已通过。

从 Index 目录运行 `python -m http.server 8765 --bind 127.0.0.1 --directory dashboard`，打开本地 `http://127.0.0.1:8765` 即可切换 63／126 日滚动窗口、历史区间、费用和指数。看板使用公开汇总数据，可离线运行。

## 本地研究输入

报告中的“本地路径”指完整回放需要的归档数据或产物。公开仓库提供代码、配置、报告、汇总指标和图。完整历史回放另需以下数据与使用权限。

**表 2｜真实历史回放依赖的原始输入。** 路径相对工作区根目录，完整数据需本地准备。

| 输入 | 从工作区根目录定位 |
| --- | --- |
| 历史指数收益、月末篮子、交易日历 | Index/enhancement/data/baseline 和 Index/enhancement/data/inception |
| 全历史研究行情定稿 | Index/enhancement/data/retrospective-price-panel-20261209-v1；逐年 Parquet 与 SHA-256。开发期读取入口见 [全历史行情报告](FULL_HISTORY_DATA.md) |
| 全历史原生矩阵核验依赖 | A-Share/data/processed/a_share_end_to_end_v60/inputs；仅审计原版本，不用于本轮训练 |
| 旧版同版 X/Y、风险、流动性、模型和目标 | Index/enhancement/data/csi1000-clean-inputs-20261208-v1；从 v60 重建，保留 [历史复现入口](DATA_RELEASE.md#6-复现与公开检查) |
| 定版价量特征、标签及年度模型 | Index/enhancement/data/final-quote-supervised-features-20261210-v1 与 csi1000-final-quote-models-20261210-v1；只含2016–2024开发输入 |
| 本轮固定形状分数、raw风险及快速尺度 | Index/enhancement/data/csi1000-alpha-shapes-20261211-v1、fresh-adjusted-risk-20261210-v5、csi1000-fast-shape-risk-scales-20261211-v1；完整路径及公开检查见 [快速风险报告](FAST_RISK_RESEARCH.md) |
| 旧版因子风险和个股特异方差 | Index/enhancement/data/risk |
| 其他宽基篮子、事件、股本 | Index/replication/data |
| A 股原始行情与点时因子 | A-Share/data/processed 下的对应版本 |
| 旧版冻结五日预测，仅作历史迁移对照 | A-Share/data/processed/a_share_framework_transfer_scores_repaired_v24 |

展示的业绩来自历史回放。历史分块和时点审计可分别用 `audit_weekly_evidence.py` 与 `audit_signal_clock.py` 生成，两者需要已查阅区间的本地数据。公开验证命令会复跑合成账户与看板，并写出环境和摘要清单。

## 事后复现与条件指增

使用正确参考日的历史权重继续研究，输出始终标记为条件结果。信号和风险仍限制为决策前信息，不将未来权重直接回填过去，不修改正式准入台账。四个候选共用周频日历、10 亿元资金、历史费用和市场冲击假设。

~~~bash
.venv/bin/python enhancement/scripts/study_retrospective_index.py \
  --output enhancement/data/my-retrospective-index
.venv/bin/python enhancement/scripts/study_retrospective_enhancement.py \
  --baseline enhancement/data/my-retrospective-index \
  --output enhancement/data/my-retrospective-enhancement
~~~

输出目录必须不存在，避免覆盖旧实验。完整步骤、数据依赖和当前结果见[本轮报告](RETROSPECTIVE_RESEARCH.md)。下面的严格历史委托入口继续保留时点门禁。

## 真实数据回放

从 Index 目录执行。当前归档会在准入阶段返回退出码 2。通过后可使用同一份冻结目标分别运行主规格和成本约束候选。

~~~bash
index_ledger=enhancement/analysis/csi1000-readiness-repair-v2/readiness_calendar.csv
index_targets=enhancement/analysis/csi1000-weekly-v1-targets
index_receipts=enhancement/data/weekly_receipts/receipts.csv
index_receipt_files=enhancement/data/weekly_receipts/source
.venv/bin/index-audit --ledger "$index_ledger" --require-ready &&
.venv/bin/python enhancement/scripts/study_frozen_scores.py --weekly-only \
  --readiness-ledger "$index_ledger" --weekly-receipts "$index_receipts" \
  --receipt-files "$index_receipt_files" --output "$index_targets" &&
.venv/bin/python enhancement/scripts/study_index_execution.py --research-2024 --cost-components \
  --readiness-ledger "$index_ledger" --weekly-receipts "$index_receipts" \
  --receipt-files "$index_receipt_files" --study "$index_targets" \
  --output enhancement/analysis/csi1000-weekly-v1-execution &&
.venv/bin/python enhancement/scripts/study_index_execution.py --research-2024 --cost-components \
  --compare-cost-aware --readiness-ledger "$index_ledger" --weekly-receipts "$index_receipts" \
  --receipt-files "$index_receipt_files" --study "$index_targets" \
  --output enhancement/analysis/csi1000-weekly-cost-aware-comparison
~~~

### 开盘集合竞价容量对照

复用已验收的周频目标。竞价输入为 Parquet，字段为 ISO 日期字符串 `trade_date`、稳定证券 ID `security_id`、已匹配开盘集合竞价股数 `auction_volume_shares`，每个证券日一行。只使用开盘集合竞价成交，首个五分钟连续竞价量不能填入该字段。行情发布清单旁边为对应的 `history.parquet`，读取时校验清单里的 SHA-256。周频回执的截止时间须早于 09:15。

~~~bash
.venv/bin/python enhancement/scripts/study_index_execution.py --research-2024 --cost-components \
  --readiness-ledger "$index_ledger" --weekly-receipts "$index_receipts" \
  --receipt-files "$index_receipt_files" --study "$index_targets" \
  --audited-release ../A-Share/data/processed/a_share_audited_research_v60/release.json \
  --opening-auction /data/opening_auction.parquet --auction-source "$index_auction_source" \
  --output enhancement/analysis/csi1000-opening-auction-history
~~~

按 1 亿与 10 亿元分别输出 `daily.csv`、`metrics.csv`。输入摘要、容量和现金假设记录在 `auction_inputs.json`。当前验收会在读取历史行情前退出。公开复跑的合成测试见 `verify_public.py`。

### 实物股数回放

新入口复用同仓库 A-Share 的整数股、分项费率与权益模块。它比较同一调仓日的被动账户、原双尾和容量双尾，初始资金均为 10 亿元。旧比例复权账本保留作已归档对照。

~~~bash
PYTHONPATH="../A-Share/src${PYTHONPATH:+:$PYTHONPATH}" \
  .venv/bin/python enhancement/scripts/study_physical_weekly.py \
  --readiness-ledger "$index_ledger" --weekly-receipts "$index_receipts" \
  --receipt-files "$index_receipt_files" --study "$index_targets" \
  --physical-inputs /data/approved-physical-inputs \
  --output enhancement/analysis/csi1000-physical-weekly-history
~~~

正式输入目录带 `manifest.json`，其中 `scope` 为 `admitted_2020_2024`、`holdout_accessed` 为 false，`sha256` 按下表文件名去掉扩展名保存摘要。证券键用稳定 ID，日期列为 ISO 字符串，额度为元、成交量为股。交易状态应从可留档的上游证据生成。

| 输入 | 字段及来源 |
| --- | --- |
| `marks.parquet` | `trade_date, security_id, open, close, resolved`。逐证券日原价；无行情时仅在有明确处置或停牌估值证据时标记为已核验 |
| `preopen.parquet` | `trade_date, security_id, instrument_id, reference, lower_limit, upper_limit, is_st, halted, prior_adv, prior_volatility, prior_auction_shares, known_at`。用提交前已知有效价格、交易状态和滞后流动性；时间带时区 |
| `auction.parquet` | `trade_date, security_id, instrument_id, auction_price, auction_volume_shares`。撮合价与原价开盘交叉验证；零成交用有证据的零股记录，缺记录保留缺口 |
| `distributions.parquet` | A-Share `Distribution` 的字段及 `known_at`。使用现金条款、股数比例、登记、除权、到账和可卖日期 |
| `rights.parquet` | A-Share `RightsIssue` 的字段及 `known_at`。使用实际认购比例、价格、缴款及上市日期 |

逐日输出原价净值、隔夜和日内损益、现金与应收，并保留订单、实际填单及权益记录。历史入口检查调样归档、每周回执及输入摘要；当前归档先在调样证据处退出。

从本地有下载摘要的逐笔档案构建抽样数据，可复核撮合量和开盘价格。抽样成果保留本地，代码库只记录统计及摘要。

~~~bash
.venv/bin/python enhancement/scripts/build_opening_auction.py \
  --tape-dir ../A-Share/data/a_share_full/trades_history_gap_v1 \
  --daily ../A-Share/data/processed/a_share_audited_research_v60/history.parquet \
  --dates 2020-07-06 2020-07-21 2020-11-09 2020-12-09 2022-07-20 \
  --output enhancement/data/opening-auction-level2-v1
~~~

补充研究日期可用 `download_opening_tapes.py --dates 2023-01-03 2024-01-02 2024-12-30 --output enhancement/data/level2-auction-extra-source-v1` 获取固定版本原始逐笔文件。将新目录传给同一抽取脚本，再用 `audit_physical_coverage.py` 汇总覆盖、开盘容量与尚缺的权重证据。

### 修复月末归档准入

先恢复公开修复记录对应的官方更新公告和附件，下载后逐项核对摘要。原始数据存入新目录。

~~~bash
.venv/bin/python enhancement/scripts/fetch_review_amendments.py \
  --evidence enhancement/analysis/csi1000-readiness-repair-v2/supersession_audit.json \
  --output replication/data/official-csi-announcements-20261207
~~~

从长期归档和中证指数公告重新核对成分路径，将修复结果输出到新目录。

~~~bash
.venv/bin/python enhancement/scripts/repair_csi1000_readiness.py \
  --review-amendments replication/data/official-csi-announcements-20261207 \
  --output enhancement/data/csi1000-monthly-readiness-v2
~~~

若已取得有可用时点记录的历史文件，为同一命令加 `--monthly-receipts /data/reviewed-monthly-receipts`。输出包含可用于回放门禁的 `readiness_calendar.csv`、官方调样证据和逐期缺口。严格周频入口还会核对每周模型实际使用的篮子和权重。 [月度回执格式](VALIDATION.md#月末档案回执)

拿到官方次日开盘原件后，使用 `--official-deliveries /data/reviewed-csi-deliveries` 重新生成台账。原件通过检查后，归档输出包含带摘要的 `verified_native_opening_weights.parquet`。将它与新台账放在同一目录，周频入口会直接绑定已验收的开盘篮子。 [原件目录约定](VALIDATION.md#次日开盘原件)

### 数据封板验收

在 Index 目录执行封板前置检查。当前输入缺口会返回退出码 2，并在新目录保留逐项检查、缺失日期和输入 SHA-256。

~~~bash
.venv/bin/python enhancement/scripts/check_data_seal.py \
  --weekly-receipts "$index_receipts" --receipt-files "$index_receipt_files" \
  --output /tmp/index-data-preflight
~~~

`inputs_ready_for_full_validation` 表示已具备进入逐订单、权益及冻结目标联合校验的前置数据。`data_sealed` 仅在完整验收后才能设为真。当前 [验收结果](enhancement/analysis/csi1000-data-recovery-v2/snapshot/preflight.json) 记录缺失的 232 个周频开盘竞价日期，以及历史篮子和逐周回执的阻塞原因。

### 批量补取竞价数据

`recover_weekly_auctions.py` 按研究交易日历补取缺失的周首开盘，限定 2020–2024 年。每份原始 Parquet 先固定仓库版本，再核对源站 SHA-256、分块范围和最终文件摘要；中断后复用已校验块。抽取结果另绑定解析代码摘要。未知成交类型、缺失成交标识或价格不一致的证券继续保留缺口，不按零成交填补。

~~~bash
.venv/bin/python enhancement/scripts/recover_weekly_auctions.py \
  --coverage enhancement/analysis/csi1000-data-recovery-v2/auction_coverage_pilot.json \
  --output enhancement/data/weekly-auction-recovery-full-v1 \
  --file-workers 8 --range-workers 8
~~~

输出目录可用于断点续传，每次使用同一组输入；每个目录同时只运行一个任务。`progress.json` 区分成功与失败日期。取得文件后仍需逐证券核验，日期齐全不等于数据封板。官方调样更新的原始目录和摘要格式见[修复实例](enhancement/analysis/csi1000-readiness-repair-v2/supersession_audit.json)。

后台补取的本地进度保存在 `enhancement/data/weekly-auction-recovery-full-v1/progress.json`，任务元数据在同目录的 `job.json`。可用 `summarize_auction_recovery.py --recovery ... --existing ... --output 新目录` 为已完成的提取生成不可覆盖的覆盖快照和前置验收。批量入口另支持 `--report-output 新目录 --base-auction-dirs 已有提取目录...`，完成后自动生成同样的检查；证据不足时退出码为 2。
