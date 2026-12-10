# A 股指数研究

[![Python 3.12](https://img.shields.io/badge/Python-3.12-306998)](#开发环境)
[![指数看板](https://img.shields.io/badge/指数研究-交互看板-096652)](https://yuhaoyan04.github.io/ai-quant-research/)

**保留旧信号再优化。** 四组固定对照中，仅风险尺度校准使主动Sharpe从0.9573升至0.9977，净超额略降；增量区间仍跨零。全部结果与1,028次主动调仓的独立审计保留，最终测试继续封存。[公式、结果及复核](OLDSIGNAL_REFINEMENT.md)

**新旧持仓归因。** 旧策略已使用因子风险优化。冻结订单重放显示，本轮主要变化是选股输入与主动持仓风格；新信号造成的毛收益下降超过费用节省。最新候选没有替换旧策略。[同窗结果、实际持股和更正说明](HOLDINGS_COMPARISON.md)

**最新股票优选对照。** 动量、趋势稳定性和截面组合各比较全体配权与行业优选。三个子集均未改善扣费主动Sharpe；保留全部六组和与旧候选的累计比较。报告讲清楚股票暴露、因子协方差、残差风险和主动权重的关系。[方法、结果与独立复核](STOCK_SELECTION_RESEARCH.md)

**最新收益预测与配权研究。** 七个主动候选完整报告，包含成熟标签校准、新风险重估、全账户现金与精确冲击优化。工程缓冲减少了执行约束偏离，但主动Sharpe尚未超过旧控制0.976。[本轮证据与结论](ALPHA_ALLOCATION_RESEARCH.md)

**最新固定复权回放。** 2006–2024 年复权序列已定稿。同窗中证1000年化全收益TE为0.135306%，最大63日滚动TE为0.363059%。五个固定周频价量候选中，融合加风险成本优化的开发期主动Sharpe为0.9759，几何年化净超额为0.7653%；成交后存在部分约束违约。[最新结果与实验口径](ADJUSTED_RESEARCH.md)

一个项目覆盖历史指数复现、独立指数编制和指数增强。先复现可核验的被动基线，再比较信号、风险模型、配权、执行和成本。

中证1000在 2014-10-31 至 2026-11-25 的 2,933 个日收益上，仅用日期一致的新增证据，年化 TE 降至 **0.1471%**，63 日峰值 **0.5103%**；另含两处退出日期的规则推断后为 **0.1326%、0.3631%**。本轮统一 v60 原生 X/Y、风险、流动性和基准，**2020–2024 条件研究数据已封板**，八种冻结配置均通过持仓数据核验。重训后八个方案的三年主动 Sharpe 最高 **1.826**，开发验收 **0/8**；最终测试仍封存。旧版 2.288 已归档，不能替代当前数据的结果。正式历史交易准入继续单独验收。

**研究行情已封板。** 2006-01-04 至 2026-11-25 共 16,424,251 条证券日记录。逐日保存估值、除权参考价和成交资格。000616 的争议日沿用 20.31 元估值、成交容量置零；特殊公司行动统一使用参考价收益代理。2025–2026 年仅完成隔离行情质检，最终策略测试继续封存。[规则、用例与验收](FULL_HISTORY_DATA.md)

**面试展示路径。** 先看报告的指数误差修复，再在看板切换 2024 年和不同费率，最后用公开验证命令复跑合成账户。技术选型表可追到风险对照、成交假设和逐周回执实现。

**表 1｜项目入口。** 研究报告包含指数复现、执行成本和合成验证。

| 模块 | 入口 |
| --- | --- |
| 统一研究报告 | [PROJECT.md](PROJECT.md) |
| 最新：全历史数据修复与封板检查 | [两列颠倒、配股公告、全量重建与未解决项](FULL_HISTORY_DATA.md) |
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
| 周频指增 | [规则与结果](PROJECT.md#3-从股票打分到周频目标) · [冻结规格](replication/src/index_build/weekly_enhancement.py) · [历史策略清单](STRATEGY_CATALOG.md) |

![同版开发净值、相对收益和模型对照](enhancement/figures/native_development.png)

**图 1｜同版数据的开发回放。** 依次为官方／被动／所选策略净值、主动相对净值和八个模型的跨窗口 Sharpe。最高点仅作诊断；八个方案全部未通过完整开发门槛，不包含最终测试收益。

## 开发环境

从仓库根目录进入 Index。两个模块共用 Python 3.12、依赖锁和虚拟环境。

~~~bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
SETUPTOOLS_USE_DISTUTILS=local .venv/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv/bin/python verify_public.py --output /tmp/index-public-verification
~~~

复现指南中的相对数据和配置路径以 Index/replication 为运行目录。增强脚本可从 Index 调用，输出路径及输入说明见[统一报告](PROJECT.md)。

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
| 当前同版 X/Y、风险、流动性、模型和目标 | Index/enhancement/data/csi1000-clean-inputs-20261208-v1；从 v60 重建，详见 [复现入口](DATA_RELEASE.md#6-复现与公开检查) |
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
