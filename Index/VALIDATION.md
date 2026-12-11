# 指数研究的验证合同

## 新增v2：仅开发研究，不重开旧验证

后续用户授权继续打磨策略。新增样本记录限2016–2024，行情预热另用2014–2015，账户评估限2020–2024；先登记有限机制对照，再训练/回放，全部候选与失败留档。v2单独使用[协议](enhancement/analysis/csi1000-research-v2-protocol-20261211-v1/registry.json)及[状态](enhancement/config/research-v2-stage.json)，不改旧active pointer和v1消费记录。没有对新候选读取2025–2026收益。

原开发门槛包括IR≥2、正净超额、全期及完整252日TE≤0.8%、成交后外限无标记；年度结果原为描述性统计。第三批前冻结的complete汇总另外要求逐年净超额为正，其`numeric_target_met`是扩展描述性门槛，不能冒称原registry条件。另报相对旧策略的配对增量区间与多重检验。通过开发数值门槛不能升级为独立验证或正式交易准入。已暴露历史不能因“继续迭代”恢复成未见样本。[完整方法与结果](RESEARCH_V2.md)

## v1封板状态：研究归档，收益目标未通过

2026-12-11依用户明确授权，对冻结候选`hgb_mean_fast20`完成唯一一次2025-01-02至2026-11-25历史保留期验证。代码、输入、协议和统计事前锁定并提交GitHub；共459收益日、98决策，接续原持仓和资金。

最终主动IR为0.779755、几何年化净超额+0.624485%、年化TE0.665104%；两个年度净超额为正，收益区间跨零。唯一未通过的预设数值门槛是IR≥2。完整252日TE峰值0.726475%，成交后六类外限均0违约；独立审计通过423,244个逐股决策行与1,836个账户日。

研究结论与版本封板，策略目标未通过，不按此次结果改参数、选另一候选或重复测试。其他候选与A-Share通用访问规则不因此开放。旧`research-stage.json`保留为历史开发快照，不能伪造原增量门槛已通过；最新状态由`active-research-stage.json`指向`final-evaluation-stage.json`。

本次是条件事后研究：部分旧保留期结果曾被查看，篮子部分后来披露；参考价权益、缺源旧仓估值延续与日量容量仍为代理。正式交易准入不提升，不能称全新独立样本或可实盘业绩。

[最终报告](FINAL_EVALUATION.md) · [不可覆盖结论](enhancement/analysis/csi1000-final-evaluation-20261211-v1/seal.json) · [只读公开检查](enhancement/scripts/check_final_evaluation.py)

## 原开发记录与正式交易合同

以下保留历史开发门禁及正式交易要求。下文的“当前”“继续封存”均指当轮记录；不能替代上述2026-12-11最终状态。正式交易证据要求仍然有效，条件研究的解封不代表该项准入。


## 全历史数据门禁

研究行情版本已通过逐分区源数据对照、估值与成交资格检查。研究验收运行 `check_research_quote_release.py --require-release`，按冻结文件摘要校验。逐户实股审计由 `check_full_history_evidence.py --require-global-seal` 单独报告；全部策略测试继续封存。[规则与剩余事项](FULL_HISTORY_DATA.md)

新候选没有自动替换现有条件输入，旧策略指标不能给新数据放行。完整数据门禁、条件研究门禁与最终策略测试门禁分别核对。

本轮固定后复权另用 `verify_causal_adjustment_release.py` 校验公开清单和源码摘要。指数与增强结果分别绑定复权manifest、基准篮子和实验协议。[最新实验](ADJUSTED_RESEARCH.md)

本轮收益预测与配权的公开验收运行 `check_alpha_research.py`，重算成熟标签时点、账本、全部候选统计及匹配控制；完整股票级F/D重建需私有数据。外线约束通过与最终策略收益验收各有对应记录。[研究与假设](ALPHA_ALLOCATION_RESEARCH.md)

## 当前开发门禁

先通过静态输入审计和冻结持仓数据核验，再在同版数据上检查策略开发门槛。2020–2024 条件研究数据已通过；八个重训方案的三年主动 Sharpe 最高 1.826，开发验收 **0/8**。旧 36 个方案保留归档，累计 44 个参与探索比较，旧版较高点估计不能给新版放行。[当前数据与结果](DATA_RELEASE.md) · [机器状态](enhancement/config/research-stage.json)

顺序为数据验收→冻结开发目标→同版开发七项通过→冻结最终候选及验证协议→按访问规则验证→判断研究封板。`check_clean_evidence.py --require-final-ready` 当前返回退出码 2：数据和持仓已通过，策略未通过。2025–2026 收益未开放；此前曾被查看的历史不能重新称为纯净独立测试。

当前数据检查覆盖原生 X 的截面、跨年 Y、拟合成熟日、F/D 的因果日期、资金和遗留持仓。保留所有缺失、失败输出和原始待核验连接；正式交易还需要历史可得篮子、实股权益与真实成交证据。检查通过不等于消除所有未知样本偏差。

## 当前结果可以支持什么

| 证据 | 可支持的结论 | 待验证条件 |
| --- | --- | --- |
| 官方全收益事后复现 | 日期口径正确时，后来披露的历史篮子也可用于复现；按误差和成分重合度验收 | 来源、参考日、生效日及公司行动须核对。下单前可得性另属于交易准入条件 |
| 基于事后篮子的条件指增 | 固定篮子假设下，比较滞后信号、风险、配权与成本 | 信号仍不得前视；事后篮子及执行近似须披露，不能声称可交易历史业绩 |
| 2022–2024 年历史研究回放 | 固定样本里的信号、成本、风险和调仓对照 | 反复查看这段数据后选出的高 IR 需要新样本验证 |
| CSI1000 周频双尾 v1 | 固定每周调仓日期、分数可用日、目标风险上限和有资金约束的成交口径 | 目标文件摘要验收用于复跑。正式收益需要真实可见时间和独立登记的新样本 |
| 归档准入审计 | 沪深300的 259 期与中证1000的 145 期均为月末研究档案。中证1000的指数估值已通过 145 期，完整的委托准入为 0 期 | 补齐可用时间与开盘生效名单，重新运行准入 |
| 模拟订单合同 | 对给定的合格时点输入检查持仓完整性，按已确认现金、可卖股数、数量和交易状态形成拟单 | 券商账本、逐笔回报、时钟同步、撤单及成交风控尚待接入 |

2025–2026 年 A-Share 保留期继续按其项目规则封存。已查看的任何历史区间都保留此标记。当前新增功能没有打开保留期，也没有重新选择历史冠军。 [看板准入统计](dashboard/readiness.json) · [研究报告](PROJECT.md)

## 最新针对性迭代的验收

早期成员记录按供应商原日期和规则推断分别归档。仅日期一致方案的 63 日峰值为 0.5103%；含两处推断为 0.3631%，不能将后者称为完全官方证据验收。累计净值偏离另报，禁止以降低 TE 掩盖均值漂移。

增强七个候选使用相同 257 个目标日与 1,212 个收益日。风险校准逐次只用 `label_end < risk_date` 的固定参考组合窗口，并保留改变未来标签不影响过去输出的测试。公开检查重算全期与滚动 TE、校准比例、同窗指标、账户损益和归因。

开发期规则选出风格中性方案，其后段退化。IR 1.987 的平滑加校准组合是探索候选；相对旧成本策略的增量区间仍跨零。三阶段规格留档，不自动修改冻结策略，不读取 2025–2026 年增强收益，不声称本轮 Holm 消除了跨轮选型偏差。 [完整结果](TARGETED_RESEARCH.md)

## 上一轮稳定性迭代：历史记录

当时四组分数等权候选的三年 IR 为 2.286，成本压力为 2.100，但全部五年为 1.764，滚动一年最低 0.492。将当时两轮 13 个不同候选合并调整后，对原成本策略的增量 p=0.078，对上一轮候选 p=0.220；不是全项目所有探索的完整校正。不能把未调整置信区间排除零误称为多重检验通过，当前数值以累计验收为准。

原三模型平滑、单独防御分数的两项消融在首轮结果后提出，明确记录。底层只有三个模型，防御分数共享 XGBoost 预测并叠加低风险倾向，原生成脚本摘要已与拟合清单匹配。开盘五日标签与 NNLS 的成熟日、KKT 条件及未来标签隔离均有复核。

[候选协议](enhancement/config/frozen-stability-challenger-20261207.json)已准备但未授权打开保留期。[A-Share 访问策略](../A-Share/config/research_access_policy.yaml)要求最终协议确认及明确解封指示，当前保持不变。旧记录披露部分 2025–2026 结果曾被查看，后续只能称历史保留期验证，不能重称全新未见样本。 [完整验收](STABILITY_RESEARCH.md)

## 五道检查

1. **当时的投资范围。** 核实有效成分和权重，用稳定证券标识核对集合、重复值与权重合计。发行人的次日开盘完整权重原件可同时证明这两项。今天仍上市的成分不能替换历史已退市者。对实际账本仍持有的证券逐一核对估值，允许有证据的停牌延续及退市现金处置。缺标记停止验收，防止持仓消失时把缺失默认为零收益。
2. **两种时间。** 每条名单、权重、因子、风险和流动性证据同时携带事件时间、首次观测时间及留档文件的 SHA-256。拟单读取和校验留档字节，从验证通过的文件生成名单、权重和行情输入。时间使用显式时区。名单及权重可提前公布，有效区间须覆盖下单时刻。更正自实际收到时生效。
3. **按标签和日历切分。** 训练记录的信号、标签结束和标签实际可用日期均须早于边界。缺可用日期的记录留在训练集外。需要禁入期时按真实交易日历扣除指定交易日。严禁按股票行随机切分同一横截面。
4. **冻结和一次性登记。** 事前在受独立控制的仓库登记协议文件的 SHA-256，协议写清代码与配置版本、数据版本、候选集合、固定选择规则、交易成本、主参照、主要指标、日期、已看区间以及预期调仓完整清单。使用同一持久 SQLite 台账，在读结果之前调用 reserve_frozen_window。它核对协议摘要、日历和准入后，以单个写事务登记，拒绝本指数互相重叠的重试。冻结前的探索可以继续，正式报告必须控制已试假设并保留失败结果。 [多重检验研究](https://academic.oup.com/rfs/article-abstract/29/1/5/1843824)
5. **成交和运营。** 验收流程需要重放在途及卖不掉的旧仓，保留资产和现金约束。拟单服务对市场快照检查后，用整数分和整数股做预算，按渠道提供的手数向下取整，只保留 T+1 后可卖股数和确认现金。尚未成交的卖单不增加购买额度。流动性限额、停牌和锁板原因各自保留，结果带输入 SHA-256。默认只对生效名单中的新目标买入，已剔除但仍持有的证券进入退出路径。

边界检查依赖上游证明来源真实性。当前历史回放脚本仍作为条件研究入口。切分与一次性登记函数用于新的冻结评估，旧收益不会因为加入这些函数而获得正式资格。拟单只是本地输出，尚无券商连接。上游含重大缺口时，即使历史表现较高，也不能给出无偏或可实盘执行的保证。

正式周频工具先检查中证1000归档，再生成带摘要的目标、可见分数覆盖率和目标风险。分项执行入口核对冻结规格、摘要及主策略与被动对照的调仓日期。实物股数入口额外要求委托前锁定输入、独立竞价成交量、有依据的原价估值及权利事件。输入不足时停止正式净值生成。事后复现及条件指增走独立入口，记录 `formal_trading_admission=false`，不修改准入台账。独立封存登记用于新样本验证。 [条件研究入口](RETROSPECTIVE_RESEARCH.md) · [实物回放字段](README.md#实物股数回放)

## 输入与命令

严格周频目标和分项成交共用同一份逐周回执。CSV 每个执行日一组，涵盖 membership、weights、features、risk、liquidity 五类。每行提供 execution_date、order_at、cutoff、kind、event_at、first_seen_at、valid_until、source_file、source_sha256。order_at 对应模拟的上海时间 09:30 开盘估值，cutoff 记录实际采用的数据锁定时点。名单与权重可以沿用有效的历史证据。执行日历由交易所会话独立计算，程序逐期核对回执和原始文件的 SHA-256。冻结目标同时记录交易日历、归档准入台账和回执摘要。 [周频运行命令](README.md#真实数据回放)

分数只有日期时，严格规格使用早于下单日的可用日期。若整个区间均达不到 80% 分数覆盖，停止生成主动组合。仅有归档版本或工具接收文件时间不能自动补出过去的首次可见时刻。 [日期审计与证据缺口](PROJECT.md#5-验收与复现)

在 Index 目录安装项目后，按下列命令审计。要求严格通过时加 --require-ready，缺证据时使用退出码 2。

~~~bash
.venv/bin/python -m index_build.governance \
  --ledger enhancement/analysis/csi1000-readiness-repair-v1/readiness_calendar.csv \
  --output /tmp/index-readiness.json --require-ready
.venv/bin/python -m index_build.order_plan --bundle inputs.json \
  --evidence-dir evidence/ --output /tmp/paper-orders.json
.venv/bin/index-reserve-evaluation --protocol frozen.json \
  --registered-sha256 "$REGISTERED_SHA256" --readiness readiness.csv \
  --ledger /path/to/shared/index-attempts.sqlite
~~~

拟单输入 JSON 按 keys 提供如下数据。时间均有时区，价格和预算单位为分。

| 键 | 定义 |
| --- | --- |
| order_at、cutoff、evidence | 委托时刻、决策截止及五类来源。evidence 每行含 kind、event_at、first_seen_at、valid_until、source_file、source_sha256 |
| target_weights | 由上游策略生成的证券 ID 和目标权重。当前入口只核实目标在已准入的成分内，上游打分与优化仍需独立审计 |
| holdings | 当前真实账本按证券 ID 提供 shares 和 sellable，含本次已离开指数的证券 |
| nav_fen、cash_fen、fee_bp | 净值、已确认可用现金，以及整数基点成本 |

留档目录包含五个文件。membership 是生效证券 ID 的 JSON 数组。weights 是含 security_id 和 weight 的 JSON 行数组。liquidity 是按证券 ID 索引的 JSON 对象，每条含 price_fen、first_seen_at、buy_lot、sell_lot、max_order_shares、can_buy、can_sell。features 和 risk 按提交的字节校验摘要。首次观测时间及归一化步骤要能追溯至独立保存的原始公告、供应商或行情记录。

冻结协议登记的最小机器字段是 index_code、first、last、last_previously_seen、frozen_at、scheduled_rebalances。用独立发布的协议摘要作承诺。持久台账需和 outcome 读取权限共同维护。现有门禁可以拒绝公开归档的正式回放，暂未生成任何正式业绩。 [时间与保留期测试](replication/tests/test_governance.py) · [拟单代码](replication/src/index_build/order_plan.py)

### 月末档案回执

`receipts.csv` 每行提供 `index_code, execution_date, kind, payload, payload_sha256, timing_receipt, timing_receipt_sha256`。两个文件均位于回执目录内。

| kind | 数据文件 | 回执的参考日 |
| --- | --- | --- |
| `close_weights` | CSV 含 `instrument_id, weight_pct`，逐只匹配档案实际使用的权重百分数 | 月末信号日 |
| `opening_membership` | 开盘生效名单，CSV 可带指数代码、生效日期，必须含 `instrument_id` | 随后的执行交易日 |

时间回执为 JSON，含 `index_code, reference_date, execution_date, kind, first_observed_at, payload_sha256, source_url, observation_basis, evidence_file, evidence_sha256`。`evidence_file` 保存原始供应商交付记录或当时的存档凭证。时间用带时区的 ISO 格式，早于执行日上海时间 09:15。收盘权重还需在参考日收盘后取得。开盘参考权重与收盘权重属于不同的交付类型，应保留各自的文件及时间。 [官方交付类型](https://www.ciis.com.hk/hongkong/sc/idata/csifundamentaldata/index.shtml)

正式周频入口按交易所日历核对研究区间所需的月末档案，并核对每个周频决定的成员和权重。月中换样后，过期篮子无法通过逐周比对。

### 次日开盘原件

将指数发行人或授权供应商的 `000852weightnextdayYYYYMMDD.xls`、同名 `.flg`和交付记录留在同一审核目录。有效日明确的完整原表同时证明成分和权重。文件名日期为生成交易日，工作簿生效日为下一交易日。可使用 [所需日期清单](enhancement/analysis/csi1000-native-opening-v1/requested_deliveries.csv) 划分月末、调样与周频三类需求。各类日期可重叠。

`deliveries.csv` 每行包含 `effective_date, workbook, workbook_sha256, flag, flag_sha256, receipt, receipt_sha256`。路径相对审核目录。JSON 回执应包含以下字段。

| 字段 | 证据 |
| --- | --- |
| `index_code, effective_date, workbook_sha256, flag_sha256` | 将回执与原件及对应日期绑定 |
| `first_observed_at, delivery_evidence, delivery_evidence_sha256` | 带时区的首次可用时点及原始交付记录 |
| `membership, membership_sha256, membership_observed_at` | 可选的独立生效名单 CSV 及其首次可用时点，CSV 字段为 `index_code, effective_date, instrument_id` |
| `membership_evidence, membership_evidence_sha256` | 提供独立名单时，附其原始公告、交付或留档证据 |

原件交付须早于执行日 09:15。另附独立名单时，同样核对其可用时点和内容。生效日期、原件标志与权重市值会逐项核对。月内发生调整时，使用对应生效日的原件维护成员，并对窗口末名单及日行情复核。仅在估值也通过后提升正式标志。供应商许可和原始交付日志保留在审核目录。公开样例评估格式与计算一致性。 [CIIS 产品与授权说明](https://www.ciis.com.hk/hongkong/sc/idata/csifundamentaldata/index.shtml)
股票优选对照的六组候选在查看本轮组合表现前固定。同一信号的全体与子集配权共用风险、成本和时间窗口；基准及已有组合分数全体配权逐字段核对冻结日账本。新增超配检查排除15个禁用期，只统计242个启用决策，严格模式与存量模式分列。三组配对增量做Holm校正，同版本去重后十二个主动候选另行累计校正；两者均不消除历轮开发选择。股票级计划/F-D独立审计与公开汇总核验分别披露。[全部方法与结果](STOCK_SELECTION_RESEARCH.md)
