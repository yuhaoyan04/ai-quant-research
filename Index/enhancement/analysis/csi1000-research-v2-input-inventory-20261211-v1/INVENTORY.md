# 研究v2：开发期输入与诊断设计盘点

仅盘点2016–2024输入及v1的2020–2024归档结构；未训练、生成候选收益、计算新IC、扫参数或推Git。2025–2026已暴露期不会因本轮研究恢复为独立留出；本轮不打开任何该期因子分区。v1源码、协议、消费记录、AGENTS及active pointer保持原样。机器清单与完整列名、逐年footer数量和证据hash见[inventory.json](inventory.json)。

## 1. 结论与可用性分级

可直接追溯的扩展主要仍是价量变换，不是已证明独立的信息源。已有OHLC形态、隔夜/日内分解、短反转、成交活动条件关系、市场关系和确定性日历；不能把261列称为261个独立alpha。对真正新增的财务、分析师修正、新闻和资金流，目前没有在已检查source catalog建立足够宽的历史版本证据。这里的“未定位”不是声称全工作区绝无该文件。

| 层 | 数据路径（工作区根目录起） | 2016–2024数量 / 列 |
| --- | --- | --- |
| Index封板复权行情 | `Index/enhancement/data/causal-adjusted-quotes-20261210-v1` | 8,999,318行，28物理列（含键/状态，非全部alpha） |
| 原18X/open5d | `Index/enhancement/data/final-quote-supervised-features-20261210-v1` | 1,897,466行，33物理列（含键/状态，非全部alpha） |
| 旧PIT原始行情/参考 | `A-Share/data/processed/daily_pit_code_changes_v1` | 8,998,736行，41物理列（含键/状态，非全部alpha） |
| 旧261因子库 | `A-Share/data/processed/a_share_factor_library_v29` | 8,997,043行，266物理列（含键/状态，非全部alpha） |
| 32个OHLC/价量扩展 | `A-Share/data/processed/a_share_feature_expansion_v28` | 8,370,598行，34物理列（含键/状态，非全部alpha） |
| 较新279因子库 | `A-Share/data/processed/a_share_research_v82` | 8,999,230行，281物理列（含键/状态，非全部alpha） |


数量来自九个年度Parquet footer，不解码因子值或Y。261库实际包含261因子及键/状态；v82 catalog与raw schema核得279因子，不是简单261+24，因为移除了旧版6个截面派生列、增加24个技术扩展。261库排除value16、quality_proxy16和4个财务交互后，225列可作为非财务候选目录；仍需重算和时钟/单位QA，绝非全部进入模型。

这些旧库的行数、筛选和QFQ口径与Index定版不同，不能因列同名就盲目拼接。建议仅复用公式与独立参考实现，在固定Index源上构建新独立包；原18X保持控制。旧库常用“有效成交观察数”，原18X基于连续交易所会话/同segment，两者20日不可混称。

## 2. 列名、时钟与主要缺口

| 家族/来源 | 已见代表字段 | 时钟与证据边界 |
| --- | --- | --- |
| Index既有18X | x01..x18；adjusted_open/high/low/close/mark_close、reference_proxy_return、amount | 前一会话收盘；原协议available_date≤下一交易日，253正mark/252可比link、同segment；无09:15receipt证明。x01已有5日反转，x10已有20日振幅，x11已有60日路径效率，x12/13已有隔夜/日内均值，x14–16已有ADV和Amihud，不能将其重复称为新家族。 |
| OHLC形态与关系 | wick_imbalance_20d、body_share_20d、channel_position_20d、gap_intraday_regression_beta_20d、trend_endpoint_residual_20d | 只用lagged observed OHLC；high/low不提供真实日内发生顺序。缺bar/断段保留缺失；20会话与20有效成交观察须先锁定。 |
| 成交活动条件关系 | return_amount_change_corr_20d、signed_amount_balance_20d、amount_close_location_20d、amount_concentration_20d、turnover_surprise_20d | signal close、next session；成交额单位CNY、turnover归一化与零成交需QA。signed amount只是价量代理，不是主动买卖/北向/机构净流。 |
| 短反转 | reversal_1d、reversal_fast_3d、standardized_gap_reversal_20d、reversal_overnight_1d、reversal_intraday_1d | 只用过去价格；次日开盘前可能衰减，须先诊断旧执行。原5日反转不是新增信息。 |
| 市场/行业 | market_beta_60d、calendar_aligned_beta_20d、industry_broad_code、industry_snapshot_date、industry_update_date；Index旧risk industry/beta/size/momentum | 原始β与标准化beta_style约束单位不同；不能把标准化style当原始回归β。原分类有dated字段，但本盘点不以schema代替行业版本/公告时点审计。 |
| 日历 | trade_date、交易所calendar；weekday、first_scheduled_decision_of_month可确定性派生 | 同日截面常数rank会变0，单独calendar主效应不产生股票排序；须作为未rank context或预先指定的股票特征交互。 |
| 14:45原始路径（暂缓） | path_realized_vol/skew/kurtosis、path_up_amount_share、path_late_return、path_last30_return、path_efficiency、path_signed_amount_share等共14列；last_observed_at、quote_valid、trades_valid | `A-Share/data/processed/a_share_pretrade_path_1445_v18` manifest明确截止2025前、observation_time=14:45；2010–24共12,023,316行/11,791chunks。尚未逐域核2016–24覆盖、Index宇宙/股数金额单位/历史时戳receipt，不作为现成可用因子。路径名类似的path/manifest可能其实是组合结果，不作为输入证据。 |
| 财务（不进入主候选） | pe_ttm、pb_mrq、ps_ttm、pcf_ncf_ttm及其yield/quality_proxy；真实probe有pubDate/statDate等 | daily_factors_v5明确disclosure_timing_independently_verified=false。27个真实statement因子仍pending；只有sh600519/2019q3一条probe（公告2019-10-16、最早10-17），未入训练，不能外推全市场。financial_timing helper的next-open/revision逻辑不能替代实际历史vintage来源。 |
| 公司行动/新外部源缺口 | adjustment_events只有effective_date和adjustment_factor等；检查到的curated domain为dailybars、calendar、benchmark、industry/securitysnapshot | 没有在此建立全市场公告vintage、分析师修正、新闻、北向/融资流的PIT证据。生效日/调整因子不能冒充事前公告可得时间，暂不把这些家族纳入测试。 |

原始benchmark_indices确有open/high/low/close；未来若做β相对Y，必须匹配同一open-to-open端点并披露价格指数与调整股票收益的经济口径差，不能拿close5d直接扣open5d。

## 3. 标签与日历：先排除“等价改名”

原Y是五交易日open-to-open、截面1%/99%截尾后去均值，训练须X合格、Y有限、label_known<fitdate；未知Y不填0，未来Y不筛当前X。**减去同日统一市场标量再做相同截尾/去均值，平移抵消，目标完全不变**，不是新增研究臂。

行业相对Y或原始β相对Y因证券间基准不同才可能改变目标。行业在entry前固定，训练统计基准不是可交易行业账户；对完整/缺失label样本和known时钟另锁规则。标准化beta_style不是原始β。不得用未来行业变更或可得Y决定当前入池。

只读开发日历可知：257期共有256个可比较决策间隔，1/2/3/4/5交易日分别3/7/10/17/219次；37次短于5日。weekday（Mon..Fri）分别236/9/5/5/2。此为名义决策间隔，不是每只股票真实持有期；旧仓可跨多期，最后一期间隔在2024内右删失。需诊断固定open5d与已知决策/执行/持仓支持的偏离，不能把257000股票行当独立时间样本。

## 4. 可预登记的小清单（当前全部未运行）

| ID | 有限假设 | 固定的最小对照/数据要求 |
| --- | --- | --- |
| H1_LABEL（严格主线暂缓） | 约束禁止的大块行业/市场共同收益是否占据原预测目标 | 上游原始行业revision未证；仅可列供应商行业代理条件敏感性。严格主线先排除行业依赖臂，或另锁只用过去价量的统计peer；不自动扩格。 |
| H2_PATH | OHLC形态及gap/intraday关系是否提供原均值/振幅以外的信息 | 固定20会话四列：wick_imbalance、body_share、gap_intraday_regression_beta、trend_endpoint_residual；不扫20/60/120。 |
| H3_ACTIVITY | 条件价量关系是否比单纯ADV/Amihud补充更多信息 | 固定20会话四列：return_amount_change_corr、signed_amount_balance、amount_close_location、amount_concentration。 |
| H4_SHORTREV | 1/3日与gap反转是否补充原5日反转 | 固定reversal_1d、reversal_fast_3d、standardized_gap_reversal_20d；不按收益选择lag。 |
| H5_CALENDAR | 少量可预知日历context是否改变反转的截面关系 | 仅first_scheduled_decision_of_month × reversal_1d预定交互；不扫月份/weekday窗，不把常数rank成0后称有效季节性。 |

这不是5家族×全部label×窗口的笛卡尔搜索，也未证明收益更好。14项日内路径、财务/资金流均列为有条件或数据待补，不能偷偷扩大检验家族。正式拟合前另锁source/version、X资格与missing、label/censor、模型/年度训练、时间purge和有限多重比较预算。2016–2024是反复查看的开发历史，不论结果都不能恢复为新独立留出。

## 5. v1归档能够做的解释性诊断（只设计）

可读源限定：原`csi1000-final-quote-models-20261210-v1/scores.parquet`和`csi1000-alpha-shapes-20261211-v1/scores.parquet`各257000行；`csi1000-consensus-portfolios-20261211-v1/plans/hgb_mean_fast20/2020..2024/data.parquet`合计282175股次，及同包daily/decisions；`fresh-adjusted-risk-20261210-v5`仅开发上下文。不是后续final2025–26输入包。

1. **信号→目标。** 用raw_pred_hgb、alpha_cardinal/blend/mean、eligibility/fallback、benchmark/target_weight，按固定日期/行业/laggedADV分组，查排序与幅度、集中度、约束利用及被保留的信号。0.0025是打分尺度，不是校准预期收益；强IC不等于可实现主动PnL。
2. **目标→成交。** 先把target换到同一开盘货币基准：target×prior_NAV×overnight_factor，再和实际funded fills比较；current_open_weight、benchmark_open_weight、postfill_NAV/cash、锁仓/篮外/方向/容量/现金阻断都显式。直接相减target_weight与postfill_weight混入隔夜移动和扣费，不能全归成交损失。
3. **成本账务。** `observed_gross=net_return+fees/(prior_stock+prior_cash)`仅为原实际路径费用加回；结合overnight/intraday PnL、买卖CNY和费用归档。没有分项费用就不凭总额捏造分项。“加回费用”不是无成本策略反事实，因为无费会改变资金和后续持仓。
4. **风险/预算。** whole-account `daily_var=||root·a||²+d·a²`，年化TE为其平方根×√252；D是残差日方差，B是回归暴露而非相关系数，root已含协方差/暴露。核raw/scale/postfill、share/name/industry/标准化β预算和stale support；只能描述，不从相关性分摊“吞掉收益”的因果比例。
5. **目标函数与识别边界。** 可重建α·a、25倍日风险惩罚和预期成本，但其不是实际收益分解。归档solver_dual_residual不是每个约束的影子价格向量，不能据此精确归因每个cap；那需要另行预登记的受控solver机制试验，本轮不做。
6. **时钟/名义持有期。** feature/signal/risk/model_fit/last_known/label_end逐字段核对，固定5-open标签对实际持仓/锁仓可能的错配单独展示。后验真实结果只用于解释已有开发账户，不构造新组合或以未来label筛当前X。

本盘点没有计算上述新诊断的收益或IC，也没有读取任何2025–2026因子分区。所有数量只表明数据存在和元数据范围，不代表严格PIT、可交易性或alpha有效性验收。


## 6. 优先复核：原industry v2能证明什么

源链为 `Index/enhancement/data/risk/csi1000-factor-with_beta-v2` → `daily_factors_amount_verified_v1` + `daily_qfq_amount_verified_v1` → `daily_pit_amount_verified_v1`/原始daily export → `industry_snapshot_baostock.parquet`（SHA `0e0dff0c061b215b38e200b7a2c5b61141b5af730a40cf67aa7cd6108fbb8031`）。额外复核只读取2016行业/日期/证券身份，未读取财务列或任何新候选结果。逐证券原始样例未发布到此公共清单。

- **有历史asof请求的代码证据。** provider调用`query_stock_industry(date=asof_date)`，保留供应商`updateDate`（仅rename）；ingester把request date写入asof_date。合并出口取历史Lake和增量Lake，不是代码直接把一个当前snapshot填满过去。
- **2016合并源样例。** 共12个snapshot、35,733行；例如asof2016-01-29对应供应商update2016-01-25。2016-01-04/01-28日行情取snapshot2015-12-31/update2015-12-28；到01-29才使用snapshot2016-01-29，下一会话available为02-01。2016有408条空原始行业，4001条PIT日记录industry缺失；原risk有3510个UNKNOWN股日/703676总股日，不是全覆盖。
- **程序失效处理。** malformed或update_date>asof记录不接受；原PIT先选全局最近snapshot_date≤trade_date，再left-join证券；空白/无匹配/不识别保持missing，Index exposure才显式映为UNKNOWN。不用后来snapshot往过去补。v82另用逐证券backward merge_asof，不能把其逐行结果假称原v2完全同一连接。
- **仍缺关键vintage证据。** 当前预期`A-Share/data/lake`历史目录不在；增量Lake只定位到2026-09-30/10-30行业keys，没有定位到2016逐请求原始receipt。v82行业验收本身明示“Vendor historical as-of classification…original revision vintages not supplied”。合并表SHA、旧updateDate和asof检查只能证明来源/程序日期一致，不能证明当年原始分类从未被供应商事后修订。
- **研究决定。** 不宣称行业“全无前视”，也不凭证据不足反向断言必然伪造当前行业回填。新industry相关标签/alpha须暂缓严格主线，最多作为供应商行业代理条件研究；严格价量主线可另行预登记决策前固定的统计peer。v1原行业约束和封板结论不修改。即便改用统计peer，后来披露基准篮子等其他限制仍使全流程不能冒称真实实盘PIT。

证据文件与代码SHA、匿名日期样例和原始列名已追加到JSON的`industry_provenance_audit`。供应商查询参数/日期stamp不等于原始revision记录；下一步是否收集公告原件或改peer由新协议先定，不能在看新候选收益后再选。
