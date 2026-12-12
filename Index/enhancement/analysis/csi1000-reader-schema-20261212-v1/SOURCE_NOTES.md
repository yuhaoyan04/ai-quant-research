# 从日行情、权益分派到历史基准篮子

[examples.json](examples.json) 展示同一条 2019 年四川路桥日线在三层存储中的取值、两个已核实权益事件，以及同一只 2024 年南玻 A 在三种权重档案中的取值。[schema.json](schema.json) 给出对应字段的实际存储类型、单位、来源、含义及文件摘要。Parquet 字段类型来自文件元数据，示例中的日期用 ISO 日期表示；公司行动 CSV 是小范围展示投影，记录的是读取后的类型。样本未使用策略输出或 2025 年以后的候选数据。

## 行情：供应商原值、可交易标志与后复权价格

四川路桥 2019-07-18 的日线来源标签为 `baostock_history`。本地 BaoStock 适配器以日频、`adjustflag=3` 请求不复权的开高低收、参考前收、成交股数、成交金额、换手率、交易及 ST 状态、涨跌幅和估值倍数；表层把 `preclose` 映射为 `pre_close`。供应商响应经过字段转换、跨期身份映射和质检后写入日线分区，因此 `source_bar` 是可核对的本地入库层。其 `vwap_est` 由成交额除以股数计算，`float_shares_est` 由股数除以小数换手率估算。全库还包括独立的北交所数据通道，单行来源标签应逐证券核对。[采集适配器](../../../../A-Share/src/quant_research/providers/baostock.py) · [年度入库代码](../../../../A-Share/scripts/build_a_share_daily.py)

该笔开高低收为 3.52、3.52、3.48、3.49 元，成交 8,637,944 股、30,195,290 元。登记日 7 月 17 日实际收于 3.58 元，派现 0.05 元后，当日行情参考前收为 3.53 元。因此日参考收益取 3.49 / 3.53 − 1，即 −1.13314%。定版表按证券和连续段维护复权尺度，本行尺度为 5.245086368988407，复权收盘为 18.30535142776954。同一段内可比较的变化保留，历史持仓实际领款、税款及红利再投入仍需另外结算。`available_date=2019-07-19` 是日历使用门槛；供应商在 2019 年实际交付这条记录的时刻缺证。[交易所分配记录](https://www.sse.com.cn/assortment/stock/list/info/profit/index.shtml?COMPANY_CODE=600039) · [案例与逐日核价](../csi1000-reader-data-cost-figures-20261212-v1/action_cases.csv)

## 公司行动：登记股权益与参考价公式

沪深交易所的历史报价、交易状态或公告，巨潮归档的发行人实施公告，承担不同的核对职责。发行人原文用于确认登记、派现、转增、除权和上市日期及适用股东；BaoStock、巨潮或新浪的分派日历可用于核对日期及发现冲突。有冲突时须回到原文或交易所记录判断。已归档修复保留原观察值和证据，争议交易可隔离，来源缺失的持仓估值有单独的延续规则。价格跳空本身不足以确定股息。[行情修复台账](../../../FULL_HISTORY_DATA.md) · [事件核验程序](../../scripts/audit_reviewed_actual_distributions.py)

盛通股份 2019-08-01 登记，8 月 2 日除权。公告明确登记股东每股转增 0.7 股，剔除未参与分配的回购股份后，总股本口径的每股折算数为 0.689907，用于计算除权参考价。8.91 / 1.689907 按分取整得到 5.27 元。样本为这两项比例保留不同列，避免误算。四川路桥的现金分派另列一行。[深交所发行人原公告](https://disc.static.szse.cn/download/disc/disk02/finalpage/2019-07-27/2669ffa7-5c4f-4eff-b8a4-ced7e53cdde5.PDF)

## 权重：第三方快照、来源选择与执行日前权重

第三方归档作者注明数据表为聚源 `LC_IndexComponentsWeight`。固定上游提交 `0f82423c61ffa37057fc1e8dcc8888d2b0ed0cdb` 保留了中证1000的 137 个月末快照。项目下载 Parquet、保存原文件摘要、按历史代码映射和成分数、去重、正权重以及权重合计检验，再按日期与本地其他来源逐股核对。来源清单记载，沪深300和中证1000合计补入 9 个缺失月末，其中中证1000补入 2014 年 10 月至 2015 年 4 月的 7 期；其他重叠月份可作为交叉核验。同日有符合条件的官网权重工作簿时优先官网。归档时间、权重参考日、指数生效时点、交易前可获得时点具有不同含义。[上游固定版本](https://github.com/15002430024/index/blob/0f82423c61ffa37057fc1e8dcc8888d2b0ed0cdb/output/zz1000/weight_snapshots.parquet) · [来源准入说明](../../../DATA_ADMISSION.md) · [历史对账](../../../replication/REPORT.md)

2024-11-29 的南玻 A 提供逐层可复核的例子。GitHub/聚源归档中的 `weight_raw=0.00117` 是小数。本地完整快照当月选中的原始来源为 `DoltHub ts_index_weight`，其 `weight_pct=0.117` 是百分数。该期全部权重合计 99.988%，归一化得到 0.117 / 99.988 = 0.001170140416850022，与 GitHub 归档的 `weight_norm` 一致。12 月 2 日重建篮子取登记的参考收盘权重；`weight_phase=reference_close`、`source_status=reconstructed`、`publication_before_execution_verified=false`。这条快照及后续篮子都不能证明投资者在 12 月 2 日开盘前收到过相应权重。官方发布的调样公告可佐证成员变更及生效日，精确权重仍按各自证据核验。[篮子生成代码](../../scripts/study_adjusted_baseline.py) · [复现方法及证据边界](../csi1000-reader-index-figures-20261212-v1/METHODOLOGY.md)

## 官方 H00852 对照序列

H00852 是中证1000全收益指数，000852 为价格指数。归档从中证指数公司 `csindex-home/perf/index-perf` 接口分别请求价格和全收益代码，校验响应、代码身份、交易日和正的收盘点位，再取收盘点位构建指数对照序列。项目归档清单记录 H00852 原响应 `source/csindex/H00852.json`，抓取时间 2026-11-26 07:48:31 UTC，SHA-256 为 `13be2a8722ba9770765e021b70193969422de562528decd22fe2bc403c857ba9`。该时间说明归档取得数据的时点，无法证明更早日期的首次发布时间。第三方月末权重文件未参与生成这条官方点位序列。[官方接口](https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=H00852&startDate=20190717&endDate=20190718) · [解析与校验代码](../../../replication/src/index_build/sources.py)
