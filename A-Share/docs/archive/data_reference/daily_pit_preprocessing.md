> 历史资料，仅用于追溯旧研究；当前设置与结论以项目根目录的 PROJECT.md 为准。

# A 股日频数据格式与预处理

原始日线位于 `data/a_share_full/daily/year=YYYY/data.parquet`，研究底表位于 `data/processed/daily_pit_v1/`。本版覆盖 2006-01-04 至 2026-11-25 的 5,075 个交易日，包含 16,428,911 行、5,888 个历史行情代码及 5,887 个连续证券标识。 原始清单（本地归档）<!-- local-artifact: data/a_share_full/daily_manifest.json --> · 预处理清单（本地归档）<!-- local-artifact: data/processed/daily_pit_v1/manifest.json -->

## 原始日线的 25 个字段

| 字段 | Parquet 类型 | 单位及含义 |
|---|---|---|
| `instrument_id`, `security_id`, `ticker_at_trade_date` | `string` | 行情代码、研究用连续证券标识、当日真实代码。前两者带交易所前缀。北交所 181,597 行的旧交易代码待确认，第三列为空。 |
| `trade_date`, `available_date` | `string` | ISO 日期，分别为行情观察日和研究可用的次一开市日。 |
| `open`, `high`, `low`, `close`, `pre_close` | `double` | 单位为元。OHLC 每列缺 3 行，`pre_close` 缺 13,674 行。`pre_close` 是供应商同一行的昨收参考价，除权日可与上一条原始 K 线的 `close` 不同。 |
| `volume`, `amount` | `int64`, `double` | 成交股数、成交额（元），各缺 16,588 行。北交所搜狐源成交量由手数乘 100。 |
| `turn`, `pct_chg` | `double` | 换手、涨跌幅，原值均为百分数。分别缺 543,467 和 16,578 行。`turn=0.2155` 表示 0.2155%。 |
| `pe_ttm`, `pb_mrq`, `ps_ttm`, `pcf_ncf_ttm` | `double` | 滚动市盈率、最近季度市净率、滚动市销率、滚动净现金流市现率，都是供应商估值倍数。北交所均缺，沪深也有缺值。 |
| `vwap_est`, `float_shares_est` | `double` | 估算成交均价（元）和流通股数（股），由成交额除以成交股数、成交股数除以换手比例得到，有舍入和供应商口径差异。 |
| `adjustflag`, `trade_status`, `is_st` | `string`, `int8`, `int8` | `adjustflag=3` 表示不复权。交易状态和 ST 状态的已知取值均为 0 或 1。北交所的 272,088 行 `is_st` 为空。 |
| `source`, `quality_status`, `quality_flags` | `string` | 数据源、已归档的源数据质量状态、对应原因。状态为 `pass`、`warn`、`fail`，多个原因用 `\|` 分隔。 |

原始 `instrument_id` 与 `trade_date` 的组合唯一。多数 `security_id` 与 `instrument_id` 一致。中航电测和中航成飞共用 `security_id=sz.300114`。在 2025-02-17，同一证券有旧代码 `sz.300114` 空报和新代码 `sz.302132` 成交记录。研究底表会保留两行，只有新代码记录进入连续证券序列。

## 参考表与盘口

| 数据 | 行数或本地日期 | 字段与关联方式 |
|---|---|---|
| `calendar.parquet` | 7,644 个日历日 | `cal_date`、`is_open`。覆盖日线末日之后的开市日，支持校验次日可用日期。 |
| `security_snapshot.parquet` | 1,067 期，4,243,246 行 | `asof_date`、`instrument_id`、名称、交易状态和样本定义。覆盖沪深，有指数等条目。研究表只用当期是否包含该行行情代码。 |
| `industry_snapshot_baostock.parquet` | 289 期，879,273 行 | `asof_date`、`instrument_id`、`update_date`、名称、原始行业及分类体系。首期 2006-01-06，末期 2026-10-30。 |
| `benchmark_indices.parquet` | 14,982 行 | 中证 300、500、1000，日线结构。按 `instrument_id` 与 `trade_date` 可取基准自身行情。 |
| `adjustment_events.parquet` | 51,585 条事件 | `instrument_id`、`effective_date` 与三类供应商因子，有效日为 2010-01-06 至 2026-09-24。前复权因子锚定于归档时点。 |
| `book/date=YYYYMMDD/data.parquet` | 2017-01-03、2024-01-02、2026-11-23 | 十档盘口，按 `instrument_id`、`trade_date`、`snapshot_type` 唯一。`event_at` 带上海时区，保留 `pre_close` 和 `last` 两个尾盘窗口的实得快照，以及档位价量、累计成交、成交笔数和点差。 |
| `latest_five_level/date=20261125/data.parquet` | 5,580 行 | 五档盘口，以 `instrument_id`、`trade_date` 唯一，`quote_at` 带上海时区，档位数量保留手数。 |

盘口继续独立保存。需要使用时按 `instrument_id` 和 `trade_date` 左连接，选定时窗并检查 `event_at` 或 `quote_at`。十档和五档的数量字段应分别按来源口径读取。原档目录的 2,400 个交易日是已索引范围，本地十档覆盖上表三日。 [原始数据手册](a_share_daily_dataset.md)

## 预处理底表

底表沿用原字段与单位，将 `trade_date` 和 `available_date` 改为 Parquet `date32`，增加下列 15 列。输出按交易年分区，分区内按 `trade_date`、`instrument_id` 排序。按 `available_date <= decision_date` 取观测，按 `canonical_security_day=True` 取唯一的连续证券日。对某个决策日取最新截面时，同时选定同一个 `trade_date`，以免混入早一期的行情。跨年范围可能需要同时读上年的分区。

| 新字段 | 类型 | 计算口径 |
|---|---|---|
| `exchange`, `session_id` | `string`, `int32` | 前缀提取为 `sh`、`sz`、`bj`。`session_id` 为开市日序号，2006-01-04 为零。 |
| `valid_ohlc`, `observed_trade` | `bool` | OHLC 有限、正值、满足高低价边界。实际成交另要求 `trade_status=1`、成交股数为正、成交额有限且为正。源质量标记保留供审计。 |
| `canonical_security_day` | `bool` | 唯一证券日直接保留。遇到重码时要求恰好一条观察到成交的记录，其他行只保留供审计。 |
| `missing_sessions_since_prev_observation` | `int32` | 同一 `security_id` 前后两条唯一记录之间缺失的开市日数，跨年连续。首条、非代表记录为空。已有的无成交行仍算一条观测。 |
| `turnover_ratio` | `double` | 有成交且换手有效时，以 `turn / 100` 存为比例。 |
| `return_reference_consistent`, `return_1d` | `bool`, `double` | 有成交、有正的同日昨收参考价及有限涨跌幅时，检查 `(close / pre_close - 1) × 100` 与 `pct_chg` 是否相差至多 0.05 个百分点。通过时保存 `pct_chg / 100`。可核算但不一致为 `False`，缺少前提时为空。北交所搜狐源昨收由供应商变动额推得，已在上游做一致性检查。 |
| `universe_snapshot_date`, `in_security_snapshot` | `date32`, `bool` | 取 `trade_date` 当日或之前最近一期证券快照，同期按行情代码关联。覆盖该交易所且在快照中取 `True`，覆盖但缺代码取 `False`，无快照或交易所未覆盖取空。`False` 只表示快照未收录。 |
| `industry_snapshot_date`, `industry_update_date`, `industry_raw`, `industry_broad_code` | `date32`, `date32`, `string`, `string` | 取 `trade_date` 当日或之前最近一期行业快照，无对应代码就留空。行业记录要求 `update_date <= industry_snapshot_date`，大类沿用项目的证监会行业映射。 |

`available_date` 是日线和关联快照的共同研究可用边界。首期快照以前，以及未覆盖的北交所，两类快照日期均为空。这个边界按本地档案的 `asof_date` 推定，历史供应商到达时刻和后续修订版本未独立归档。收益使用一日行情涨跌幅口径，适用于本阶段的核验。复权价格序列、跨期总收益和执行约束另行定义。

这一阶段保留原始行、停牌记录和缺值，也保留停牌与真实缺档的区别。截面去极值、缺失插补、标准化、股票池与未来收益标签留到明确特征及回测口径后再设定。已有 `config/preprocessing.yaml` 服务于旧数据湖的因子与标签管线。 [既有因子设置](../../../config/preprocessing.yaml)

## 全量核验结果

| 数据源 | 日线行数 | 有成交 | 有成交且换手缺失 | 有成交且昨收或涨跌幅缺失 | 有成交且涨跌幅与昨收不一致 |
|---|---:|---:|---:|---:|---:|
| 冻结 BaoStock 历史 | 15,973,977 | 15,431,327 | 0 | 0 | 3 |
| BaoStock 全市场增量 | 182,846 | 182,562 | 0 | 0 | 0 |
| 搜狐北交所 | 272,081 | 272,081 | 712 | 13,664 | 0 |
| 北交所分钟线聚合补录 | 7 | 0 | 0 | 0 | 0 |
| 合计 | 16,428,911 | 15,885,970 | 712 | 13,664 | 3 |

- **价格与收益。** 4 行 OHLC 未通过结构校验。15,872,303 行生成 `return_1d`，3 行成交记录因原涨跌幅与昨收不一致而保留空收益。对应 `sz.001965` 的 2017-12-25，以及 `sh.689009` 的 2020-10-29 和 2020-11-02。原值仍可查。
- **时间与连续性。** 全量校验日线次一开市日和快照日期。1 行换码空报标记为非代表记录，36 行的上一次连续证券观测与本次之间有缺失交易日。北交所转板前分钟线补录的 7 行都是零成交。
- **快照覆盖。** 274,802 行无法判定证券快照成员身份，其中 272,088 行为北交所，其余是 2006 年首期证券快照之前的沪深数据。另有 7,217 行的代码未出现在对应沪深快照内。16,063,380 行有可映射的证监会行业大类。 分年及分市场核验（本地归档）<!-- local-artifact: data/processed/daily_pit_v1/manifest.json -->

## 复现与读数

在 `A-Share/` 的开发环境运行以下命令。构建核对清单内的日线和快照哈希，记录交易日历的哈希，并生成年度 Parquet 与 `manifest.json`。`manifest.json` 在各分区落盘后发布。重新构建时指定新的 `--output` 目录。

```bash
python -m quant_research.daily_pit
```

按次一开市日读取一个实际截面。2026-11-25 浦发银行 `sh.600000` 的收盘价为 10.67 元，成交 71,758,061 股，换手比例为 0.002155，次日可用。

```python
from datetime import date

import pyarrow.dataset as ds

panel = ds.dataset("data/processed/daily_pit_v1/daily", format="parquet", partitioning="hive")
snapshot = panel.to_table(
    filter=(ds.field("year") == 2026)
    & (ds.field("available_date") == date(2026, 11, 26))
    & ds.field("canonical_security_day"),
    columns=["instrument_id", "trade_date", "close", "volume", "turnover_ratio", "return_1d"],
)
```
