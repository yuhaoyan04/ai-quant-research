> 历史资料，仅用于追溯旧研究；当前设置与结论以项目根目录的 PROJECT.md 为准。

# A 股历史日频数据集

研究数据位于 `data/a_share_full/`。日频主表从 2006 年首个交易日起按年分区，历史行来自仓库冻结的 BaoStock 湖，2026 年 10 月起使用 BaoStock 的按日全市场接口。北交所从 2021 年开市日起另行回填，并在日频主表保留来源。 [BaoStock 更新接口](https://www.baostock.com/mainContent?file=localdatafactorInfo.md) · [北交所历史代码说明](https://www.bse.cn/important_news/200026735.html)

本次日频交付覆盖 **2006-01-04 至 2026-11-25**，共 **5,075 个交易日、16,428,911 行、5,888 个历史证券代码**。截至最后一日，沪市 2,319 个、深市 2,905 个、北交所 356 个。日线 Parquet 合计约 1.32 GiB。冻结数据和新接口的重叠期匹配 15,669 个证券日，OHLC、成交股数、成交额、换手率及交易状态一致。 日线版本清单（本地归档）<!-- local-artifact: data/a_share_full/daily_manifest.json --> · 重叠期对账（本地归档）<!-- local-artifact: data/a_share_full/daily_overlap_audit.parquet -->

| 数据 | 文件 | 主键与时间口径 |
|---|---|---|
| 日线 | `daily/year=YYYY/data.parquet` | `(instrument_id, trade_date)`。OHLC、昨收、成交股数、成交额、换手率、涨跌幅、交易和 ST 状态、估值、`vwap_est`、`float_shares_est`、数据源和质量标记。`available_date` 为下一开市日。 |
| 日线覆盖 | `daily_manifest.json`、`daily_coverage.csv`、`daily_overlap_audit.parquet` | 按年度记录行数、文件哈希和字段缺失量，按日记录沪深北证券数。重叠期对账保留两道 BaoStock 接口的差异。 |
| 历史参考 | `calendar.parquet`、`security_snapshot.parquet`、`industry_snapshot_baostock.parquet`、`benchmark_indices.parquet` | 历史证券快照和证监会行业快照含 `asof_date`，并入研究面板时按当时可用的最近一期查询。指数包括中证 300、500、1000。 |
| 北交所 | `bse_security_reference.csv`、`bse_source_coverage.csv` | 取当前名单与冻结历史库存的并集，并用可得上市日截断。已知历史退出、代码和覆盖缺口保留。 |
| 尾盘十档盘口 | `book/date=YYYYMMDD/data.parquet` | `(instrument_id, trade_date, snapshot_type)`。每个有效时窗取最后一条真实快照，保留 `event_at`、十档买卖价量、累计成交、成交笔数、点差及深度失衡。 |
| 盘口原档目录 | `book_archive_manifest.parquet`、`book_coverage.csv` | ModelScope 的 2,400 个交易日转换清单，日期从 2017-01-03 至 2026-11-23。该清单记录档案覆盖和数据体积，本地盘口覆盖取 `book/` 实际分区。 |
| 当日五档盘口 | `latest_five_level/date=20261125/data.parquet` | 腾讯行情同日的最后发布报价，共 5,580 只。盘口数量保留供应商手数，`quote_at` 保存供应商时间。 |
| 复权事件 | `adjustment_events.parquet`、`adjustment_events_source.json` | 沪深 `(instrument_id, effective_date)`。包含供应商复权因子和来源归档哈希，前复权因子锚定于源快照时点。 |

沪深主链使用不复权价格，`volume` 单位为股，`amount` 单位为元，`turn` 和 `pct_chg` 的单位为百分数。`vwap_est` 等于成交额除以成交量，`float_shares_est` 根据成交量和换手率反推，可受供应商舍入和换手定义影响。北交所搜狐日线的成交量由成交手数乘以 100，精度为一手，交易状态由有无成交推断。历史北交所日频 ST 状态和估值未完整获取。`833874` 和 `833994` 转板前的日线只补得 1 日及 6 日分时聚合。逐证券的开始日、结束日和补录状态见覆盖表。 [北交所当前名单](https://www.lvzen.top/bse-market.php) · [历史覆盖目录](https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv) · [搜狐日线样例](https://q.stock.sohu.com/hisHq?code=cn_920856&start=20211115&end=20261125&stat=1&order=D&period=d&rt=jsonp)

沪深的 `instrument_id` 为当时的行情代码。中航电测在 2025-02-17 切换为中航成飞，`sz.300114` 和 `sz.302132` 使用同一 `security_id`。北交所使用供应商连续历史的证券标识，未证实的旧交易代码留空。缺失盘口、ST、估值和换手均保留空值。 [中航成飞代码变更](https://www.cnindex.com.cn/zh_information/notices_news/2025/202502/P020250212310734081331.pdf) · [北交所代码切换公告](https://www.bse.cn/important_news/200026735.html)

盘口 `pre_close` 时窗为北京时间 14:55 至 14:56:59.999，`last` 时窗为 14:57 至 15:05。收盘集合竞价结果可能晚于 15:00，模型应以对应 `event_at` 和数据到达时间为边界。窗口内没有证券快照时保留缺失。公开 Level-2 档案从 2017 年起，2006–2016 年未找到可公开批量下载且覆盖沪深两市的逐日盘口。发布方将使用范围限定为学术及非商业研究。 [Level-2 档案说明与许可](https://huggingface.co/datasets/venvoo/china-a-share-l2-level2-limit-order-book-tick-data) · [上交所历史行情产品](https://www.sseinfo.com/services/assortment/market/hqywwd/wdcpsms/c/10782125/files/f2ba70dea74a4323bf13b76fffce0e40.pdf)

本地十档盘口已物化 2017-01-03、2024-01-02、2026-11-23 三个全市场截面。2026-11-23 的 5,213 只正常交易沪深证券全部有尾盘快照，快照最新价均与日线收盘价一致。2026-11-25 的五档快照覆盖当日日线中的 5,580 个证券代码，有效双边一档报价 5,264 只。该日正常交易的 5,216 只沪深证券及北交所 356 只证券的 OHLC 与腾讯报价一致。 本地十档覆盖（本地归档）<!-- local-artifact: data/a_share_full/book_coverage.csv --> · 五档来源清单（本地归档）<!-- local-artifact: data/a_share_full/latest_five_level/date=20261125/source.json -->

日线与盘口用 `instrument_id` 和 `trade_date` 左连接，再选取 `snapshot_type`。历史盘口缺失时保留左表行。使用 `available_date` 从决策日向后筛选日频字段，可避免收盘后才观测到的信息参与同一根 K 线的模拟成交。

## 复现

从工作区进入 `A-Share/`，激活 [项目开发环境](../../../README.md#开发环境) 后执行。BaoStock 按日接口使用 0.9.4 版本实测。采集脚本复用原始分区并逐日保存，盘口构建按源清单处理，当天的大文件用于临时计算，输出只保留时点截面与来源记录。

```bash
PYTHONPATH=src python scripts/refresh_a_share_daily.py --start 2026-09-25 --end 2026-11-25
PYTHONPATH=src python scripts/refresh_a_share_daily.py --start 2026-09-25 --end 2026-11-25 --per-security
PYTHONPATH=src python scripts/refresh_bse_daily.py --end 2026-11-25
PYTHONPATH=src python scripts/refresh_bse_daily.py --end 2026-11-25 --minute-fallback
PYTHONPATH=src python scripts/refresh_bse_daily.py --end 2026-11-25 --retry-missing
PYTHONPATH=src python scripts/build_a_share_daily.py --end 2026-11-25
python scripts/capture_a_share_l1.py --date 2026-11-25
python scripts/build_a_share_book.py --dates 2017-01-03 2024-01-02 2026-11-23
```

五档报价采集适用于腾讯仍发布该日报价时，已保存原始响应及哈希。51,585 条复权事件来自 `FREE_DATA_v0` 的 `a-share-raw-v0.tar` 中 `raw/adj_factors/*.parquet`，有效日为 2010-01-06 至 2026-09-24。 [腾讯同日报价样例](https://qt.gtimg.cn/q=sh600519,sz000001,bj920856) · [复权因子归档](https://github.com/noblechang/a-share-data/releases/tag/FREE_DATA_v0)

按年份或日期增补盘口可用 `--start`、`--end`，既有分区验证哈希后自动跳过。完整公开档案的三种流合计约 6.48 TB，其中日频盘口构建所用的行情流合计约 2.05 TB。起止日期、落盘交易日和缺口应以本地清单为准。 [ModelScope 档案](https://www.modelscope.cn/datasets/venvoo/china-a-share-l2-level2-limit-order-book-tick-data)
