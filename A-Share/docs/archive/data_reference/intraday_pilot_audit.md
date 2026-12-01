> 历史资料，仅用于追溯旧研究；当前设置与结论以项目根目录的 PROJECT.md 为准。

# A 股分钟线与 Level-2 样本数据验收

2026-11-25 的样本核验记录。分钟样本用于检查时段、量价字段和历史证券覆盖。当时用于对账的沪深日线来自截至 2026-09-30 的历史湖。新研究的日频版本和可用时间见项目记录。 [项目记录](../../../PROJECT.md)

## 候选来源与实测结果

| 来源 | 可用数据 | 适用范围 |
|---|---|---|
| [OpenFinMind stock_dataset](https://huggingface.co/datasets/OpenFinMind/stock_dataset) | 2000–2024 年 1、5、15、30、60 分钟 CSV。固定提交中 2024 年 1 分钟目录有 5,165 个文件，14.57 GB。另有 Qlib 日频 provider 和中证指数成员区间。 | 无登录可下载。分钟文件覆盖与历史在市股票池存在偏差，具体见下节。发布页未标明分钟数据的清晰授权或逐文件复权口径。 |
| [venvoo Level-2 ModelScope](https://www.modelscope.cn/datasets/venvoo/china-a-share-l2-level2-limit-order-book-tick-data) · [Hugging Face 说明](https://huggingface.co/datasets/venvoo/china-a-share-l2-level2-limit-order-book-tick-data) | 十档行情快照、逐笔委托、逐笔成交。实读 ModelScope 清单覆盖 2017-01-03 至 2026-11-23 的 2,400 个交易日。Hugging Face 页面另列至 11-24，实测该日行情在 ModelScope 返回 404，Hugging Face 下载需访问批准。 | ModelScope 已实测可无登录按行组读取。发布方许可适用于学术和非商业研究，底层行情权利仍归原权利人。 |
| [BaoStock](https://baostock.com/) · [K 线接口字段](https://github.com/zxygithub/baostock/blob/master/docs/pythonAPI.md) | 日频及 5、15、30、60 分钟。分钟线接口提供 OHLC、量额，日线另有换手率和历史交易状态。 | 现有日频字段适合对账。当前环境连接公开 API 的 TCP 端口被拒绝，分钟线尚未实拉。 |
| [AKShare 东方财富行情](https://akshare.akfamily.xyz/data/stock/stock_quote.html) | 文档所列 1 分钟接口覆盖最近 5 个交易日，其他分钟周期可返回供应商换手率。盘口报价接口取当前快照。 | 可用于近期抽检或向前存档。 |
| [Microsoft Qlib](https://github.com/microsoft/qlib#data-preparation) · [上交所历史数据产品](https://www.sseinfo.com/services/assortment/market/hqywwd/wdcpsms/c/10782125/files/f2ba70dea74a4323bf13b76fffce0e40.pdf) | Qlib 官方文档标注官方数据暂不可用。上交所历史产品明列快照、逐笔及 K 线。 | Qlib 适合作为数据处理框架参考。需要授权或独立校验时，交易所产品可作为候选。 |

## 2024 年 1 分钟样本

按四个沪深板块抽样，并加入基准个股、新进入和退出快照的证券，共 60 只。稳定组按首末快照共同在市抽取，样本仅用于字段和覆盖核验。公开源有 47 只、2,325,840 条分钟线，横跨 242 个交易日。按本地日线判断应交易的 10,985 个证券日中，共匹配 9,691 个，覆盖 88.2%。缺失的 1,294 个证券日中，1,083 个来自整只证券无档，另有 `sh.600070` 一只股票文件存在却少了 211 个交易日。

2024 年 51 期周快照的沪深股票并集为 5,171 只，公开目录有 5,113 只具备至少一个文件。首期 5,096 只中有档 5,038 只。末期 5,119 只中有档 5,113 只。首期出现、末期消失的 **52 只全部缺档**，末期新出现的 **75 只全部有档**。完整的文件覆盖率会掩盖这种与存续状态相关的缺失。 [固定提交数据卡](https://huggingface.co/datasets/OpenFinMind/stock_dataset/tree/51f2e1ea9c53fa9a8c47412724ff18559440521d) · 本地覆盖表（本地归档）<!-- local-artifact: data/intraday_pilot/weekly_inventory_coverage.csv -->

| 检查 | 实测 |
|---|---|
| 键与时段 | `(instrument_id, bar_end_at)` 无重复，所有已采样证券日均有 240 个时点，时区为 `Asia/Shanghai`，上午 09:31–11:30，下午 13:01–15:00。 |
| 价格 | 9,691 个匹配证券日的收盘价全部与未复权日线一致。开、高、低在一分钱容差内分别匹配 9,636、8,089、8,354 日。使用极值敏感因子前应核查分钟源的高低口径。 |
| 量额 | 成交量按手保留，另提供乘 100 后的估计股数，股数比值中位数为 1.0000。成交额为人民币元。两日量额偏差均超过 1%，最大约 14.8%，均为 `sz.301183`。样本另有 57,360 条零成交量 bar。 |
| 换手率 | 对账表有 10,987 个非空日换手率观察，字段 `daily_turn_pct`，按下一交易日可用。分钟 CSV 没有换手率。分钟换手可在取得时点流通股本后计算为每分钟成交股数除以有效流通股数。 |

原始 CSV、SHA-256、标准化 Parquet、证券日对账表及来源清单均在 `data/intraday_pilot/`。盘中研究以 bar 结束时间为信息最早可用边界，并给数据送达和订单执行留出延迟。历史文件没有记录实际发布时刻或修订版本。对账表的日频字段应按 `daily_available_date` 生效。 分钟数据（本地归档）<!-- local-artifact: data/intraday_pilot/bars_1min_2024.parquet --> · 量价对账（本地归档）<!-- local-artifact: data/intraday_pilot/daily_reconciliation_2024.parquet --> · 来源清单（本地归档）<!-- local-artifact: data/intraday_pilot/minute_source_manifest_2024.csv -->

## Level-2 实读

用 ModelScope 对 2024-01-02 的 `000001.SZ` 和 `600519.SH` 提取 9,816 条十档快照、135,236 条委托消息和 105,656 条成交文件消息。三份全市场源文件共约 3.57 GB，依据 `wind_code` 的 Parquet 行组统计命中了约 122 MB 的压缩列块。落盘样本保留原字段，来源清单记录对象路径、ETag、行组和文件 SHA-256。 Level-2 样本及清单（本地归档）<!-- local-artifact: data/intraday_pilot/level2/sample_manifest.json -->

投影读取当日全市场三种消息的 `wind_code` 列，按 2024-01-02 已生效的 2023-12-29 周快照核对。快照流覆盖 5,095/5,095 只沪深股票，委托与成交文件分别覆盖 5,088/5,095 只，余下 7 只在本地日线均标记停牌。52 只年内退出快照的证券全部出现在行情流，49 只出现在两类逐笔文件。以上是单日证券级出现情况，逐日覆盖和时段完整性仍需复核。 逐流证券覆盖表（本地归档）<!-- local-artifact: data/intraday_pilot/level2/20240102_stream_security_coverage.csv -->

两只股票最后一笔快照的成交价原值除以 10,000 后与该日日线收盘价一致，快照累计量与日线成交股数一致。平安银行的成交文件含 23,509 条深圳撤单消息。剔除撤单后，两个逐笔样本聚合出的日 OHLC 和成交股数均与本地日线一致。贵州茅台当日的分钟档案最高价为 1,716.00 元，逐笔与日线均为 1,718.19 元。贵州茅台最后一笔快照标记为 15:00:03，包含了最终收盘结果。聚合时需按交易所和历史版本解码状态、撤单、价格单位和收盘集合竞价，保留事件时间与数据可用时间。 [Level-2 字段与口径](https://huggingface.co/datasets/venvoo/china-a-share-l2-level2-limit-order-book-tick-data)

## 复现与研究衔接

在已安装项目依赖的环境中，从 `A-Share/` 运行以下命令。Level-2 样本使用 `fsspec` 与 `aiohttp` 的 HTTP 读取支持。

```bash
PYTHONPATH=src python scripts/build_intraday_pilot.py
python -m pip install 'fsspec[http]'
python scripts/sample_level2_archive.py
```
