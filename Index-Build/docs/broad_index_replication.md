# 四只宽基指数的复现试跑

沿用中证1000的做法，用回放成分重合度和价格、全收益年化跟踪误差验收。这里将“中证50”按中证A50（930050）处理。 [中证1000改进过程](csi1000_replication.md) · [中证A50编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/930050_Index_Methodology_cn.pdf)

## 从名单到收益

1. **校验权重归档。** 对照指数代码、观测日、唯一证券数和权重合计。改码前后记录对应同一证券且权重相同才去重。收盘快照从下一交易日更新持仓。 归档验收记录（本地路径 `Index-Build/data/broad_v1/snapshot_audit.csv`） · [DoltHub数据源](https://www.dolthub.com/repositories/chenditc/investment_data) · [FTShare权重源](https://market.ft.tech/gateway/api/v1/market/data/index/index_weight_summary?index_code=930050)
2. **按生效日补换样。** 用最近的调样前名单增删公告中的证券，并用后续快照核对。中证800合并沪深300和中证500，跨两者迁移的证券仍留在中证800。共有 28 个同日观测同时具备三个指数的完整名单，合并结果全部与中证800逐只一致。 [中证800编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000906_Index_Methodology_cn.pdf) · [定期调样核对](../reports/broad_replay_final/review_checks.csv) · [中证800并集核对](../reports/broad_replay_final/csi800_union_checks.csv)
3. **继承权重并逐日估值。** 留任股沿用已漂移的持仓，新成分以历史股本估权。调样后的收益由个股原始价格、复权收益及已核实的分红、送转、并购计算。价格指数单独核对现金除息口径。 [中证计算与维护细则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf)

## 中证A50的权重修正

2026-06-15 调样时，本地流通股本将中国石油估到 **9.67%**。采用调样前 2026-05-29 中证800的 `收盘权重 ÷ 原始收盘价` 推算相对股本后，估计权重降至 **1.12%**，当日归档收盘权重为 **1.23%**。50 只成分中有 48 只可用这一方法估算，另外两只仍用历史本地股本。单股 10%、前五大 40% 的上限在估算调样权重时施加。调样日全收益偏差从 **−24.56** 降至 **+0.51 个基点**。 [中证A50权重规则](https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-01-28/561230_20260128_6QJO.pdf) · [权重参考日](../reports/broad_replay_final/a50_weight_reference.csv)

美的集团和格力电器的分红公告同时披露了实际派发额和按总股本折算的除息金额。用折算值核对行情前收参考价后，中证A50在 2026-06-29 的价格日收益偏差由 **18.14 个基点**降到约 **−0.01 个基点**。 [美的集团公告](https://static.cninfo.com.cn/finalpage/2026-06-23/1225381921.PDF) · [格力电器公告](https://disc.static.szse.cn/disc/disk03/finalpage/2024-08-22/c84356cf-fd90-451a-a34a-85e412548a08.PDF) · [除息核对](../reports/broad_replay_final/cash_reference_checks.csv)

## 验收结果

每只指数从其首份完整权重快照收盘起算，统一回放到 2026-11-25。共同区间从 2026-02-27 收盘起算，共 182 个日收益。重合度按定期调样生效日的回放名单计算，以生效日或最近调样后完整快照为对照，逐期结果中保留对照日期。 [同区间对比](../PROJECT.md#其他宽基的试跑) · [全区间及同区间指标](../reports/broad_replay_final/metrics.csv) · [逐期成分重合](../reports/broad_replay_final/review_overlap.csv)

| 指数 | 起始收盘 | 日收益数 | 核对调样次数 | 平均成分重合度 | 全收益年化跟踪误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| 沪深300 | 2023-12-01 | 721 | 6 | 95.61% → 100% | 0.177% → 0.086% |
| 中证500 | 2024-01-31 | 679 | 5 | 90.00% → 100% | 0.313% → 0.106% |
| 中证800 | 2024-01-31 | 679 | 5 | 92.98% → 100% | 0.270% → 0.101% |
| 中证A50 | 2026-02-27 | 182 | 1 | 90.00% → 100% | 0.084% → 0.013% |

表中比较归档快照基线和最终回放方案。两组均处理已识别的临时换样，并采用相同的除息修正。四只指数的最终价格年化跟踪误差依次为 0.086%、0.109%、0.102% 和 0.014%。

试跑依赖归档权重和公告。历史快照的首次公开时点和部分调样日的官方开盘权重仍待核实。A50可用权重从 2026 年 2 月开始，试跑只检验了 1 次定期调样。中证800部分月份缺直接权重，期间按持仓漂移和上游公告维护。

## 复跑与结果

从 `Index-Build` 运行。输入整理借用 `A-Share` 环境的 Excel 读取依赖和 `pdftotext`，回放使用 `Index-Build` 环境。

```bash
PYTHONPATH=src ../A-Share/.venv/bin/python -m index_build.broad_inputs
.venv/bin/python -m index_build.broad_replay --output reports/broad_replay_rerun
```

[净值曲线](../reports/broad_replay_final/comparison.png) · 逐日收益（本地路径 `Index-Build/reports/broad_replay_final/daily.csv`） · 逐次目标权重（本地路径 `Index-Build/reports/broad_replay_final/target_weights.parquet`） · 输入清单（本地路径 `Index-Build/reports/broad_replay_final/manifest.json`）
