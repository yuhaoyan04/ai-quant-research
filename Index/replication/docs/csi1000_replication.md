# 中证1000复现与验收

**长期回放已覆盖 2,933 / 2,933 个交易日。** 以 2014-10-31 收盘为基点，至 2026-11-25，价格和全收益的年化跟踪误差均约为 **0.19%**。下文保留近期独立选样实验，并记录长期回放的缺口修复。 [长期回放验收](#长期回放与13个缺失交易日)

使用本地沪深 A 股日线、历史股本和调样归档，对照官方价格指数 `000852` 和全收益指数 `H00852`。主区间为 2023-12-11 至 2026-11-25，共 716 个交易日、6 次定期调样。另列最后两期的 229 个交易日检查近期表现。

- **成分重合度** = `|复现名单 ∩ 官方名单| / 1,000`。按定期调样生效日比较，再对各期取平均。
- **年化跟踪误差** = `std(复现日收益 − 官方日收益) × √252`。价格和全收益分别计算。
- **验收门槛**为平均重合度 ≥ 95%，且两种口径的跟踪误差均 ≤ 1%。

## 改进步骤

| 步骤 | 成分重合度 | 年化跟踪误差（价格 / 全收益） | 验收 |
| --- | ---: | ---: | --- |
| 1. 上一版独立选样 | 85.15% | 2.31% / 2.31% | 未通过 |
| 2. 将独立选样的预热期从 2023 年前移至 2018 年 | 87.68% | 2.29% / 2.29% | 未通过 |
| 3. 用已核对的沪深300名单构建中证800排除池 | 87.93% | 2.30% / 2.30% | 未通过 |
| 4. 加入从 2015 年开始的中证500调样公告 | 88.52% | 2.89% / 2.89% | 未通过 |
| 5. 用调样前的中证1000名单初始化缓冲 | 93.32% | 2.67% / 2.67% | 未通过 |
| 6. 继承入选留任股的相对股本 | 93.32% | 1.77% / 1.77% | 未通过 |
| 7. 回放已核对的官方调样名单，仍用本地股本估权 | 100.00% | 1.75% / 1.75% | 仅成分通过 |
| 8. 回放官方调样名单并继承留任股股本 | 100.00% | 0.50% / 0.50% | 通过 |
| 9. 增加月末收盘权重锚点 | 100.00% | **0.17% / 0.17%** | **通过** |

步骤 1–2 使用本地行情、股本和公开规则自主选样。步骤 3–6 加入上游公告或调样前的中证1000归档，仍自行生成当期名单。步骤 7–9 直接使用本地已核对的当期官方名单，表中的 100% 衡量历史回放的一致性。 [全期及分段验收表](../reports/csi1000_acceptance/acceptance.csv) · [收益曲线](../reports/csi1000_acceptance/comparison.png)

## 名单怎样改进

`沪深合资格证券 → 排除中证800及近一年日均总市值前300 → 按日均成交额筛选 → 用日均总市值和老成分缓冲选出1,000只`。 [中证1000编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/20231208175402-000852_Index_Methodology_cn.pdf)

中证800由沪深300与中证500组成。从本地 PDF 和工作簿提取中证500的 **22 期**调入调出公告，从各期生效日开始顺序维护名单，证据未覆盖的席位继续按公开规则估算。公告起点从 2023 年前移到 2015 年后，每期被自编中证500错误排除的官方中证1000成分由约 **19 只降至 8 只**。用 2026-10-30 的完整中证500名单作事后抽查，推断仍在样本的 470 只中有 464 只吻合。相较只使用沪深300归档，这一步的收益跟踪误差上升，因此仍以两个指标共同判断。 [中证500与中证800编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000905_Index_Methodology_cn.pdf) · [逐期漏选归因](../reports/csi1000_acceptance/review_metrics.csv) · 中证500事后抽查（本地路径 `Index/replication/reports/csi1000_acceptance/csi500_october_check.csv`）

步骤 6 平均每期漏选约 **67 只**，其中 **56 只**是官方新进入的股票，约 **11 只**是留任股。最后两期平均重合 **92.70%**，跟踪误差 **2.58%**。下一轮优先检查新进入证券的历史总市值、成交额排名和中证500暂缺席位。 逐股选样对照（本地路径 `Index/replication/reports/csi1000_acceptance/review_decisions.parquet`）

## 权重怎样改进

1. 用调样前已归档的收盘权重和原始收盘价计算留任股的相对股本 `qᵢ ∝ wᵢ / Pᵢ`，沿用到生效前并处理可核实的送转和配股。
2. 新成分用本地流通股本靠档，再按留任股的中位比例统一尺度。用 `wᵢ = Pᵢqᵢ / ΣⱼPⱼqⱼ` 计算篮子权重。月末快照从下一交易日开始更新持仓。

在 2026-06-15 的完整收盘快照上，900 只留任股的逐股绝对权重差之和由 **23.67 降至 4.90 个百分点**。100 只新成分仍有 **3.17 个百分点**的绝对差，下一轮优先核对其自由流通股本。加入月末快照、调样时仍统一用本地股本的对照组，跟踪误差为 **0.48%**。同时继承留任股股本后，38 个收盘快照平均重合 **999.2 只**，全期价格累计收益相差 **−0.16 个百分点**。调样日开盘权重仍为估计，归档文件的对外可用时点待核实。 [中证计算与维护细则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf) · [6月15日逐组权重核对](../reports/csi1000_acceptance/june_review_weight_metrics.csv)

## 长期回放与13个缺失交易日

1. **补两次临时调样。** 旧回放在 2024-08-13 仍持有中银绒业，缺价后停算至 8 月末。中证原公告及附件确认，8 月 7 日中科蓝讯替换中银绒业，8 月 26 日联瑞新材替换广汇汽车。按公告生效日换样，8 月末成分与快照逐只一致。 [8月5日公告](https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=15342) · [8月22日公告](https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=15357) · 换样核对（本地路径 `Index/replication/reports/csi1000_history_verified/temporary_event_checks.csv`）
2. **检验退市估值的影响。** 采用指数维护规则中的最低价 `0.00001 元`重建退出估值。损失为 `退出前权重 × (最低价 / 最后估值价 − 1)`，在生效日入账，随后按新篮子计当日收益。采用该估值后，两次生效日的全收益差分别约为 −0.02 和 +0.19 个基点。原先缺失的 13 天全部由个股重算，最大单日全收益偏差约 **0.19 个基点**。 [指数维护规则](https://oss-ch.csindex.com.cn/notice/20230908165124-%E3%80%8A%E4%B8%AD%E8%AF%81%E6%8C%87%E6%95%B0%E6%9C%89%E9%99%90%E5%85%AC%E5%8F%B8%E8%82%A1%E7%A5%A8%E6%8C%87%E6%95%B0%E8%AE%A1%E7%AE%97%E4%B8%8E%E7%BB%B4%E6%8A%A4%E7%BB%86%E5%88%99%E3%80%8B.pdf) · 恢复的日收益（本地路径 `Index/replication/reports/csi1000_history_verified/recovered_sessions.csv`）
3. **在定期调样生效日切换篮子。** 以归档收盘权重为锚点，下一个交易日起生效。调样时，留任股权重随已发生的个股收益漂移，新成分按历史流通股本靠档估权。保留除权、除息和停牌的处理记录。从初始净值 100 连续累计，官方日收益用于对照。 逐日净值（本地路径 `Index/replication/reports/csi1000_history_verified/daily.csv`） · 逐次目标权重（本地路径 `Index/replication/reports/csi1000_history_verified/target_weights.parquet`）

| 全历史方案 | 日收益覆盖 | 21 个已核对调样日平均重合度 | 年化跟踪误差（价格 / 全收益） |
| --- | ---: | ---: | ---: |
| 权重快照 + 两次临时调样 | 2,933 / 2,933 | 90.00% | 0.32% / 0.32% |
| 再加入已核对的定期调样 | **2,933 / 2,933** | **100.00%** | **0.19% / 0.19%** |

第二组全收益日均绝对偏差为 **0.35 个基点**，期末累计收益差约 **+0.66 个百分点**。21 期的 100% 表示官方名单回放一致。24 次定期调样中，2014-12-15 和 2015-06-15 缺中证1000专属附件，2022-06-13 的公告回放与月末名单仍差一只。历史生效日的精确官方开盘权重，以及部分归档的发布时间，仍待核实。回放按理论指数估值，未模拟实际成交或费用。 [长期验收表](../reports/csi1000_history_verified/acceptance.csv) · 定期调样覆盖（本地路径 `Index/replication/reports/csi1000_history_verified/regular_review_coverage.csv`） · [长期净值曲线](../reports/csi1000_history_verified/comparison.png)

## 复跑

从 `Index/replication` 运行。公告提取使用统一环境的 Excel 读取依赖和系统的 `pdftotext`。传入新输出路径即可复跑，原始归档保留在 `Index/enhancement`。

```bash
../.venv/bin/python -m index_build.csi500_announcements --output /tmp/csi500_changes.csv
../.venv/bin/python -m index_build.csi1000_upstream --events /tmp/csi500_changes.csv --output reports/csi1000_acceptance_rerun
# 长期事件回放
../.venv/bin/python -m index_build.csi1000_history --output reports/csi1000_history_rerun
```

逐期持仓（本地路径 `Index/replication/reports/csi1000_acceptance/baskets.parquet`） · 输入及哈希（本地路径 `Index/replication/reports/csi1000_acceptance/manifest.json`）
