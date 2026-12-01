# A 股指数复现

## 中证1000官网权重回放

2026-11-27 直接从中证指数官网下载样本列表和收盘权重。权重表日期为 **2026-10-30**，成分表日期为 **2026-11-27**，两表均为 1,000 只且名单一致。原始权重合计为 **99.992%**，归一化后建仓。 [官网权重](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/closeweight/000852closeweight.xls) · [官网样本列表](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/file/autofile/cons/000852cons.xls) · 下载记录（本地路径 `Index/replication/data/official_csi1000_20261127/source.json`）

两份快照之间沿用同一股票池，从 10 月 30 日收盘权重起算，用本地原始收盘价、除权除息参考价与公司行动维护权重。用同日起点 100 累计净值，对照官方价格指数 `000852` 和全收益指数 `H00852`。截至 11 月 25 日覆盖 **18 个交易日**。两种口径的年化跟踪误差均约 **0.0052%**，最大单日差均小于 **0.08 个基点**。该结果覆盖一个未跨定期换样的短区间，官网公开入口本次只取得一个权重日期。 逐日净值（本地路径 `Index/replication/reports/csi1000_official_20261127/daily.csv`） · [跟踪误差](reports/csi1000_official_20261127/metrics.csv) · [净值图](reports/csi1000_official_20261127/comparison.png)

在 `Index/replication` 用已下载并核对的快照复跑。

```bash
../.venv/bin/python -m index_build.csi1000_official --snapshot data/official_csi1000_20261127 \
  --output reports/csi1000_official_rerun
```

## 中证500与沪深300官网权重回放

直接下载两只指数的官网样本表和收盘权重。权重日期为 2026-10-30，成分表日期为 2026-11-27。中证500的 500 只、沪深300的 300 只均逐只一致。两份权重也与本地同日归档逐股一致。以官网权重建仓，使用本地个股行情和公司行动逐日更新，截至 11 月 25 日各覆盖 18 个收益日。 中证500下载记录（本地路径 `Index/replication/data/official_broad_20261127/000905/source.json`） · 沪深300下载记录（本地路径 `Index/replication/data/official_broad_20261127/000300/source.json`）

| 指数 | 官网权重短窗年化误差（价格／全收益） | 历史回放起始收盘 | 名单核对 | 历史年化误差（价格／全收益） | 滚动 63 日／126 日最高值 |
| --- | ---: | --- | --- | ---: | ---: |
| 中证500 | 0.01107%／0.01114% | 2024-01-31 | 5 次，均 500/500 | 0.109%／0.106% | 0.194%／0.170% |
| 沪深300 | 0.00267%／0.00244% | 2023-12-01 | 6 次，均 300/300 | 0.086%／0.086% | 0.213%／0.156% |

历史回放用官方公告确定换样日和调入调出名单。没有生效日权重时，留任股沿用漂移后的权重，新成分用历史股本估权。名单对照优先用调样日快照，其余用最近的完整调样后快照。两个历史区间都通过 **0.5%** 年化误差验收。官网公开权重入口本次仍各返回一个快照日期，其他历史生效日的精确开盘权重待补。 公告核对记录（本地路径 `Index/replication/data/official_broad_20261127/verified_notices.json`） · [中证500短窗净值](reports/official_broad_20261127/000905/comparison.png) · [沪深300短窗净值](reports/official_broad_20261127/000300/comparison.png) · [历史净值](reports/broad_replay_20261127/comparison.png) · [滚动验收](reports/replication_summary_20261127/stability.csv)

## 固定窗口复现

先验收身份与状态，再生成持仓。沪深日线从 **2006-01-04** 开始。按当时交易代码和稳定的 `security_id` 分别核对，15,607,044 个有实际成交的证券日通过主键校验，覆盖 5,522 个证券主体。四组历史改码逐条按公告生效日接续。本轮补入核对表的中航电测 `300114 → 302132` 已在日线中正确接续。 证券身份清单（本地路径 `Index/replication/reports/security_identity_v1/security_registry.csv`） · [改码及出处](config/security_code_links.csv) · 审计结果（本地路径 `Index/replication/reports/security_identity_v1/manifest.json`）

名称快照与日线 ST 标记有 **267,184 个同日差异**，涉及 1,001 只证券。典型例子是快照在 2006 年已经显示“ST人福”，实际风险警示从 2025-12-16 生效。清洗后的输入以 `security_id` 连接历史，使用日频 `is_st` 和可用日期判断状态，名称只保留最新展示值。权重使用核验后的股东名称、主体编号和当时公告股本。 名称与状态对账（本地路径 `Index/replication/reports/security_identity_v1/name_status_disagreements.parquet`） · [人福医药实施日](https://www.sse.com.cn/disclosure/magin/announcement/ssereport/c/c_20251215_10801711.shtml)

1. **固定选样和换样。** 每 6 个月换样，分别用 4 个月与 12 个月作为选样窗口。以 6 月换样为例，4 个月版本在 4 月末截止，计算 1–4 月日均市值和成交额。沪深300、中证500、中证1000分别按公开的规模、流动性和缓冲规则筛选，中证800取沪深300和中证500的并集。历史换样日沿用当时可核实的半年日历。
2. **生成权重。** 用 `原始收盘价 × 按自由流通量靠档的调整股本` 算调整市值，再除以篮子调整市值。已核实的多股类公司按 A 股股本处理。
3. **维护期中变化。** ST 采用日线首次可见状态，按月度日期核查并用上一轮本地备选股补位。终止上市以公告或沪深交易所终止上市名单为依据，和本地最后成交日对账。普通退出用最近有效收盘价，只有明确有依据的停牌退市才使用最低估值。换篮子时按调整后篮子的参考市值衔接净值，实际退出估值变化计入当天收益。若一只股票原权重为 0.2%，退出估值接近零，该事件约使指数下跌 0.2 个百分点。 [指数公司事件规则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf) · [上交所终止上市名单](https://www.sse.com.cn/assortment/stock/list/delisting/) · [深交所终止上市名单](https://www.szse.cn/market/stock/suspend/index.html)

**换样缓冲核对。** 沪深300、中证500、中证1000的新样本优先进入／老样本优先保留的市值排名分别为 240／360、400／600、800／1200。每次定期换样一般不超过 10%。中证1000现有代码把 2023 年 12 月之前的老样本成交额门槛设为前 80%，2023 年 5 月披露的规则已写明前 90%。固定 2023 年 6 月的本地候选池和调仓前持仓，只把老样本门槛放宽到前 90%，与官方重合的成分从 818 只增至 826 只。更早的适用日期仍需核实。 [中证1000历史披露](https://static.cninfo.com.cn/finalpage/2023-05-19/1216852548.PDF) · 官方成分核验归档（本地路径 `Index/replication/reports/csi1000_history_verified/target_weights.parquet`）

首轮对账定位到两个实际缺口。海越股份的双源核验价格补齐中证500和中证800的 48 个收益日，补录行情用于估值，成交额仍按原有来源计算。东方锅炉逐案公告确认 **2008-03-18** 终止上市，汇总名单记录为 03-24。改用公告日期重新生成期中换样，核对后续定期持仓及权重一致，消除 12 个月版本的 3 个缺口。 海越股份价格补录（本地路径 `Index/replication/reports/fixed_window_verified_v2/lookback_04/verified_stock_quotes.csv`） · [东方锅炉逐案公告](https://pdf.dfcfw.com/pdf/H2_AN201202280004324062_1.pdf) · 补录后的换样记录（本地路径 `Index/replication/reports/fixed_window_verified_v2/lookback_12/temporary_replacements.csv`）

两个窗口的全收益都连续至 **2026-11-25**。下表同行使用相同交易日，成分重合度在 2026-10-30 收盘核对。官方归档只用于对照，候选及备选名单由本地数据产生。

| 指数 | 连续收益日 | 年化跟踪误差 4 个月 / 12 个月 | 成分重合度 4 个月 / 12 个月 |
| --- | ---: | ---: | ---: |
| 沪深300 | 4,833 | 1.603% / **1.493%** | 90.7% / **95.3%** |
| 中证500 | 4,826 | 2.611% / **1.846%** | 84.6% / **89.4%** |
| 中证800 | 4,826 | 1.323% / **1.302%** | 91.8% / **93.1%** |
| 中证1000 | 2,943 | 1.710% / **1.589%** | 84.3% / **86.8%** |

12 个月选样、6 个月换样在两项指标上均占优，可作为固定窗口版本的研究基线。四只指数尚未达到 0.5% 验收线，价格口径仍有无法拆分公司行动的日期。沪深300从 2007-01-04 的本地研究持仓起算。中证500、中证800和中证1000按发布日起算。 [同日跟踪误差](reports/fixed_window_verified_v2/paired_tracking_error.csv) · [12 个月净值对照图](reports/fixed_window_verified_v2/lookback_12/nav_comparison.png) · 候选名单（本地路径 `Index/replication/reports/fixed_window_v1/lookback_12/candidate_pools.parquet`） · 各期持仓与权重（本地路径 `Index/replication/reports/fixed_window_v1/lookback_12/reviews.parquet`） · 退出估值影响（本地路径 `Index/replication/reports/fixed_window_verified_v2/lookback_12/exit_impact.csv`）

在 `Index/replication` 按顺序复跑身份审计、选样和估值。新跑的选样已使用正确的东方锅炉日期。

```bash
python -m index_build.security_audit --output reports/security_identity_rerun
python -m index_build.fixed_window --identity-audit reports/security_identity_rerun \
  --delistings data/security_reference/exchange_delistings_20261127.csv \
  --selection-months 4 12 --output reports/fixed_window_rerun
python -m index_build.valuation_repair --from-run reports/fixed_window_rerun \
  --output reports/fixed_window_verified_rerun
```

## 按规则独立构建

研究主线从首期选样开始，用本地个股行情、ST 状态、历次股本和公司行动生成持仓。官方指数和归档成分权重用于事后核对。日线使用 A-Share 的 `daily_qfq_amount_verified_v1`，全市场覆盖 2006-01-04 至 2026-11-25。

1. **选样。** 按历史审核截止日算近一年日均总市值与成交额，依次选沪深300、中证500、中证800和中证1000。中证500剔除本地构建的沪深300样本及市值前 300 名，再剔除剩余股票中成交额后 20%。中证800取前两个篮子的并集。中证1000改为剔除中证800样本及市值前 300 名，再做流动性和市值筛选。定期调样沿用上一期本地持仓应用缓冲。调样日按历史规则在 2013 年切换。 [沪深300规则](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300_Index_Methodology_cn.pdf) · [中证500和中证800规则](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000906_Index_Methodology_cn.pdf) · [中证1000规则](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/20231208175402-000852_Index_Methodology_cn.pdf) · [调样日变更](https://www.sse.com.cn/aboutus/mediacenter/hotandd/c/c_20150912_3987657.shtml)
2. **加权。** `权重 = 前一交易日价格 × 调整股本 ÷ 篮子调整市值`。并行比较流通股本直接加权，以及用流通股本近似自由流通量后按当年规则靠档。例如流通比例 12% 在 2015-06-15 前靠到 20%，之后按 12% 计。实际自由流通量还要扣除符合条件的长期持股。 [靠档调整公告](https://www.sse.com.cn/market/sseindex/diclosure/c/c_20150911_3985130.shtml)
3. **逐日维护。** 定期调样换篮子，期间根据个股行情和除权除息处理滚动估值。中证1000还试跑了四个有公告依据的摘牌事件，按上一轮本地备选排名补位，保留其余股票的调整股本。全收益用除息参考价，价格口径保留现金分红导致的价格下跌。缺价或参考价不可核实时当日留空。自首期累计的净值遇到缺口便停止，后续段各自按 100 起算。图上每段用对应官方水平定位，日表保留各段本地累计值。 [公司事件输入](config/rules_delistings.csv) · [指数样本调整规则](https://www.sse.com.cn/market/sseindex/calculation/c/10765000/files/fa4fc087fde8418d8f86265d511446bd.pdf)

首期审核截止日的研究假设为中证500和中证800使用 **2006-10-31**，中证1000使用 **2014-08-31**。2006 年首轮窗口受本地日线起点限制，首个有报价日已存在的股票按存量股处理。沪深300发布时采用五项指标综合打分，2006 年改为成交额筛选加市值排名。本地缺少 2004–2005 年全市场日线及资格数据，因此本轮从 **2007-01-04** 建立沪深300的独立研究持仓。 [沪深300首发方案](https://big5.sse.com.cn/site/cht/www.sse.com.cn/market/sseindex/diclosure/c/c_20150911_3984891.shtml) · [2006 年修订公告](https://www.szse.cn/disclosure/notice/t20060324_499554.html)

中证A50需要首期到各调样日可用的中证二、三级行业、ESG、互联互通资格，以及用于排序的自由流通市值。本地行业快照无法提供这些历史口径，独立净值待补。其余指数的重点缺口是历史股东持仓、财务与合规筛查、临时换样，以及按历史规则在期内生效的增发等股本变化。 [中证A50规则](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/930050_Index_Methodology_cn.pdf)

### 独立构建结果

四只指数的持仓均推进到 2026-11-25。跟踪误差按有本地估值的日收益计算。重合度使用 2026-10-30 的参考成分。

| 指数 | 本地首期收盘 | 自首期连续全收益至 | 可比较全收益日 | 成分重合度 | 年化全收益跟踪误差（直接加权 / 靠档） |
| --- | --- | --- | ---: | ---: | ---: |
| 沪深300 | 2007-01-04 | 2007-04-27 | 3,952 / 4,833 | 94.0% | 3.89% / 4.02% |
| 中证500 | 2007-01-15 | 2009-05-06 | 4,028 / 4,826 | 87.6% | 1.90% / 1.85% |
| 中证800 | 2007-01-15 | 2007-04-27 | 3,391 / 4,826 | 92.0% | 3.68% / 3.83% |
| 中证1000 | 2014-10-17 | 2024-07-18 | 2,680 / 2,943 | 85.7% | 1.61% / 1.54% |

中证1000的四个退市事件中有三个触发本地换样。摘牌后的下一交易日执行补位，2020 和 2023 年的两次按最后可核实估值退出，2024 年广汇汽车按 0.00001 元做退市估值试验。全收益缺口从 451 日减至 263 日，自首期连续净值从 2020-08-14 延长到 2024-07-18。同一批 2,492 个交易日的年化全收益跟踪误差从 1.574% 降至 1.572%。独立结果仍未通过 0.5% 验收。 [定期调样对照](reports/rules_replay_v1/metrics.csv) · 临时换样记录（本地路径 `Index/replication/reports/rules_replay_v2/temporary_replacements.csv`）

![按规则独立构建的全收益净值与官方指数](reports/rules_replay_v2/nav_comparison.png)

逐日收益（本地路径 `Index/replication/reports/rules_replay_v2/daily.csv`） · 调样持仓（本地路径 `Index/replication/reports/rules_replay_v2/reviews.parquet`） · 成分核对（本地路径 `Index/replication/reports/rules_replay_v2/membership_overlap.csv`） · [跟踪误差](reports/rules_replay_v2/metrics.csv) · 个股估值缺口（本地路径 `Index/replication/reports/rules_replay_v2/valuation_gaps.csv`）

从 `Index/replication` 下运行 `python -m index_build.rules_replay --output reports/rules_replay_rerun` 可重新计算。加 `--regular-only` 可跑定期调样对照组，传入 `--audit-weights` 和 `--audit-month-end-cache` 可同时核对成分。

### 年化误差与累计收益差

- **年化跟踪误差**是日收益差的样本标准差乘 `√252`，反映日偏差的波动。以相同方法换算，年化 0.5% 对应日偏差标准差约 3.15 个基点。
- **累计收益差**从同一个收盘日开始，分别连乘复现和官方的 `1 + 日收益`，再相减并用百分点表示。累计比较按连续区间计算，遇到缺口就结束该段。
- **单日最大偏差**是区间内最大的绝对日收益差。即便累计差相近，两条曲线也可能在个别日期明显分开。

前两轮固定本地成分、调样日期和行情，只改权重。第一轮用前十大无限售股东中已识别的长期股东及关联组估计扣除量。第二轮核对 A 股总股本和无限售 A 股股本，并拆分中信银行及邮储银行混合披露的 A/H 股持股。报告须在调样前可用，只有达到 5% 的已识别集团才扣除并按当期规则靠档，最终覆盖 58 只证券。档案过期或股本无法对账的记录沿用原权重代理。 [中证自由流通量规则](https://www.sse.com.cn/market/sseindex/calculation/c/10779732/files/8d71ca4badf14372a9659d3f7cadbbfc.pdf) · [股东数据](https://data.eastmoney.com/gdfx/search.aspx) · [农业银行年报](https://www.abchina.com/Cn/AboutABC/investor_relations/announcements/a-announcement/202603/P020260330728631829588.pdf) · [工业富联年报](https://static.cninfo.com.cn/finalpage/2026-03-11/1225004420.PDF) · [中信银行一季报](https://dataclouds.cninfo.com.cn/shgonggao/hsomarket/2026/20260429/f7e7e0ab20f349aab213a0b053894e5e.PDF)

下表为全收益。年化误差使用两版相同的可估值交易日。累计收益差取各指数最长连续区间，正值表示复现累计回报较高。

| 指数 | 年化跟踪误差 原版 → 修正后 | 最长连续区间 | 累计收益差 原版 → 修正后（百分点） |
| --- | ---: | --- | ---: |
| 沪深300 | 4.025% → 1.934% | 2019-12-13 至 2025-03-04 | +13.75 → +5.10 |
| 中证500 | 1.851% → 1.861% | 2021-12-10 至 2025-05-26 | +0.51 → +0.23 |
| 中证800 | 3.826% → 1.558% | 2021-12-10 至 2025-03-04 | +8.48 → −1.11 |
| 中证1000 | 1.543% → 1.535% | 2014-10-17 至 2024-07-18 | +7.91 → +7.73 |

2026-10-30，农业银行的复现权重从 5.14% 降至 0.69%，官方为 0.95%。这一版中证500和中证1000各缺约 11.2% 的官方样本权重，约一半绝对权重差来自双方不同的成分。

[第一轮配对误差](reports/rules_replay_v3/paired_tracking_error.csv) · [第二轮配对误差](reports/rules_replay_v4/paired_tracking_error.csv) · 累计收益差明细（本地路径 `Index/replication/reports/rules_replay_v4/continuous_return_differences.csv`） · 权重差明细（本地路径 `Index/replication/reports/rules_replay_v4/weight_comparison_20261030.csv`） · [修正后净值图](reports/rules_replay_v4/nav_comparison.png)

从 `Index/replication` 下运行 `python -m index_build.free_float --exact-a-capital --output reports/rules_float_rerun` 可按本地归档重算。

### 继续压低独立复现误差

1. **核对股东旧称。** 2014 年财报中的“中国石油集团”就是控股股东中国石油天然气集团。补齐历史名称后，先用当时披露的无限售 A 股减去控股股东持股，再按当期规则靠档。以中国石油 2014 年下半年持仓为例，`1619.22 − 1580.34 = 38.88 亿股`，该比例低于当期最低靠档门槛，按 38.88 亿股加权。同时核对了工商银行历史报告中的汇金旧称。 [中国石油三季报](https://static.cninfo.com.cn/finalpage/2014-10-30/1200354164.PDF) · [工商银行三季报](https://www.icbc-ltd.com/SiteCollectionDocuments/ICBC/Resources/ICBCLTD/download/2014/reportOS20141029.pdf) · [名称对照](config/free_float_holder_aliases.csv)
2. **对照 A 股市值排序。** 对股本可对账的多股类公司试用 `A 股收盘价 × A 股总股本` 排名。例如华虹公司审核时有约 17.38 亿股总股本，其中 A 股 4.08 亿股。改用 A 股股本后，2026 年 6 月本地从沪深300分到中证500，与归档成分一致。长停牌入选限制另做对照，本轮它没有改变四个篮子的结果。 [华虹公司一季报](https://static.cninfo.com.cn/finalpage/2026-05-15/1225306129.PDF) · [中证样本调整规则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf) · [选样对照](reports/rules_replay_v5/paired_tracking_error.csv)
3. **按公告处理退市。** 中证1000持有的个股遇到摘牌，按公开日期退出，候选股从上一轮本地备选排名补入。退市整理或主动退市的估值试用最后可核实的收盘价，部分停牌退市试用规则规定的最低估值。 [中证股票指数计算与维护细则](https://oss-ch.csindex.com.cn/notice/20230908165124-%E3%80%8A%E4%B8%AD%E8%AF%81%E6%8C%87%E6%95%B0%E6%9C%89%E9%99%90%E5%85%AC%E5%8F%B8%E8%82%A1%E7%A5%A8%E6%8C%87%E6%95%B0%E8%AE%A1%E7%AE%97%E4%B8%8E%E7%BB%B4%E6%8A%A4%E7%BB%86%E5%88%99%E3%80%8B.pdf) · [摘牌时间与来源](config/rules_delistings_coverage.csv)

下表按各指数与上一版共有的可估值交易日比较**年化全收益跟踪误差**。成分以 2026-10-30 收盘归档核对。两组都修正股东旧称及退市事件，第二组再改市值排序并试验停牌筛查。

| 指数 | 配对日数 | 上一版 | 修正权重与退市 | 再改市值排序 | 成分重合度 上一版 → 改排序 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 沪深300 | 3,952 | 1.934% | 1.545% | 1.543% | 94.0% → 95.7% |
| 中证500 | 4,028 | 1.861% | 1.861% | 1.847% | 87.6% → 90.8% |
| 中证800 | 3,391 | 1.558% | 1.234% | 1.237% | 92.0% → 93.5% |
| 中证1000 | 2,680 | 1.535% | 1.534% | 1.557% | 85.7% → 86.8% |

中国石油的权重修正让沪深300在 2014-12-05 的全收益差从 **+1.102 个百分点**缩到 **−0.044 个百分点**。中证500改排序后成分重合度和跟踪误差均改善，共同最长连续区间的累计收益差由 **+0.23** 扩到 **+1.12 个百分点**。 [同日误差](reports/rules_replay_v8/paired_tracking_error.csv) · 分段累计收益差（本地路径 `Index/replication/reports/rules_replay_v8/continuous_return_differences.csv`） · 成分核对（本地路径 `Index/replication/reports/rules_replay_v8/a_capital_halts_events/membership_overlap.csv`）

中证1000在两组都接通了 **2014-10-17 至 2026-11-25** 的全收益净值，缺口由 263 个交易日降到 0。只修正权重和退市时，14 次根据公告和本地备选股的换样覆盖了 2,943 个全收益交易日。全期年化跟踪误差 **1.580%**，滚动 63／126 日峰值 **2.835%／2.497%**。复现累计收益 **+10.31%**，官方 **+1.83%**，相差 **+8.48 个百分点**。该组价格收益还缺 334 日，主要因为能核实除权参考价，但无法完全拆分个股分红和股本变动。四只指数的独立复现均未通过 0.5% 验收。 逐日收益与净值（本地路径 `Index/replication/reports/rules_replay_v8/events_only/daily.csv`） · 换样明细（本地路径 `Index/replication/reports/rules_replay_v8/events_only/temporary_replacements.csv`） · 估值缺口（本地路径 `Index/replication/reports/rules_replay_v8/events_only/valuation_gaps.csv`）

![修正历史股东和退市事件后的全收益净值与官方对照](reports/rules_replay_v8/events_only/nav_comparison.png)

从 `Index/replication` 下重跑，输入为本地日线、股本与股东缓存，以及公告配置。 输入指纹（本地路径 `Index/replication/reports/rules_replay_v8/manifest.json`）

```bash
python -m index_build.selection_replay \
  --holder-aliases config/free_float_holder_aliases.csv \
  --extended-events config/rules_delistings_coverage.csv \
  --experiments events_only a_capital_halts_events \
  --output reports/rules_replay_v8_rerun
```

### 批量核对历史股东

1. **用主体编号连起旧称。** 从本地篮子的权重及持有期挑出 300 只待核证券，取得 298 只的历史无限售股东档案。仅当同一证券的主体编号能唯一连到已核实的股东组时，才接受此前漏掉的简称或旧称。基础映射扩出 **22 只股票的 35 个历史名称**，包括“神华集团公司”和“武汉钢铁集团公司”。 [股东历史数据](https://data.eastmoney.com/gdfx/search.aspx) · 名称核对明细（本地路径 `Index/replication/reports/rules_replay_v9_control/holder_identity_matches.csv`）
2. **按公告补齐股东身份。** 按可能影响篮子权重的大小排列未识别的大股东，查年报和权益变动公告，补入 49 条控股、国有或长期持股规则。例如广电运通年报确认“广州无线电集团有限公司”是现控股股东的旧称。另试算供应商标注的实控人和同一份报告的一致行动关系。扣除量采用当时已经披露的无限售 **A 股**，同组达到 5% 后再按当期规则靠档。 [广电运通年报](https://disc.static.szse.cn/disc/disk03/finalpage/2024-03-29/5eb5d0ea-82d5-4369-934a-bbc1b5a37628.PDF) · [股东及公告对照](config/free_float_verified_holders.csv) · [两种识别口径的同日结果](reports/rules_replay_v10/paired_tracking_error.csv)
3. **单列股本突变。** 中国石油 2010 年解禁和中国中车 2015 年换股都在下一份定期财报前改变了流通股本。用事件公告的生效日和已披露持股量更新估值。例如中国中车合并后的 229.18 亿 A 股扣掉两家国有股东的 147.86 亿股，剩 81.31 亿股，自由流通比例约 35.48%，靠到 40% 档。另测试对股本能够对账的 A/H、A/B 公司直接按 A 股股本靠档。 [中国石油解禁公告](https://static.cninfo.com.cn/finalpage/2010-11-03/58615846.PDF) · [中国中车换股公告](https://static.cninfo.com.cn/finalpage/2015-06-01/1201085316.PDF) · [股本事件记录](config/free_float_verified_events_followup.csv)
4. **处理期中风险警示。** 人福医药 2025-12-16 被实施 ST，按月度规则在 2026-01-12 调出。中证500从本地候选名单补入圣泉集团，中证800同步更新，中证1000再补该股腾出的位置。中证500的 2026 年年化全收益跟踪误差从 **4.316%** 降到 **4.237%**。 [人福医药公告](https://static.cninfo.com.cn/finalpage/2025-12-13/1224874140.PDF) · [中证样本调整及公司事件规则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf) · 本地换样明细（本地路径 `Index/replication/reports/rules_replay_v14/a_capital_halts_events/temporary_replacements.csv`）

补充映射后，主体编号累计为 **37 只股票找出 53 个历史名称**。以下比较各指数已实测的最低全期年化全收益跟踪误差，每行使用本轮与上轮相同交易日。 补充后的名称明细（本地路径 `Index/replication/reports/rules_replay_v13/holder_identity_matches.csv`）

| 指数 | 配对日数 | 上一轮最低 | 本轮最低 | 63／126 日滚动峰值 | 本轮最低误差对应的方案 |
| --- | ---: | ---: | ---: | ---: | --- |
| 沪深300 | 3,952 | 1.543% | **1.489%** | 5.215%／3.951% | 扩充股东、核实股本事件、按 A 股股本靠档 |
| 中证500 | 4,028 | 1.847% | **1.839%** | 6.098%／4.822% | 按 A 股市值选样并补期中风险警示换样 |
| 中证800 | 3,391 | 1.234% | **1.230%** | 3.980%／2.993% | 基础主体编号与中国石油解禁事件 |
| 中证1000 | 2,943 | 1.580% | **1.569%** | 2.831%／2.500% | 基础主体编号与历史实控人识别 |

沪深300在 2011-01-17 的单日收益差从 **+0.740** 缩到 **+0.043 个百分点**。修正后的全期误差更低，2015 年部分极端交易日的偏差仍扩大。中证1000自 2014-10-17 至 2026-11-25 的全收益日保持完整，累计收益差从 **+8.48** 缩到 **+7.36 个百分点**。固定篮子的权重试验沿用原成分，沪深300、中证800和中证1000表中方案的 2026-10-30 重合度分别为 94.0%、92.0% 和 85.7%，中证500换样版为 90.8%。四只指数仍未通过 0.5% 验收。 [沪深300同日误差](reports/rules_replay_v13/paired_tracking_error.csv) · [中证500同日误差](reports/rules_replay_v14/a_capital_halts_events/metrics.csv) · [中证800同日误差](reports/rules_replay_v9/paired_tracking_error.csv) · 中证1000累计收益差（本地路径 `Index/replication/reports/rules_replay_v9_control/continuous_return_differences.csv`）

![批量核对股东和 A 股股本后的独立复现全收益](reports/rules_replay_v13/published_capital/nav_comparison.png)

在 `Index/replication` 从已有持仓复跑沪深300表中所用方案。股东与股本快照缓存在 `data/free_float_v2`，每份原始数据保留来源请求。 权重复跑输入指纹（本地路径 `Index/replication/reports/rules_replay_v13/manifest.json`） · 期中换样输入指纹（本地路径 `Index/replication/reports/rules_replay_v14/manifest.json`）

```bash
python -m index_build.ownership_replay \
  --shareholders config/free_float_holders.csv config/free_float_holder_aliases.csv \
    config/free_float_verified_holders.csv config/free_float_verified_structural.csv \
  --verified-events config/free_float_verified_events_followup.csv \
  --models published_capital --output reports/ownership_rerun
```

## 必要数据

| 数据 | 用途 |
| --- | --- |
| 本地沪深 A 股日线 | 原始收盘价用于计算市值和权重，成交额用于流动性筛选。上市日期和 ST 状态用于判断入选资格。前收参考价、日复权收益和停牌状态用于逐日估值。 |
| 历史股本和公司行动 | 用 `gbbq.zip` 的总股本计算市值，流通股本用于估权。用分红、送转、配股和退市记录维护持仓。 |
| 公开股本与股东快照 | 按生效日和公告日期取已披露的 A 股股本及股东信息，修正多股类排名和自由流通股本。 |
| 调样公告和历史收盘权重 | 公告给出调入、调出证券及生效日。完整收盘快照用于初始化持仓和更新权重。 |
| 官方指数日线 | 将复现收益与同日官方价格指数、全收益指数分别对照。 |

[本地日线说明](../../A-Share/README.md) · [中证1000数据来源](docs/csi1000_replication.md) · [其他宽基数据来源](docs/broad_index_replication.md)

## 归档对照回放

1. **确定成分。** 独立选样按公开规则筛选。以中证1000为例，先剔除中证800成分和近一年日均总市值前300的证券，再按日均成交额筛选，最后按日均总市值排名并应用新老成分缓冲。历史回放从最近一份完整名单出发，按公告生效日调入和调出证券。
2. **计算权重。** 用 `收盘权重 ÷ 同日原始收盘价` 推算留任股的相对股本。新成分用历史流通股本分档估算，再用留任股校准到同一尺度。每只股票的目标权重是 `原始参考价 × 调整股本 ÷ 全篮子调整市值`。
3. **逐日更新。** 收盘快照从下一交易日起使用，定期和临时调样按公告生效日执行。两次更新之间，权重随个股价格和公司行动变化。价格指数保留除息带来的价格变化，全收益指数计入现金红利再投资。确认停牌时沿用最近有效估值，缺少估值依据时记录缺口。
4. **核对结果。** 成分重合度等于 `复现与参考名单共有只数 ÷ 指数样本数`。年化跟踪误差等于 `复现与官方日收益差的样本标准差 × √252`。历史回放使用归档权重和公告，快照的实际公开时点和部分官方开盘权重仍待核实。

### 中证1000聚源权重归档核验

GitHub 仓库的首个提交保留了 2014-10-31 至 2026-02-27 的 **137 期月末快照**。复查 137,000 行，每期均为 1,000 只，代码无重复，权重均为正，归一化前每期合计为 99.91%–100.21%。这份原始文件已在本地归档，SHA-256 相同。用当时有效的证券代码对齐后，137 期的成分和权重均与本地合并归档一致。区间内 23 次定期调样的生效日均无当日快照，下一份月末快照晚 11–18 个自然日。 [原始权重提交](https://github.com/15002430024/index/blob/0f82423c61ffa37057fc1e8dcc8888d2b0ed0cdb/output/zz1000/weight_snapshots.parquet) · [逐期质量表](https://github.com/15002430024/index/blob/e3337072cf912ad44e04caf5d8e11034533c45b3/output/zz1000/weight_quality.csv) · 本地逐股对账（本地路径 `Index/enhancement/analysis/csi1000-recovery-20261127-v2/raw_selected_comparisons.csv`）

在 2017-01-09 至 2026-03-06 的同一批 2,221 个交易日上，用同一官方价格指数重算，GitHub 公布的 `raw_A` 年化跟踪误差为 **0.717%**，本地结合公告和月内权重漂移的历史回放为 **0.161%**。聚源快照已可用于月末验证和权重初始化。发布后首 10 个交易日及历史调样生效日的精确权重仍需单独补证。 [GitHub 逐日结果](https://github.com/15002430024/index/blob/e3337072cf912ad44e04caf5d8e11034533c45b3/output/zz1000/comparison_detail.csv) · 本地逐日回放（本地路径 `Index/replication/reports/csi1000_history_verified/daily.csv`）

### 两只股票的算例

假设调样后的篮子有 A、B 两只股票，原始收盘价分别为 10 元和 20 元，权重为 40% 和 60%。

1. **推算股本。** 相对股本分别为 `40% ÷ 10 = 0.04` 和 `60% ÷ 20 = 0.03`。乘以股价并归一化，得到原来的 40% 和 60%。
2. **算除息收益。** 次日 A 每股分红 1 元，收盘价降到 9 元，B 仍为 20 元。价格指数收益为 `40% × (9 ÷ 10 − 1) = −4%`。全收益按 A 的除息参考价 9 元计算，当日收益为 `0%`。
3. **更新净值。** 若前日净值为 100，价格净值变为 96，全收益净值仍为 100。

### 其他宽基的试跑

沪深300和中证500按各自公告回放。中证800取两者成分的并集。中证A50（930050）优先用调样前的中证800权重推算新成分的相对股本，并在估权时约束单股不超过 10%、前五大合计不超过 40%。

[中证1000复跑与结果](docs/csi1000_replication.md) · [四只宽基复跑与结果](docs/broad_index_replication.md)

## 发布以来的净值

完整历史从**正式发布日收盘**起算，该日净值设为 100。官方价格和全收益日线均已覆盖至 **2026-11-26**，本地个股复权数据截至 **2026-11-25**。各指数基日早于正式发布日，发布前回算行情另属一个口径。交易日以沪深交易日历核对。 [中证指数市场日报](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/researches/files/zh_CN/csiindexdailyreport20261029.pdf) · [中证1000事实单](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000852factsheet.pdf) · [中证A50事实单](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/930050factsheet.pdf)

灰线和绿线分别是官方价格与全收益。橙线按 `1 + 复权日收益 = (1 + 官方价格日收益) × 除息因子` 计算，除息因子来自归档篮子的 `(1 + 全收益) ÷ (1 + 价格收益)`。蓝线用个股行情和公司行动逐日复现全收益。

纵轴以发布日为 100。复现中断时，下一段按段首前一交易日的官方全收益净值定位，再乘上该段自己的累计收益。红色短线表示缺失的复现交易日。日表另存从 100 开始的各段净值和对应起点，便于独立核算。

![五只指数自正式发布日起的官方价格、官方全收益、本地除息和个股复现净值](reports/lifetime_v1/nav_comparison.png)

逐日净值与收益（本地路径 `Index/replication/reports/lifetime_v1/daily_nav.csv`） · 覆盖明细（本地路径 `Index/replication/reports/lifetime_v1/coverage.csv`） · 缺口明细（本地路径 `Index/replication/reports/lifetime_v1/gaps.csv`） · [近期净值对照图](reports/replication_summary_final/nav_comparison.png)

| 指数 | 正式发布日 | 上一版连续复现的起始收盘 | 本轮最早复现日收益 | 本轮已复现全收益日数 | 截至 11-25 仍缺 |
| --- | --- | --- | --- | ---: | ---: |
| 沪深300 | 2005-04-08 | 2023-12-01 | 2005-04-13 | 5,113 | 142 |
| 中证500 | 2007-01-15 | 2024-01-31 | 2007-02-01 | 4,730 | 96 |
| 中证800 | 2007-01-15 | 2024-01-31 | 2007-01-24 | 4,504 | 322 |
| 中证1000 | 2014-10-17 | 2014-10-31 | 2014-11-03 | 2,933 | 10 |
| 中证A50 | 2024-01-02 | 2026-02-27 | 2026-03-02 | 182 | 518 |

沪深300合并了已有的早年回放片段。中证500、中证800用 DoltHub 历史收盘篮子扩展至 2007 年。只采用成分数正确、权重均为正且合计在 100% ± 0.5 个百分点内的快照。权重一般从收盘后向前推进。成分变化当天若有新收盘快照，可按 `前一时点权重 ∝ 当日收盘权重 ÷ (1 + 个股当日收益)` 事后核算。快照超过 45 个自然日或个股收益无法核实时，保留缺口。 [DoltHub权重库](https://www.dolthub.com/repositories/chenditc/investment_data) · 权重校验（本地路径 `Index/replication/reports/lifetime_v1/archive_weight_checks.csv`） · 早期个股行情缺口（本地路径 `Index/replication/reports/lifetime_v1/archive_price_gaps.csv`）

海越股份（600387）的 2014–2015 年缺失收盘用新浪和腾讯日线互相核对。2014-04-23 的报价冲突按当时沪市规则用最后一分钟的 `成交额 ÷ 成交股数` 核定。停牌和现金分红按当时公告处理。 补录明细（本地路径 `Index/replication/reports/lifetime_v1/equity_repair_600387.csv`） · [上交所当期规则](https://www.sse.com.cn/lawandrules/sselawsrules2025/repeal/rules/c/10785168/files/4c3410a122314069938479e58deca6ad.pdf) · [2014 年派息公告](https://static.cninfo.com.cn/finalpage/2014-07-05/1200033574.pdf) · [2015 年派息和停牌公告](https://epaper.cs.com.cn/zgzqb/html/2015-07/08/nw.D110000zgzqb_20150708_11-B007.htm?div=-1)

中证1000还缺发布后首 10 个交易日的初始权重。中证A50缺早期完整权重和调样衔接记录。沪深300、中证500、中证800早期补录的回放提供全收益，橙线仍只覆盖能分别核算价格与全收益的区间。

## 0.5% 跟踪误差验收

价格和全收益分别与对应的官方指数对照。全期、滚动 63 日和滚动 126 日的年化跟踪误差均须在 0.5% 以内。下表取两个口径的较大值，数据截至 2026-11-25。

| 指数与验收范围 | 日收益数 | 全期 | 滚动 63 日最高 | 滚动 126 日最高 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| 沪深300，自 2023-12-01 收盘 | 721 | 0.086% | 0.213% | 0.156% | 通过 |
| 中证500，自 2024-01-31 收盘 | 679 | 0.109% | 0.194% | 0.170% | 通过 |
| 中证800，自 2024-01-31 收盘 | 679 | 0.102% | 0.259% | 0.206% | 通过 |
| 中证A50，自 2026-02-27 收盘 | 182 | 0.014% | 0.022% | 0.016% | 通过，覆盖 1 次定期调样 |
| 中证1000，自 2023-12-08 收盘 | 716 | 0.118% | 0.199% | 0.199% | 通过 |
| 中证1000，自 2014-10-31 收盘 | 2,933 | 0.186% | 0.651% | 0.516% | 未通过 |

通过的区间可作为阶段性研究基准。发布以来的完整复现尚未通过。早年补录片段的 63 日滚动全收益跟踪误差峰值分别为沪深300 **1.043%**、中证500 **1.573%**、中证800 **0.918%**。滚动窗口仅使用同一回放方法的连续交易日。 完整历史分段误差（本地路径 `Index/replication/reports/lifetime_v1/tracking_error.csv`） · [滚动验收明细](reports/replication_summary_final/stability.csv) · [分年跟踪误差](reports/replication_summary_final/yearly_tracking_error.csv) · [中证1000滚动误差曲线](reports/replication_summary_final/csi1000_rolling_error.png)

## 独立股票池与组合构建

纯中小盘池按市值排名，全沪深动量池用复权收益计算动量。两池分别比较流通市值加权、等权、价格加权、降波动和收益最大化。优化用过去 126 个交易日估计风险，降波动方案同时考虑单股集中和调仓幅度。

[实验配置](config/style_v4.yaml) · [实验结果](reports/style_v4/metrics.csv)
