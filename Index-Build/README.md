# A 股指数编制研究

从 A 股因子股票池和复权日线出发，先用四条公开宽基指数检验选样、加权和收益计算，再将流程用于半导体、科技、医疗和全行业指数。

首页记录了[宽基指数复现](PROJECT.md#宽基指数复现)和[独立股票池研究](PROJECT.md#独立股票池与组合构建)。独立复算与篮子回放详见[中证1000报告](docs/csi1000_replication.md)和[四只宽基试跑](docs/broad_index_replication.md)。

## 开发环境

从仓库根目录执行以下命令。Python 3.12 与 `A-Share`、`Index-Enhance` 一致。

```bash
cd Index-Build
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
SETUPTOOLS_USE_DISTUTILS=local python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
```

若 `python3.12` 未加入 `PATH`，可用已配置的 `../A-Share/.venv/bin/python` 创建本项目的虚拟环境。

用 Pandas 和 PyArrow 读取并连接历史行情，NumPy 计算权重与收益，Matplotlib 生成对照曲线，pytest 验证选样和除息口径。自编指数拟用 YAML 保存选样和调样规则。依赖版本见 [requirements.lock](requirements.lock)。

`Index-Build` 使用父仓库的 `origin`。从本目录可运行 `git ls-remote --exit-code origin refs/heads/main` 检查远端，用 `git status --short -- .` 查看项目改动。虚拟环境和本地数据目录由父仓库的 `.gitignore` 排除。

## 数据与除权除息

| 上游输入 | 用途 |
| --- | --- |
| `../A-Share/data/processed/daily_factors_v5/` | 用历史可用快照建立候选池。首版用 `amount_mean_20d` 等字段筛选流动性，后续可加入因子排名。 |
| `../A-Share/data/processed/daily_pit_v1/` | 读取原始 OHLC、昨收参考价 `pre_close`、成交量额、交易状态及历史行业大类。 |
| `../A-Share/data/processed/daily_qfq_rebuilt_v1/` | 读取已校验的复权收益 `qfq_return_1d` 和滚动前复权所需的分段、比例字段。 |

按 `daily/year=YYYY/data.parquet` 读数。以 `security_id` 串联证券历史，按 `security_id` 和 `trade_date` 对齐，并检查 `canonical_security_day` 和键唯一性。上游将日线标为下一交易日可用，调样按 `available_date` 截断数据，并保留证券历史入池和退出记录。 [上游数据说明](../A-Share/README.md#数据与代码入口)

设当天原始收盘价为 `C`，当天除权除息参考价为 `R`，前一有效交易的原始收盘价为 `P`。当日复权收益为 `C / R - 1`，比例 `R / P` 用于将之前的 OHLC 换算到当天口径。按决策日可用的最后一根有效 K 线锚定，在同一连续段内连乘比例并等比缩放四价，保留原始 OHLC 和成交量额。指数遇到已确认的停牌时沿用最近有效估值，缺失行情或参考价异常时标记断链。 [现有复权实现](../A-Share/src/quant_research/daily_qfq.py) · [交易所除权除息规则](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml)

## 公开宽基指数复现

| 指数 | 官方选样规则 | 定期调整缓冲 |
| --- | --- | --- |
| 沪深300（000300） | 非 ST、*ST 的沪深 A 股及合资格存托凭证。科创板和创业板上市超过一年，其余证券通常上市超过一个季度，上市以来日均总市值前 30 可例外。过去一年日均成交额保留前 50%，再按日均总市值取 300 只。 [中证编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300_Index_Methodology_cn.pdf) | 老样本成交额前 60% 可入围。市值前 240 的新样本优先进入，前 360 的老样本优先保留。 |
| 中证1000（000852） | 以中证全指样本空间中的沪深证券为起点，剔除中证800成分和过去一年日均总市值前 300。剩余证券按日均成交额保留前 80%，再按日均总市值取 1,000 只。 [中证编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/20231208175402-000852_Index_Methodology_cn.pdf) | 老样本成交额前 90% 可入围。市值前 800 的新样本优先进入，前 1,200 的老样本优先保留。 |
| 中证500（000905） | 样本空间同沪深300。剔除沪深300成分和过去一年日均总市值前 300。剩余证券按日均成交额保留前 80%，再按日均总市值取 500 只。 [中证编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000905_Index_Methodology_cn.pdf) | 老样本成交额前 90% 可入围。市值前 400 的新样本优先进入，前 600 的老样本优先保留。 |
| 创业板指（399006） | 非 ST、*ST 的创业板 A 股，通常上市超过半年，深市 A 股总市值前 1% 可例外。近半年日均成交额保留前 90%，再按日均总市值取 100 只。自 2025-06-16 起剔除国证 ESG 评级低于 B 的证券。 [国证编制方案](https://www.cnindex.com.cn/docs/gz_399006.pdf) · [深交所修订说明](https://www.szse.cn/aboutus/trends/news/t20250430_613354.html) | 市值前 70 的新样本优先进入，前 130 的老样本优先保留。 |

四条指数一般在 6 月和 12 月第二个星期五后的首个交易日换样，定期调整比例通常不超过 10%。中证三条指数用分级靠档后的调整市值加权。创业板指用自由流通市值加权，2025-06-16 起定期调样时实施 20% 单股上限，2026-12-14 起逐步向 15% 过渡。 [中证计算与维护细则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf) · [深交所上限修订](https://www.szse.cn/www/disclosure/notice/general/t20261106_623796.html)

复现以 4 月和 10 月末为考察截止日。中证500和中证1000的排除名单来自同期自编成分。通达信股本按记录生效日关联，用历史总股本乘原始收盘价近似 A 股总市值，用流通股本近似自由流通量。官方自由流通量还会扣除符合条件的非限售长期持股。历史 ESG、重大违规与财务审查、期中临时换样和非送配股本调整留待补齐。 [通达信股本和权息档案](https://www.tdx.com.cn/article/52.html)

期内持股数随送转、配股调整。全收益采用除权除息参考价，价格收益只在公司行动与参考价核对通过时把现金分红还原到基准价，并保留已确认的送转和配股调整。已确认停牌按最近有效价估值，逐日记录行情缺失和未分类权息的权重。官方成分与权重只用于事后核对。 [指数计算与维护细则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf)

在 `Index-Build` 中执行以下命令复跑。原始官方日线、股本档案和 2026-10-30 的官方权重缓存于 `data/benchmark_v1/`。输出清单记录来源和哈希。省略 `--weight-snapshot` 可单独复跑收益对照。 [中证指数行情](https://www.csindex.com.cn/) · [国证指数行情](https://www.cnindex.com.cn/module/index-detail.html?indexCode=399006)

```bash
source .venv/bin/activate
index-replicate --weight-snapshot data/benchmark_v1/official_weights_20261030.csv --output reports/replication_rerun
python -m pytest -q
```

### 首轮结果

以 2023-12-08 收盘为共同起点，比较至 2026-11-25 的 716 个交易日。年化跟踪误差为日收益差的样本标准差乘以 `√252`，期末差以百分点计。

| 指数 | 复现价格收益 | 官方价格收益 | 价格期末差 | 全收益期末差 | 价格日收益相关系数 | 价格年化跟踪误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 沪深300 | +22.21% | +14.67% | +7.54 | +9.63 | 0.966 | 5.30% |
| 中证500 | +3.19% | +7.14% | −3.95 | −4.01 | 0.996 | 3.01% |
| 中证1000 | −8.27% | −7.69% | −0.58 | −0.41 | 0.998 | 2.31% |
| 创业板指 | +12.45% | +15.40% | −2.95 | −2.78 | 0.999 | 2.12% |

2026-10-30 的权重核对显示，沪深300有 282 只成分重合，覆盖官方权重的 98.0%。农业银行在复现版占 5.14%，在官方指数占 0.95%，表明流通股本近似会显著放大部分大盘股权重。中证500和中证1000分别重合 439 只和 859 只，均覆盖约 89% 的官方权重。创业板指重合 95 只，日度跟踪最贴近。 [权重汇总](reports/replication_v1/weight_metrics.csv)

农业银行的通达信流通股本约 3,192 亿股，占数据中总股本的 91.22%，复现因此落到 100% 档。农业银行披露中央汇金与财政部分别持有 40.14% 和 35.29%，两笔均为非限售 A 股。指数公司认定自由流通量时还考虑这类长期持股。 [农业银行 2026 年三季报](https://www.abchina.com/zt/aboutabc/investor_relations/announcements/h-announcement/202610/P020261030684473460938.pdf) · [中证自由流通量规则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf)

用 2026-10-30 收盘权重做事后核对，重算至 11 月 25 日的 18 个交易日。保留复现成分，只把重合股票的相对权重调成官方比例，并保持其合计权重，价格年化跟踪误差从 6.01% 降至 2.96%（中证500）、从 3.21% 降至 0.57%（创业板指）。使用该日完整官方成分和权重，同期误差分别为 0.011% 和 0.024%。该窗口显示创业板指的偏差主要来自共有成分的权重，中证500同时受权重和成分差异影响。

中证1000的期末差最小。中证500的价格累计收益差在样本中最低达到约 −14.66 个百分点，期末收窄至 −3.95 个百分点。四条指数复现版的单日缺失行情权重最高约 0.33%，创业板指未分类权息的单日权重最高约 2.43%。

![四条指数的复现和官方累计收益。右列为复现减官方。](reports/replication_v1/comparison.png)

逐日收益（本地路径 `Index-Build/reports/replication_v1/daily.csv`） · [跟踪指标](reports/replication_v1/metrics.csv) · 调样成分与起始权重（本地路径 `Index-Build/reports/replication_v1/reviews.csv`） · 官方权重对照（本地路径 `Index-Build/reports/replication_v1/weight_comparison.csv`） · 数据清单（本地路径 `Index-Build/reports/replication_v1/manifest.json`）

## 自编行业指数计划

| 方案 | 选样与加权 |
| --- | --- |
| 半导体 | 选择历史行业分类中的半导体二级行业，按最近 20 根有效日线的平均成交额筛选。首轮等权，后续比较带单股上限的自由流通市值加权。 |
| 科技 | 选取电子、计算机、通信行业，初始等权，允许与半导体指数重叠。 |
| 医疗 | 先以医药生物为大口径，再对比仅含医疗器械和医疗服务的版本。初始等权。 |
| 全行业宽基 | 覆盖各行业的合格 A 股，基线用等权，补齐同口径自由流通市值后对比市值加权。 |
| 全行业均衡 | 一级行业等权，行业内按合格样本等权。与宽基一起作为 ETF 跟踪标的原型。 |

行业版本拟采用申万历史行业成分，按分类生效期和实际可用时点关联，先核对历史覆盖率。宽基可先使用现有股票池跑通。配置项包括行业代码、上市天数、ST 过滤、成交额下限、样本数、权重上限、基日和调样频率。 [申万行业分类接口](https://tushare.pro/document/2?doc_id=181) · [历史行业成分接口](https://tushare.pro/document/2?doc_id=335)

首版基点拟定为 1,000，月末定样，次一交易日收盘切换权重。每日指数收益取期初权重与个股收益的加权和，再用 `当日点位 = 上日点位 × (1 + 当日指数收益)` 连乘。调样之间让权重随价格变动，停牌、退市与换样按预先声明的估值和生效规则处理。

首版使用复权收益构建全收益近似。价格版本保留现金除息影响，并处理送转、配股等公司行动和换样衔接。正式全收益版本使用税前现金红利再投资，并用公司行动明细核对。ETF 模拟净值另计费用、现金头寸和交易约束，用跟踪误差评估复制效果。 [中证股票指数计算与维护细则](https://www.sse.com.cn/market/sseindex/calculation/c/10798408/files/b23afc2067304f9393e17bd06b253ced.pdf)

## 开发顺序

1. 用小样本验证 K 线、复权收益和停复牌处理，对照若干已知除息日。
2. 用宽基复现结果校验选样和加权，再跑首个行业指数，核对选样、调样连续性及换手。
3. 输出日频点位、收益、成分及权重，随结果保存配置与上游 `manifest.json` 哈希。每次调整口径时更新本文件。
