# 复核与运行

## 公开复核

按README安装后运行`python -m pytest -q`和`python verify_public.py --output /tmp/index-verification`。只读取公开CSV/JSON，核对发布摘要、原55个函数/类AST来源、原冻结结论、新旧账户资金闭合、统计及报告公式。不下载行情，不训练，不重放策略。

当前算法新增在datasets.py、inventory.py、ingestion.py、research.py、experiment.py；原函数不改写，config/strategy.json与results/strategy/继续用于原结果复核。新入口为config/research.json。开发比较采用有限的三个预声明候选，不按2025—2026结果选型。

## 数据流水线

额外安装`pip install -e '.[data]'`。以下目录均为本地参数，不含仓库内置原始数据：

```bash
# 收集/缓存交易所及供应商列表；网络失败保留回执，不宣称分页完整
python -m index_research.inventory --refresh --cache /local/raw-lists \
  --coverage /local/instrument_coverage.parquet --output /local/inventory

# 每个代码保存原价/前复权响应、Parquet及下载回执，成功分区按摘要跳过
python -m index_research.ingestion download --master /local/inventory/securities.csv \
  --start 2006-01-01 --end 2026-12-18 --output /local/provider-bars

# 复用已有完整缓存，逐年两遍归一化，保留分段与原价
python -m index_research.ingestion normalize --source /local/cached-quotes \
  --output /local/research-qfq
```

`--limit`只用于下载冒烟检查。未更新到末日、空区间、错误市场映射、缺配对都在回执中保留；收到少量行情不代表完成该股全部历史验证。更新数据需先检查跨源区间和因子锚点，不能把新旧前复权价格直接拼接。不要高并发请求公开服务。BaoStock使用匿名接口，无需个人账户密钥。

## 开发回测

`experiment.run(inputs,quotes,master,output)`只读取2019预热、2020—2024行情与同区间的冻结评分/风险，输出四账户账本、三候选指标、514次求解证书及审计。output必须是新的版本目录；先写spec，再计算收益，不覆盖旧结果。

```bash
python -m index_research.experiment --inputs /local/legacy-inputs \
  --quotes /local/cached-quotes --master /local/securities.csv \
  --output /local/research-v2-experiment
```

输入子目录及列选择在experiment.py中明确：csi1000-consensus-portfolios-20261211-v1、csi1000-alpha-shapes-20261211-v1、fresh-adjusted-risk-20261210-v5。风险Pickle仅允许使用受信任本地文件，不加载下载的任意Pickle。逐股原数据不在公开仓库，公开复核与完整股票级重跑是两种能力，不能混称。

冻结模型仍依原算法：features生成18个X及成熟标签，model.fit_model按此前四年滚动训练，signals生成两个头，risk估计F/D，feedback提供历史风险倍率。新账户没有重新拟合模型；风险倍率沿用先前当时可得参考簿，不以本次未来收益再标定。

## 账户与约束

ResearchAccount以持仓金额和现金记账，先隔夜、开盘理想成交、再日内，精确求解扣费后资产。solve_research只包含分数、因子风险、线性费税及持仓/换手约束；接口没有ADV、成交容量、停牌锁仓、价差或冲击参数。费用表仅用于2020年起的沪深A股，不能直接用于更早时期或北交所账户。

缺失收益沿用最后已知估值并记录标记；禁止无已知正估值的新建仓。退市退出按当天instrument_id连接终止日期，代码变更不会错误清仓。研究假设允许停牌估值成交，不保证实盘可实现。

## 图表和阅读

安装`pip install -e '.[viz]'`后，`PYTHONPATH=src python render_research.py`只读公开CSV重画当前三张图。中文字体使用Noto Sans CJK SC；draw.io源文件和正文SVG保持同一口径。看板`python -m http.server 8765 --directory dashboard`。

2020—2024经过多轮历史开发；2025—2026旧检验已被观察，不能作为全新独立留出期。本轮未打开其新策略收益，旧seal.json结论不变。改成研究口径不消除幸存者偏差、未来标签或多次选型风险，因此仍保留历史集合、因果时钟和有限比较。
