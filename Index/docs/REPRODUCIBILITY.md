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

2020—2024经过多轮历史开发；2025—2026旧检验已被观察，不能作为全新独立留出期。开发阶段未打开其新策略收益；随后经用户授权，对冻结HGB完成一次费用简化历史测试，旧seal.json结论不变。改成研究口径不消除幸存者偏差、未来标签或多次选型风险，因此仍保留历史集合、因果时钟和有限比较。

## 当前覆盖核验与有限模型研究

当前本地固定数据路径在config/data.json；证券阶段、原始报价和停牌区间分别保留。coverage.audit按原代码/日期和已证实身份映射核对周频快照；coverage.audit_lifetimes按上市阶段核对每日记录，停牌公告单独解释无K线，不从未来报价补历史价格。reconcile.reference_patch按来源参考价生成价格链，只对有依据的停牌日沿用估值，原始OHLC保留空值。

```bash
python -m index_research.coverage --snapshot /local/security_snapshot.parquet \
  --quotes /local/qfq_verified --output /local/coverage-audit

python -m index_research.study --stage train --features /local/mature-features \
  --scores /local/frozen-scores.parquet --output /local/new-models

python -m index_research.study --stage replay --inputs /local/legacy-inputs \
  --quotes /local/development-quotes --master /local/securities.csv \
  --models /local/new-models --output /local/new-experiments

python -m index_research.study --stage evaluate --features /local/mature-features \
  --scores /local/frozen-scores.parquet --baseline /local/baseline-daily.csv \
  --experiments /local/new-experiments --models /local/new-models \
  --output /local/model-comparison
```

模型阶段只读2016—2024特征、严格成熟的四年窗口，2020—2024回放。新版支持冻结score_override，沿用相同因子风险与费税账户。训练前写三个候选的spec，10次年度拟合；未来标签仅在evaluate阶段评估，不用于当期X资格。source_*等旧评分列保留作原输入溯源，回放消费被候选替换的两个alpha列；模型身份由candidate_id确定。

results/research_v3/保留三候选日账本、各开发窗口、逐日RankIC、配对增量统计及训练输入摘要，原基准复用results/research_v2/而不复制。全部新方案未超过旧HGB，未替换主策略。数据质量的代数一致与跨源抽查不等于原始真值逐条已证实；研究估值假设和完整原始响应只在本地数据包中保留，不能把公开汇总复核说成全市场原始下载重建。

固定私有数据包另行执行`python -m index_research.coverage --dataset-root /local/research_v3_20261220/qfq_verified`：核对21个价格分区、证券阶段、停牌区间及原始证据摘要。公开复核不会隐式启动此命令。

## 固定策略的历史评估

```bash
python -m index_research.holdout --index-root /local/Index \
  --output /local/new-versioned-evaluation
```

这是显式经济回放入口，不会被公开复核隐式调用。output必须不存在；执行前注册单一主策略和输入/代码摘要，先完整验证固定价格包，再重放2020—2024并对账后连续进入2025—2026，不在测试首日按现金重新建仓。复用最终年度模型预测、因子风险和因果参考账户倍率；年度训练规则未改，2026年度模型可合法使用此前已成熟的2025标签。旧严格账户的目标权重仅提供篮子、日期及倍率，主动目标由当前费用简化优化器重新求解。

首次运行在首个测试交易日之前因过严的0.0001元对账容差停止；数值差为0.001873元，修正后的预热容差为0.01元。每日资金恒等式仍按0.00001元核验；该技术中止和原输入锁保留在本地，公开保留摘要。没有根据测试表现重试或调参。

2025-01-02—2026-11-25共459个交易日、98个决策；两账户保持连续资金账本，公开图只在测试起点归一化。新结果放results/research_evaluation/，verify_public.py进一步重算测试指标、手续费、区间估计、资金闭合和求解证书；原冻结结果不覆盖。该区间已有旧口径暴露，不能恢复成全新独立留出期。
