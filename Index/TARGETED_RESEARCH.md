# 中证1000：滚动误差与周频增强的针对性改进

## 1. 本轮解决什么问题

上一轮有两个明确弱点：长期指数的 63 日滚动年化跟踪误差峰值为 0.5766%，增强策略在 2024 年的主动 Sharpe 只有 0.64。本轮先核对误差对应的历史事件，再拆解信号换手、风格暴露与风险估计，最后组合有效改动。没有用官方收益反推修正项，也没有搜索尾部阈值或以 Sharpe 达到 2 为停止条件。

**结果。** 完全按供应商记录日期补证后，长期 TE 降至 0.1471%，63 日峰值仍为 0.5103%；另采用两只股票退出日期的规则推断后，分别降至 0.1326%、0.3631%。增强探索候选的主动 Sharpe 从 1.64 提高至 1.99，2024 年从 0.64 提高至 1.02。两项研究分别保留来源推断和选型偏差，不能升级为无偏实盘业绩。

## 2. 指数：先修历史事件，再看误差是否下降

### 2.1 定位并核对早期换样

沿用原有原价、公司行动、历史股本与月末权重，逐日维护篮子。官方公告确认生效日；相邻快照给出待核对的调入、调出集合；独立的个股指数归属记录核实变化日期。调入权重仍按历史流通市值等已有代理重建，后续权重快照只作核验和到其参考时点后的锚定，不把未来权重填到调样前。

**表 1｜早期事件的交叉核对。** 共下载并校验 373 只股票的原始页面，原始字节、证券代码、来源地址和 SHA-256 均留档。此表核实快照差集的日期；尚未找回中证原始调样附件，也不能排除快照之间未留下痕迹的其他变化。

| 官方生效日 | 调入日期一致 | 调出日期一致 | 处理 |
| --- | ---: | ---: | --- |
| 2014-12-15 | 91/91 | 89/91 | 严格日期方案暂不加入这次事件；推断方案单独加入 |
| 2015-06-15 | 100/100 | 100/100 | 两种新方案均加入 |

两处冲突为 **601872、002505**。新浪记录的中证1000退出日是 2014-12-16，同页中证500加入日却是 2014-12-15。中证 2014 年原始编制规则已规定排除中证800样本，中证500属于中证800，因此可推断两股应在 12 月 15 日退出中证1000。原始日期继续保留，推断字段单独记录，不能称为官方原始名单已经确认。

[2014 年原始编制规则](https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=2998) · [2014 年调整公告](https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=3596) · [2015 年调整公告](https://www.csindex.com.cn/csindex-home/announcement/queryAnnouncementById?id=4084) · [601872 归属记录](https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_CorpXiangGuan/stockid/sh601872.phtml) · [002505 归属记录](https://vip.stock.finance.sina.com.cn/corp/go.php/vCI_CorpXiangGuan/stockid/sz002505.phtml)

### 2.2 同一完整区间验收

令 $e_t=r_t^{replica}-r_t^{official}$。全期 TE 为 $\sqrt{252}\operatorname{sd}(e_t)$，滚动 TE 在最近 63 或 126 个交易日上使用同一公式。指数回放不扣基金交易费用，含分红收益与官方全收益指数比较。

**表 2｜2014-10-31 收盘至 2026-11-25 的同窗比较。** 这是当前维护区间，不是指数基日起的完整历史。四种设置全部保留 2,933 个日收益，均不删除大误差日期；“末日偏离”是两条归一化净值之比减一。

| 改进步骤 | 全期年化 TE | 63 日最高 TE | 126 日最高 TE | 末日偏离 |
| --- | ---: | ---: | ---: | ---: |
| 旧事件回放 | 0.1855% | 0.6421% | 0.5163% | +0.6653% |
| 上轮：接入 2022 年官方更正 | 0.1609% | 0.5766% | 0.5163% | +0.4888% |
| 本轮：仅加入日期全部一致的早期事件 | 0.1471% | 0.5103% | 0.4155% | +0.5575% |
| 本轮：另含两处规则推断日期 | 0.1326% | 0.3631% | 0.2885% | +0.6412% |

**验收结论有条件。** 推断方案的全部 2,871 个 63 日窗口及 2,808 个 126 日窗口均低于 0.5%；严格日期方案仍有 31 个 63 日窗口超线。年化 TE 是日差额的波动，不能代表累计净值差。末日偏离反而增加，说明权重近似造成的均值漂移仍需继续核对，不能靠减去历史偏差来“校正”曲线。已核对的 22 个官方定期事件仍单列；两次早期事件是供应商记录支持的重建，不冒充新增官方原表。

![官方全收益、早期事件修复后的净值和滚动跟踪误差](enhancement/figures/targeted_replication.png)

**图 1｜早期换样补证的效果。** 上图统一从 100 起算净值，下图展示 63 日滚动年化 TE，红虚线为 0.5%。蓝线仅使用一致日期，绿线另含两处规则推断；后期曲线接近重合。完整结果见[同窗验收表](enhancement/analysis/csi1000-targeted-iteration-v2/index/acceptance.csv)。

## 3. 增强：从损失归因到单项对照

### 3.1 先固定可比条件

维持 10 亿元起始资金、每周首个交易日开盘调仓，并在官方换样日维护篮子。2020–2024 年共 257 个目标日、1,212 个收益日；信号取前两个交易日且要求可用日早于决策日，风险取前一交易日，风险暴露再严格滞后。原模型训练标签最后已知日为 2019-12-31。尾部阈值 0.60、信号保留预算 3 bp、预测主动 TE 预算 0.8% 及其他限额均不变。

本轮早期指数修复**没有改变** 2020–2024 年增强使用的篮子；新旧篮子逐行及文件摘要一致。原成本策略和同日被动账户的每日收益也均复现至 $2\times10^{-12}$，保证增强改善不是更换基准带来的。

成本继续含历史佣金及交易规费、卖出印花税、过户费、3 bp 单边半价差和平方根冲击，滞后 ADV20 的 5% 限制成交量。收益按旧仓隔夜、新仓日内、实际模拟费用分解，缺估值不能默认零收益。详见[上一轮公式、费用和账本说明](RETROSPECTIVE_RESEARCH.md#5-账本核对与实盘差异)。

### 3.2 用归因决定尝试什么

2024 年 10 月，原成本策略的制造业主动损益约 −58.64 bp、信息技术类约 −12.69 bp；按中证1000池内规模分组，最大一组约 −66.34 bp。行业和规模是两种独立分解，不能相加。持仓有负动量暴露，但平滑候选的平均动量暴露没有明显消失，因此不能把其提升解释为已经消除了动量押注。

针对这些观察，先固定四个改动，各自相对原成本策略只改一个环节：

1. **信号平滑。** 对当前与上一交易周的可用截面秩等权平均，再做原双尾变换和成本配权。只用历史分数，每周仍生成目标，避免短期排序跳动引发交易。
2. **模型融合。** XGBoost、RF、Ridge 三组已有秩等权平均，检验模型互补。
3. **风格中性。** 增加 $a^\top B_{size,value,momentum}=0$，检验风格押注是否是主要问题。求解仍为凸二次目标加二阶锥约束。
4. **更快因子波动。** 用 20 日半衰期估计因子波动、120 日半衰期估计相关性，特异方差保持原规格。检验更快响应是否改善风险预测。

归因对每个证券的实际模拟损益求和，分别按行业和池内规模汇总，再扣主动与被动的费用差，和账户净收益逐日对账。[行业、规模逐月归因](enhancement/analysis/csi1000-targeted-iteration-v2/diagnostics/monthly_attribution.csv) · [10 月个股贡献](enhancement/analysis/csi1000-targeted-iteration-v2/diagnostics/october_stock_contributions.csv)

### 3.3 先检验方差低估，再校准风险预算

将每个日期的原主动权重冻结，在相同个股收益面板上计算随后 20 个交易日的组合方差，比较不同风险模型。只保留所需个股收益全部可核验的窗口，缺口原因另存；这些固定权重窗口用于诊断风险预测，不是另一条实际交易净值。

原 120 日半衰期模型在 2024 年只预测了约 43% 的实现方差；更快波动模型的 QLIKE 由 0.786 恶化至 1.112。加快反应不能自动解决风险低估。因此再加入**只读取已经完整结束窗口**的扩展方差校准：

$$
\kappa_t=\max\left(1,\frac{\sum_{s:\,end(s)<riskDate(t)}RV_s}
 {\sum_{s:\,end(s)<riskDate(t)}\widehat V_s}\right),\qquad
\widehat\Sigma_t^{cal}=\kappa_t\widehat\Sigma_t.
$$

$RV_s$ 是参考主动组合的实现日方差，$\widehat V_s$ 是当时预测日方差。无成熟窗口时取 1，只允许提高风险估计；不使用未来标签、不按收益选择截断上限。整体乘正数保持半正定和相关结构，同时校正共同与特异风险的总量，**没有声称识别了 F 和 D 各自的误差**。例如预测主动波动 0.8%、$\kappa=2$ 时，校准后约 1.13%，优化器会降低主动仓位以满足原预算。

以 $x=RV/\widehat V$ 定义 $QLIKE=x-\log x-1$，越低越好。校准后 2024 年降至 0.246，但 2022 年从 0.138 升至 0.245：校准不是每年都改善。20 日窗口互相重叠，不能将窗口数量当作独立样本量。

![相同固定主动持仓上的逐年风险预测损失](enhancement/figures/targeted_risk.png)

**图 2｜风险校准的直接证据。** 同一日期、同一持仓、同一后续 20 日收益，只比较风险预测。绿柱使用当时已成熟窗口校准，保留 2022 年退化结果；不按后续收益挑持仓。见[逐年风险对照](enhancement/analysis/csi1000-targeted-iteration-v2/diagnostics/risk_calibration_compare.csv)。

## 4. 再组合两项改动，检查净收益与稳健性

最后只增加一次“平滑 × 校准”组合，不再搜索混合比例或风险半衰期。完整保留七个候选，使用同一被动账户和历史区间。

**表 3｜2022–2024 年条件研究结果。** 净超额按主动与被动净值比计算几何年化；主动 Sharpe 为 $\sqrt{252}\,\overline{(r_p-r_b)}/\operatorname{sd}(r_p-r_b)$，亦称信息比率。费用为每日日费用占前收资产的均值乘 252，单边换手为买卖金额合计的一半。

| 方案 | 年化净超额 | 主动 Sharpe | 实现年化 TE | 年化单边换手 | 年化费用 | 2024 主动 Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原成本配权 | +1.063% | 1.642 | 0.647% | 1.717 倍 | 0.566% | 0.644 |
| 只加信号平滑 | +1.365% | 1.911 | 0.709% | 1.244 倍 | 0.420% | 0.959 |
| 只加模型融合 | +1.384% | 1.784 | 0.765% | 1.568 倍 | 0.529% | 0.735 |
| 强制三风格中性 | +0.464% | 1.288 | 0.354% | 1.682 倍 | 0.543% | 0.143 |
| 更快因子波动 | +1.054% | 1.649 | 0.639% | 1.716 倍 | 0.566% | 0.626 |
| 只加因果风险校准 | +1.028% | 1.711 | 0.602% | 1.710 倍 | 0.562% | 0.681 |
| **平滑 + 因果风险校准** | **+1.327%** | **1.987** | **0.664%** | **1.244 倍** | **0.419%** | **1.020** |

平滑主要降低交易消耗；校准没有提高平滑方案的净超额，但减少了实现主动风险，提高其信息比率。强行风格中性降低了风险，也抹掉部分有效收益；更快波动几乎没有改善净结果。完整波动率、最大回撤、Calmar、逐年结果和区间均在[指标表](enhancement/analysis/csi1000-targeted-iteration-v2/strategy/metrics.csv)中。

![平滑与因果风险校准的四组组合对照](enhancement/figures/targeted_enhancement.png)

**图 3｜两项改动是否同时受益。** 上图为 2022–2024 年相对同日被动账户的累计净超额，阴影为 2024 年；下图分别给出三年及 2024 单年的年化净超额、主动 Sharpe。全部每周调仓，两周平滑不等于双周交易。

**表 4｜组合候选的反证与压力测试。** 固定目标后将半价差从 3 提至 6 bp、冲击系数从 0.5 提至 1，不重新拟合目标。

| 检查 | 结果 |
| --- | --- |
| 对官方全收益，2022–2024 | 年化净超额 +1.214%，主动 Sharpe 1.735 |
| 价差、冲击翻倍，对同日被动 | 年化净超额 +1.169%，主动 Sharpe 1.744 |
| 2024 年对同日被动 | 年化净超额 +0.776%，主动 Sharpe 1.020 |
| 2024 年将最强 5 日的对数超额置零 | 年化净超额仅 +0.026%，原方案为 −0.367% |
| 2024 年净超额的 20 日分块 95% 区间 | −0.614% 至 +2.018%，仍跨零 |
| 相对原成本策略的三年增量 | 年化 +0.261%，95% 区间 −0.016% 至 +0.557%，本轮 Holm 调整后 p=0.217 |

**没有把探索冠军改称冻结冠军。** 按原定 2020–2021 年开发期主动 Sharpe 选择，胜出的是风格中性方案（1.839），其后续表现反而退化。平滑加校准是观察既有历史后得到的探索候选，并非原定选择规则选出的策略。三轮候选和摘要保留在[实验记录](enhancement/analysis/csi1000-targeted-iteration-v2/phase_history.json)；本轮 Holm 调整只覆盖本轮比较，不能消除跨轮反复看数据的偏差。2025–2026 年增强收益未读取；指数复现可以覆盖这些年份，两者访问范围不同。

## 5. 复现和使用边界

公开仓库包含汇总日收益、风险窗口、归因、目标约束检查和文件摘要。运行 `.venv/bin/python verify_public.py --output /tmp/index-targeted-verification` 可在不读取私有股票面板的情况下核对 TE、成熟标签、净收益、成本压力和账户损益；完整股票级回放仍需要 README 中列出的本地数据。

**完整运行顺序。** 以下命令从 Index 执行，每次用新输出目录，不覆盖旧实验。先完成上一轮数据准备，并将官方 2998 号原始规则 JSON 保存到脚本默认路径；历史数据位置见 [README](README.md)。

```bash
.venv/bin/python enhancement/scripts/fetch_early_membership.py \
  --output replication/data/my-early-membership
.venv/bin/python enhancement/scripts/study_retrospective_index.py \
  --early-membership replication/data/my-early-membership \
  --output enhancement/data/my-early-replay
.venv/bin/python enhancement/scripts/study_targeted_iteration.py --prepare \
  --baseline enhancement/data/my-early-replay --output enhancement/data/my-targeted-inputs
.venv/bin/python enhancement/scripts/study_targeted_iteration.py \
  --inputs enhancement/data/my-targeted-inputs --spec enhancement/config/targeted-20261207.json \
  --output enhancement/data/my-targeted-phase1
.venv/bin/python enhancement/scripts/audit_targeted_risk.py \
  --inputs enhancement/data/my-targeted-inputs --study enhancement/data/my-targeted-phase1 \
  --output enhancement/data/my-targeted-risk
.venv/bin/python enhancement/scripts/study_targeted_iteration.py \
  --inputs enhancement/data/my-targeted-inputs --risk-audit enhancement/data/my-targeted-risk \
  --spec enhancement/config/targeted-risk-calibration-20261207.json \
  --output enhancement/data/my-targeted-phase2
.venv/bin/python enhancement/scripts/study_targeted_iteration.py \
  --inputs enhancement/data/my-targeted-inputs --risk-audit enhancement/data/my-targeted-risk \
  --spec enhancement/config/targeted-factorial-20261207.json \
  --output enhancement/data/my-targeted-final
.venv/bin/python enhancement/scripts/diagnose_targeted_results.py \
  --inputs enhancement/data/my-targeted-inputs --study enhancement/data/my-targeted-final \
  --risk-audit enhancement/data/my-targeted-risk --output enhancement/data/my-targeted-diagnostics
.venv/bin/python enhancement/scripts/export_targeted_report.py \
  --index enhancement/data/my-early-replay --study enhancement/data/my-targeted-final \
  --diagnostics enhancement/data/my-targeted-diagnostics --risk-audit enhancement/data/my-targeted-risk \
  --provider replication/data/my-early-membership --inputs enhancement/data/my-targeted-inputs \
  --output enhancement/analysis/my-targeted-export
.venv/bin/python enhancement/scripts/render_targeted_iteration.py \
  --bundle enhancement/analysis/my-targeted-export --output /tmp/index-targeted-figures
```

**与实盘的差距继续保留。** 增强使用比例收益、可分割头寸和 ADV 成交近似，允许同场模拟卖款支持买入；没有完整建模竞价前独立冻结现金、每笔最低佣金、真实整数股、逐证券竞价队列，以及股息从应收到实际到账的资金占用。退市清零是有日期依据的保守估值，不是虚构卖出成交。正式实股系统另行验收，历史委托准入仍为 0/145。当前可以复用的是数据检查、因果风险校准、凸配权和归因工具；策略的可交易优势需要冻结后接入新证据和新样本检验。
