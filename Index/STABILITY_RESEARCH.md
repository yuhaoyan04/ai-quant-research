# 中证1000增强：从 Sharpe 改善到稳定性验收

> 旧数据版本的研究档案。当前同版数据已封板，八个重训方案的三年主动 Sharpe 最高 1.826、开发验收 0/8；旧结果不具备新版测试准入资格。见 [DATA_RELEASE.md](DATA_RELEASE.md)。

> 本文保留上一轮 13 候选的历史结果。当前已累计 36 个候选，仍未通过开发门槛；测试期继续封存，旧待授权协议不再代表当前阶段。[最新开发研究与状态](DEVELOPMENT_RESEARCH.md)

## 1. 结论先行

本轮继续改进上一轮主动 Sharpe 1.987 的候选。**四组分数等权融合**在 2022–2024 年达到 **2.286**、几何年化净超额 **+1.727%**，价差和冲击翻倍后为 **2.100、+1.595%**。它是目前值得冻结验证的探索候选，**尚未封板**：全体 2020–2024 年主动 Sharpe 为 1.764，2024 年为 1.319，增量优势经多重检验后仍未显著，也没有完成获授权的保留期验证。

指数基线沿用[上一轮早期换样补证](TARGETED_RESEARCH.md)，本轮没有修改篮子、价格或基准收益来提升增强指标。严格交易准入和事后条件研究继续分别记录。

## 2. 先记录假设和封板条件

首轮四项机制实验在回放前提交：[规格与封板条件](enhancement/config/stability-20261207.json)，提交 `68e9f3e`。看到首轮结果后，再提交两项解释性对照，提交 `bfde707`；它们明确属于事后提出的消融，不冒充最初预设。没有搜索尾部阈值、融合比例或风险惩罚系数。

资金 10 亿元；同样的 257 个周频及官方事件目标日、1,212 个收益日。分数滞后两交易日且可用日早于决策日，风险滞后一交易日。沿用历史费用、半价差 3 bp、冲击系数 0.5、滞后 ADV20 的 5% 上限；压力测试固定目标，将后两项改为 6 bp、1.0。原成本策略与上一轮候选的每日收益都在本轮复现，最大差异不超过 $2\times10^{-12}$。

**表 1｜研究验收条件。** 每项检查独立记录，不能用某个漂亮指标覆盖其余失败项。主窗口为 2022–2024，另展示开发期、全部五年和逐年结果。

| 条件 | 检查方式 |
| --- | --- |
| 主动 Sharpe 达标 | 主窗口扣费后、对同日被动账户的主动 Sharpe ≥2 |
| 收益与成本稳健 | 2022、2023、2024 分年净超额均为正，三年净超额 95% 分块区间下界大于零；压力情景 IR≥1.5 |
| 不依赖少数极端日 | 最近一年最强五日的对数超额置零后仍为正 |
| 增量有效 | 相对原成本策略及上一轮候选均有正增量，并通过 Holm 校正后的 0.05 检验 |
| 验证与访问边界 | 冻结规则后完成获授权的验证；已看历史不能重称未见样本；正式实盘另验收 |

项目历轮曾试过更多策略。本轮将前后两轮 **13 个不同候选**合并校正，仍不等于已经校正全项目所有探索。[逐项验收](enhancement/analysis/csi1000-stability-evidence-v2/acceptance.csv)

## 3. 怎样改进：风险约束与分数融合分别测试

### 3.1 只约束动量，以及给风险加入软惩罚

上一轮把规模、价值、动量全部中性化会损失收益，因此先仅加入 $a^\top B_{momentum}=0$。另一个候选保留原硬风险上限，在成本目标中加入 $3\text{ bp}\times252a^\top\Sigma a/(0.8\%)^2$。相同预算用于衡量信号偏离与风险惩罚，不按结果调整系数。

共同风险仍用因子模型和已成熟窗口校准。软惩罚的共同风险部分通过少量因子变量计算，无须构造稠密的千股协方差矩阵。它能降低主动风险，但不必然提高净超额。此类风险、信号和交易成本的统一凸目标参考 [Boyd 等的交易优化框架](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html)。

### 3.2 先核对分数含义，再做静态融合

读取原有、训练标签最后已知日为 2019-12-31 的四个预测字段：XGBoost 原分数、XGBoost 防御分数、RF、Ridge。**只有三个底层模型。** 原生成脚本与归档 `runner_sha256` 一致，防御分数实际为：

$$s^{def}=rank(\hat y^{XGB})-0.65\,mean(q_{vol60},q_{downside60},q_{residualVol60}).$$

因此它是同一预测叠加低风险倾向，不能称为第四个独立模型，0.65 也不是本轮新拟合的参数。原模型仍由五日尾盘 VWAP 标签监督，本轮没有重训底层模型。[字段语义与源脚本摘要](enhancement/analysis/csi1000-stability-evidence-v2/score_semantics.json)

每个字段先在当时股票池中排名，再将当前和上一交易周的排名平均；四组等权融合后执行原双尾变换、行业内配权、因果风险校准与成本优化。新增两项解释性对照：只平滑原三个模型，以及只使用 XGBoost 防御分数。全部每周调仓。

### 3.3 在线融合只使用完整结束的五日标签

为避免凭经验指定四组融合权重，再测试非负最小二乘。训练目标是五个交易日的开盘到开盘收益排名，和原底层模型的监督标签不同。

$$1+y_{i,t}^{open5}=\left[\prod_{d=t}^{t+4}(1+r_{i,d})\right]
\frac{O_{i,t+5}/P^{ref}_{i,t+5}}{O_{i,t}/P^{ref}_{i,t}}.$$

$r$ 使用已核验价格连接；最后一天的收盘收益不参与标签。两端必须有真实开盘成交，期间可以有已确认停牌，未知价格连接留缺。标签在终点后一交易日才记可用，再要求可用日严格早于本次风险日。

$$\min_{\beta\ge0}\sum_{s:\,available(s)<riskDate(t)}\frac{1}{n_s}
\sum_i\big(rank(y_{i,s}^{open5})-q_{i,s}^{\top}\beta\big)^2,\qquad
\theta_j=\frac{\beta_j}{\sum_k\beta_k}.$$

每个完整横截面等权，保留 255 个可核验标签横截面；没有成熟标签或非负解为零时回到等权先验。只累加四维 Gram 矩阵和交叉积，每次拟合只需求解四维问题，没有神经网络调参。2024 年平均权重约为原 XGBoost 0%、防御分数 68%、RF 6%、Ridge 26%。这些数由当时历史计算，并非事后固定权重。

测试会改变未成熟标签并确认过去权重不变；公开复核另检查 NNLS 的 KKT 条件。在线损失优化的是排名预测误差，不直接优化扣费信息比率，因此不保证超过等权融合。

## 4. 效果、增量检验与失败对照

**表 2｜2022–2024 年全部候选。** 净超额已扣历史费用、价差和冲击，相对同日被动账户；TE 与费用均年化。

| 方案 | 净超额 | 主动 Sharpe | TE | 费用 | 2024 Sharpe | 压力 Sharpe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原成本策略 | +1.063% | 1.642 | 0.647% | 0.566% | 0.644 | 1.275 |
| 上一轮平滑＋校准 | +1.327% | 1.987 | 0.664% | 0.419% | 1.020 | 1.744 |
| 只约束动量 | +0.888% | 2.041 | 0.428% | 0.429% | 0.928 | 1.659 |
| 软风险惩罚 | +0.707% | 2.010 | 0.345% | 0.345% | 0.755 | 1.673 |
| 四组分数等权 | +1.727% | 2.286 | 0.735% | 0.369% | 1.319 | 2.100 |
| 四组分数在线 NNLS | +1.783% | 2.213 | 0.772% | 0.346% | 1.206 | 2.056 |
| 原三模型加平滑 | +1.546% | 2.158 | 0.703% | 0.383% | 1.178 | 1.953 |
| 仅 XGB 防御分数 | +1.460% | 1.817 | 0.757% | 0.328% | 1.015 | 1.677 |

单独中性化或增加风险惩罚，主要以牺牲超额收益换取更小 TE；原三模型加相同平滑已达到 2.158，加入低风险分数后进一步提高至 2.286；只用该分数为 1.817。融合收益不能简单归因于某个新模型。在线融合净超额更高，但主动风险也更大，IR 反而低于等权。

按事先规定的 2020–2021 年开发期规则，胜出的是**只约束动量**（IR 1.647），其三年 IR 为 2.041、净超额 +0.888%。四组等权是查看既有历史后提出的探索候选，没有替换这一选择事实。

![所有候选的主动Sharpe、累计净超额与相对上一轮候选的增量区间](enhancement/figures/stability_mechanisms.png)

**图 1｜点估计和不确定性一并展示。** 上图为四组代表方案相对同日被动的累计净超额，阴影为 2024；左下保留全部八个候选的三年和单年主动 Sharpe，红线为 2；右下是相对上一轮候选的几何年化增量及未作多重校正的 95% 分块区间，不能替代 Holm 检验。

**表 3｜四组分数等权候选的稳健性。** 以已看历史为诊断，不作为新独立样本。

| 检查 | 结果 |
| --- | --- |
| 对官方全收益，2022–2024 | 主动 Sharpe 2.042，净超额 +1.614%；2024 为 1.073、+0.997% |
| 2020–2024 全部五年 | 主动 Sharpe 1.764，净超额 +1.409% |
| 2024 年 | 主动 Sharpe 1.319，净超额 +1.157%，95% 区间 −0.561% 至 +2.762% |
| 2024 最强五日对数超额置零 | 年化净超额 +0.391% |
| 价差和冲击翻倍，2022–2024 | 主动 Sharpe 2.100，净超额 +1.595% |
| 主窗口滚动一年主动 Sharpe | 最低 0.492；约 63.1% 的窗口达到 2 |
| 相对原成本策略 | 年化增量 +0.657%，原始 p=0.006，13 候选 Holm 后 p=0.078 |
| 相对上一轮平滑加校准 | 年化增量 +0.395%，原始 p=0.022，Holm 后 p=0.220 |

三年点估计超过 2，不能等同于长期稳定达到 2。反复选择赢家会放大回测业绩；本轮不修改 0.05 门槛、不删除失败方案，也不把普通置信区间当成多重选择后的保证。参见[回测选择偏差与 Sharpe 膨胀研究](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)。

## 5. 固化候选，尚不封板

已准备[冻结候选与保留期验证协议](enhancement/config/frozen-stability-challenger-20261207.json)：四组分数等权、两周排名平滑、因果风险校准、原成本优化、固定资金及费用。它是可审核的下一步规格，状态为 `AWAITING_EXPLICIT_RESERVED_PERIOD_AUTHORIZATION`，未解除任何数据门禁。

A-Share 当前策略要求确认最终协议并明确授权后才允许打开 2025–2026 年收益。其历史披露也承认部分结果过去曾被查看，Index 旧公开结果确实包含该区间；因此将来的单次回放只能称为**历史保留期验证**，不能称为全新未见的独立样本。[访问策略](../A-Share/config/research_access_policy.yaml) · [既有结果元数据](enhancement/analysis/csi1000-stability-evidence-v2/previously_seen_periods.csv)

即使获得授权，也须固定同日被动、原成本策略和上一轮候选，单次验证后不按这段收益继续选择参数。若验证失败，就保留失败结论并转入新的前瞻跟踪；不得承诺可以反复优化到显著。比例账本、事后篮子和 ADV 成交近似的实盘限制继续适用，未成为 10 亿元实盘业绩。

## 6. 复现

在 Index 目录、上一轮本地数据准备完成后运行。输出目录换新名称，避免覆盖旧实验；底层模型、原始行情和篮子依赖见 [README](README.md)。

```bash
.venv/bin/python enhancement/scripts/prepare_online_stability.py \
  --inputs enhancement/data/csi1000-targeted-inputs-v2 --output enhancement/data/my-stability-inputs
.venv/bin/python enhancement/scripts/study_targeted_iteration.py \
  --inputs enhancement/data/my-stability-inputs --risk-audit enhancement/data/csi1000-targeted-risk-v1 \
  --spec enhancement/config/stability-20261207.json --output enhancement/data/my-stability-phase1
.venv/bin/python enhancement/scripts/study_targeted_iteration.py \
  --inputs enhancement/data/my-stability-inputs --risk-audit enhancement/data/csi1000-targeted-risk-v1 \
  --spec enhancement/config/stability-ablation-20261207.json --output enhancement/data/my-stability-final
.venv/bin/python enhancement/scripts/diagnose_targeted_results.py \
  --inputs enhancement/data/my-stability-inputs --study enhancement/data/my-stability-final \
  --risk-audit enhancement/data/csi1000-targeted-risk-v1 --output enhancement/data/my-stability-diagnostics
.venv/bin/python enhancement/scripts/evaluate_stability.py \
  --study enhancement/data/my-stability-final --diagnostics enhancement/data/my-stability-diagnostics \
  --inputs enhancement/data/my-stability-inputs --output enhancement/analysis/my-stability-evidence
.venv/bin/python enhancement/scripts/finalize_stability_evidence.py \
  --bundle enhancement/analysis/my-stability-evidence --phase1-study enhancement/data/my-stability-phase1 \
  --protocol-output /tmp/my-frozen-challenger.json
.venv/bin/python enhancement/scripts/render_stability.py \
  --bundle enhancement/analysis/my-stability-evidence --output /tmp/my-stability-figures
```

公开验证入口另可复核已发布的文件摘要、成熟标签、NNLS 最优性、配对净超额、账本及未封板结论，无需原始股票面板：`.venv/bin/python verify_public.py --output /tmp/index-stability-verification`。
