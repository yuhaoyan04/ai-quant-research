# A股指数复现与周频增强

[![Python](https://img.shields.io/badge/Python-3.12-306998)](requirements.lock)
[![报告](https://img.shields.io/badge/report-策略与实现-137d86)](PROJECT.md)
[![看板](https://img.shields.io/badge/dashboard-交互展示-096652)](https://yuhaoyan04.github.io/ai-quant-research/)

基于历史证券身份、公司行动与连续行情维护中证1000基线，再以18个价量特征、双头HGB打分、因子风险和含成本凸优化构建周频增强组合。交易回放使用10亿元账户，区分隔夜损益、开盘成交、日内收益与历史费用。

**主报告按实现顺序介绍数据处理、官方编制规则、指数复现、增强算法、交易建模和评估结果。** 图表包括真实派息/送转样例、中文指数对照、费率时间线、冲击示例及扣费净值。

| 阅读入口 | 内容 |
| --- | --- |
| [PROJECT.md](PROJECT.md) | 面向读者的完整方法、来源、真实字段样本、公式及结果 |
| [可编辑流程图](diagrams/research-workflow-20261212/index_research.drawio) | draw.io原生四页图，节点、连线和文字可独立编辑 |
| [交互看板](https://yuhaoyan04.github.io/ai-quant-research/) | 指数、账户、风险与实验对照的交互展示 |
| [技术设计](TECHNICAL_DESIGN.md) | 系统接口与技术方案 |
| [模型与成交设置](FINAL_EVALUATION.md) | 主策略参数、历史检验明细及统计 |
| [实验对照档案](RESEARCH_V2.md) | 其他标签、特征、校准与组合方案的完整对照 |
| [数据说明](FULL_HISTORY_DATA.md) | 数据来源、修复证据与使用边界 |

<a id="开发环境"></a>

## 安装与公开复核

```bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONPATH=replication/src:enhancement/scripts
.venv/bin/python verify_public.py --public-only --output /tmp/index-public-check
```

公开复核检查来源摘要、汇总收益、成本恒等式、图表与合成边界测试，不需要私有行情或模型。完整训练与股票级重放另需本地数据及权限；公开汇总不能替代这些原始输入。

<a id="真实数据回放"></a>
<a id="实物股数回放"></a>

## 代码入口

| 模块 | 入口 |
| --- | --- |
| 连续行情与特征 | [特征构造](enhancement/scripts/build_final_quote_supervised_features.py) |
| 预测与双头分数 | [模型](enhancement/scripts/build_final_quote_models.py) · [分数变换](enhancement/scripts/build_alpha_shapes.py) |
| 风险模型与反馈 | [F/D](enhancement/scripts/build_price_only_adjusted_risk.py) · [慢反馈](enhancement/scripts/build_shape_risk_scales.py) · [快反馈](enhancement/scripts/build_fast_shape_risk.py) |
| 优化与成交 | [凸优化器](enhancement/scripts/consensus_impact_optimizer.py) · [历史费率及资金约束](replication/src/index_build/execution_costs.py) |
| 账户与复核 | [完整账户](enhancement/scripts/final_reserved_account.py) · [公开复核](enhancement/scripts/check_reader_report.py) |

看板可本地打开：`.venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory dashboard`。

研究使用部分事后披露篮子、参考价权益和日频容量代理；净值为条件模拟结果。正式交易仍需决策前篮子证据、实股权益、可卖股数及真实成交数据，详见[验证合同](VALIDATION.md)。公开CI模板见[ci/README.md](ci/README.md)，尚未启用远端Index工作流。
