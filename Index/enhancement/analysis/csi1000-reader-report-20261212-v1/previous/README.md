# A股指数研究

[![Python](https://img.shields.io/badge/Python-3.12-306998)](requirements.lock)
[![研究状态](https://img.shields.io/badge/research-controlled_development-306998)](RESEARCH_V2.md)
[![策略目标](https://img.shields.io/badge/IR_target-not_met-orange)](enhancement/analysis/csi1000-final-evaluation-20261211-v1/seal.json)
[![看板](https://img.shields.io/badge/dashboard-live-096652)](https://yuhaoyan04.github.io/ai-quant-research/)

从历史数据、公司行动与权重构建指数基线，再研究周频截面选股、因子风险、凸优化和含费用成交。Index合并了原Index-Build与Index-Enhance。

**v1历史验证：主动IR 0.7798，几何年化净超额+0.6245%，年化TE 0.6651%。** 区间2025-01-02至2026-11-25，一次冻结运行。该版本已归档，收益区间跨零、IR未达到2；开发IR不能替代此结论。

**v2完成14个新候选的受控开发对照。** 73个价量特征、残差标签、前向OOF校准、结构先验和方向风险分别检验。原生HGB开发IR2.378但超风险；风险校准后IR2.310、净超额1.7906%、TE0.7519%，滚动风险仍未达标。简单五会话软风险对照IR2.315、通过开发数值门槛，但净超额低于旧策略。所有新候选均未证明相对旧策略的稳健净增量；未对其运行2025–2026策略。

指数基线在2014–2024全收益TE为0.135306%，新增2025–2026为0.119141%；长期两处退出含规则推断。后来披露的篮子、参考价权益与日量容量使增强结果仍为条件研究，非实盘业绩；部分旧版保留期结果曾被查看，不能称纯净独立样本。

**表1｜阅读与复核入口。** 历史研究保留全部失败和候选，最新结论以封板文件为准。

| 入口 | 内容 |
| --- | --- |
| [PROJECT.md](PROJECT.md) | 数据→指数复现→打分与风险→优化→交易→评估的完整主线 |
| [RESEARCH_V2.md](RESEARCH_V2.md) | 最新机制对照、全部负结果、公式、图表、统计与代码入口 |
| [FINAL_EVALUATION.md](FINAL_EVALUATION.md) | 原v1冻结设置、全部验证窗、统计、费用与实盘差距 |
| [交互看板](https://yuhaoyan04.github.io/ai-quant-research/) | 最终曲线、年度/块长切换、风险与历史探索档案 |
| [验证合同](VALIDATION.md) | 当前状态、访问范围与历史正式准入的区别 |
| [技术选型](TECHNICAL_DESIGN.md) | 系统设计与模型替代方案 |
| [历史开发结果](COHERENT_RESEARCH.md) | 共同风险对照及完整负结果；更早轮次由主报告索引 |
| [代码入口](enhancement/scripts/study_final_reserved.py) | 单次回放与账户延续；已有目录拒绝重复消费 |
| [正式指数文档](replication/GUIDE.md) | 其他宽基与自编指数的归档工作 |

<a id="开发环境"></a>

## 公开复核

```bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONPATH=replication/src:enhancement/scripts
.venv/bin/python enhancement/scripts/check_final_evaluation.py --require-seal
.venv/bin/python verify_public.py --research-v2-only --output /tmp/index-v2-public-check
.venv/bin/python -m pytest -q enhancement/tests/test_final_reserved_statistics.py enhancement/tests/test_final_reserved_clock.py enhancement/tests/test_audit_final_reserved.py
.venv/bin/python dashboard/build.py --check
```

<a id="真实数据回放"></a>
<a id="实物股数回放"></a>

公开验证可重算汇总收益、账本、实际TE与统计，不读取许可数据。股票级独立审计以单独回执绑定，完整复现另需本地行情、权重和模型文件。环境与私有接口SHA见[最终输入清单](enhancement/analysis/csi1000-final-reserved-20261211-v1/inputs-v2.json)。不能通过删除消费记录再次选择本次测试赢家。正式实物回放需要已准入篮子、实股权益、可卖数量及真实成交证据，当前条件回放没有替代这些要求；详见[验证合同](VALIDATION.md)。

看板可离线打开：`.venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory dashboard`。旧[active pointer](enhancement/config/active-research-stage.json)保留v1封板状态；新增[v2状态](enhancement/config/research-v2-stage.json)单独记录开发结果，两者不能混用。公开CI模板见[ci/README.md](ci/README.md)，尚未启用远端Index工作流。
