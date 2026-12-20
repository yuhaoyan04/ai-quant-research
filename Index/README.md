# A股指数复现与周频增强

**历史股票池 · 原始价格与前复权 · 截面评分 · 因子风险 · 费用简化研究账户**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![研究口径](https://img.shields.io/badge/账户-历史费税%20%7C%20理想成交-0F766E)](config/research.json)
[![报告](https://img.shields.io/badge/研究报告-数据与算法-2563EB)](PROJECT.md)
[![交互看板](https://img.shields.io/badge/Dashboard-交互展示-6D28D9)](https://yuhaoyan04.github.io/ai-quant-research/)

以历史成分和权重复现中证1000，再用18个价量特征、HGB评分和F/D因子风险优化小幅调整持仓。保留历史点时集合、退市证券及交易状态；回测开盘理想成交，**只扣历史手续费与印花税**，不建模滑点、冲击、容量及可成交性。

| 入口 | 内容 |
| --- | --- |
| **[研究报告](PROJECT.md)** | 数据来源与样例、前复权、指数基线、评分与优化、费税和结果 |
| [数据处理](docs/DATA.md) | 5,933代码下载清单、1,642万行缓存、公开接口与缺口 |
| [当前设置](config/research.json) · [核心代码](src/index_research/) | 费用简化账户、优化器、数据流水线与对照实验 |
| [结果与底稿](results/README.md) · [交互看板](https://yuhaoyan04.github.io/ai-quant-research/) | 净值、IR/TE、换手和数据回执 |
| [复核和运行](docs/REPRODUCIBILITY.md) | 无私有数据复核、采集、归一化与本地研究重跑 |

## 当前开发结果

| 持仓生成方式，2020—2024 | 几何年化净超额 | 主动IR | 年化实际TE |
| --- | --- | --- | --- |
| 沿用旧目标，费用简化执行 | +1.3674% | 2.0562 | 0.6229% |
| **HGB评分，费用简化优化** | **+1.8633%** | **2.3043** | **0.7733%** |
| 价量先验，费用简化优化 | +1.2813% | 1.6135 | 0.7349% |

**表1｜三个主动方案均相对相同费用的指数权重组合。** 这是既有开发期比较，未证明样本外有效；HGB后半段2023—2024的IR为1.8610。总收益Sharpe为0.2933，与主动IR不同；不据此宣称10亿元实盘容量。

![费用简化账户的净值和净相对收益](docs/figures/research_nav.png)

*图1｜2020—2024三个连续记账账户；下图为主动组合除以指数权重组合减1。开盘理想成交，历史费税已扣。*

本轮进一步补齐历史报价和退市/转板阶段：已采集历史快照代码覆盖100%，按已知生命周期核对的未解释报价缺口为0；432个证券日因公告确认的整段停牌无真实K线。仍保留1个特殊交易日的明确估值假设，不宣称原始真值全库逐条证实。[数据核验](results/research_v3/daily_coverage.json)

模型新增近期加权HGB、Ridge及两者融合，开发期主动IR分别为2.1740、2.0619、2.1001，均未超过原HGB的2.3043。Ridge的RankIC虽提高，经济结果未改善，继续保留原方案。[完整对照](results/research_v3/model_metrics.csv)

## 固定策略的历史测试

| 区间 | 几何年化净超额 | 主动IR | 年化实际TE |
| --- | --- | --- | --- |
| **2025-01-02—2026-11-25** | **+1.3200%** | **1.4227** | **0.8366%** |
| 2025年 | +1.0132% | 1.2427 | 0.7474% |
| 2026年截至11月25日 | +1.6663% | 1.5991 | 0.9281% |

**表2｜冻结主策略，连续承接开发期持仓，459个交易日。** 两段超额均正，未达到IR≥2，20日块收益区间略跨零；总账户年化收益为−1.8893%，正超额不代表绝对盈利。该历史区间已有旧口径暴露，不称全新独立留出验证。[测试账本与审计](results/research_evaluation/)

## 本地使用

```bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
SETUPTOOLS_USE_DISTUTILS=local .venv/bin/python -m pip install --no-build-isolation --no-deps -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
.venv/bin/python -m pytest -q
.venv/bin/python verify_public.py --output /tmp/index-verification
```

公开复核只读取已发布结果，不下载行情、不训练或打开历史策略保留期。额外下载依赖用`pip install -e '.[data]'`安装；绘图用`pip install -e '.[viz]'`。股票级研究需要授权本地输入，[命令与契约](docs/REPRODUCIBILITY.md)已区分采集、数据处理、开发回测。

```text
Index/
├── src/index_research/    数据接口、因子/模型、优化与账户
├── config/research.json  当前研究口径与固定候选
├── results/research_v2/  当前日账本、指标、数据审计
├── results/research_evaluation/  固定HGB的2025—2026历史测试
├── results/strategy/     原含成交约束账户的冻结结果
├── tests/                数据、时点、求解和资金闭合测试
├── docs/                 数据说明、复核说明、图表
├── diagrams/             可编辑draw.io源文件与矢量预览
├── dashboard/            当前研究账户交互展示
└── PROJECT.md            主报告
```

看板本地运行：`python -m http.server 8765 --directory dashboard`。当前历史价格集截止2026-11-25；最新少量下载样本到12月18日，未宣称全市场已统一更新。2025—2026原检验已被观察，新口径已固定主策略完成一次历史验证，未据此重新选型；[原结论](results/strategy/seal.json)保持不变。[历史归档](https://github.com/yuhaoyan04/ai-quant-research/tree/2536a1c8ad3e95d88b719c5a6dc3d398fa46b00a/Index)保留探索与证据，独立CI配置见[ci/README.md](ci/README.md)。
