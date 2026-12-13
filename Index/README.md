# A股指数复现与周频增强

**历史篮子重建 · 价量截面预测 · 因子风险 · 含成本组合优化**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![报告](https://img.shields.io/badge/研究报告-方法与结果-2563EB)](PROJECT.md)
[![公开复核](https://img.shields.io/badge/复现-公开结果可复核-0F766E)](docs/REPRODUCIBILITY.md)
[![交互看板](https://img.shields.io/badge/Dashboard-交互展示-6D28D9)](https://yuhaoyan04.github.io/ai-quant-research/)

用公开历史成分和权重、经核验的参考价连续行情维护中证1000基线；以18个价量特征和HGB生成股票评分，在因子风险、持仓及交易成本约束下调整指数权重。10亿元账户按“旧仓隔夜 → 开盘成交 → 新仓日内 → 扣费”逐日记账。

## 先看什么

| 入口 | 内容 |
| --- | --- |
| **[完整研究报告](PROJECT.md)** | 数据来源与真实样本、指数复现、策略原理、公式、费用及结果 |
| [交互看板](https://yuhaoyan04.github.io/ai-quant-research/) | 最终两组合净值、相对收益和指数对照 |
| [核心算法](src/index_research/) | 数据处理、特征、模型、风险、优化与账户 |
| [最终结果](results/README.md) | 可下载的日收益、指标、统计和图表底稿 |
| [数据说明](docs/DATA.md) · [复核说明](docs/REPRODUCIBILITY.md) | 字段、来源、环境、运行方法和研究边界 |

## 结果概览

| 区间 | 几何年化净超额 | 主动IR | 年化TE |
| --- | --- | --- | --- |
| 开发：2020—2024 | +1.4125% | 2.1666 | 0.6129% |
| 历史检验：2025—2026-11-25 | +0.6245% | 0.7798 | 0.6651% |

**表1｜增强组合相对相同成交规则、相同费用的指数权重组合。** 2026截至11月25日；主动IR区别于账户总Sharpe。历史检验的净超额区间跨零，且篮子包含事后披露记录，结果属于条件历史模拟，尚不能证明稳定实盘增强能力。

![最终策略与指数权重组合净值](docs/figures/main_strategy_nav.png)

*图1｜两组合从2020年10亿元起步并连续记账；下图为两者净值比减1。阴影为2025—2026年11月25日历史检验区间。*

<a id="开发环境"></a>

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

公开复核只读取保留的汇总结果，不下载行情、不训练模型、不重跑历史检验。股票级训练和回放需要本地授权数据，输入与API见[复核说明](docs/REPRODUCIBILITY.md)。

## 项目布局

```text
Index/
├── src/index_research/    最终算法与计算接口
├── tests/                时点、风险、优化及记账测试
├── config/               最终策略设置
├── results/              最终日频汇总、指标与来源摘要
├── docs/                 数据说明、复核方法与报告图表
├── diagrams/             draw.io源文件与正文矢量预览
├── dashboard/            交互展示，无构建工具依赖
├── data/README.md        私有输入约定，行情和模型不上传
└── PROJECT.md            唯一主研究报告
```

看板本地启动：`.venv/bin/python -m http.server 8765 --directory dashboard`。

代码采用原冻结实现的函数级迁移，来源可核对[代码谱系](results/code-lineage.json)。旧实验、失败对照与原始封存记录保留在[历史归档](https://github.com/yuhaoyan04/ai-quant-research/tree/2536a1c8ad3e95d88b719c5a6dc3d398fa46b00a/Index)，不再作为当前运行入口。Index独立CI模板见[ci/README.md](ci/README.md)；仓库已有的CI徽章属于独立A-Share项目。
