# A股截面选股：审计后封板项目

用每日收盘后因子预测下一交易日起五日收益，构建1亿元只多五袖组合，并以原价持股和真实权益现金流核算收益。完整说明、公式、对照及结果只维护一份：[PROJECT.md](PROJECT.md)，阅读版为[docs/PROJECT.html](docs/PROJECT.html)。

当前方案固定为61因子、RankX、RF/ExtraTrees、质量/低风险混合评分、五袖缓冲持仓及有交易约束的实际权益账本。财报PIT为供应商假设，竞价容量、冲击校准、股息税与券源边界均披露。模型增量alpha尚未确立，结果不构成实盘批准。

| 用途 | 唯一当前入口或配置 |
| --- | --- |
| 最终策略与参数 | `config/final_strategy_v78.yaml` |
| 测试范围与授权 | `config/final_replay_v78.yaml` |
| 封板核验 | `scripts/run_current_research.py --phase audit` |
| 61个输入字段 | `config/final_factor_columns_v32.yaml` |
| 免费源采集、历史实现、实验追溯 | `src/quant_research/`、`scripts/`；历史入口不代表当前设置 |
| 当前本地交付证据 | `data/processed/a_share_final_replay_v78/` |

## 环境与核验

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d,full-study]'
export PYTHONPATH=src:scripts
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python scripts/run_current_research.py --phase audit
```

已封板入口只检验源文件、数据、模型与账本哈希，不重复训练或测试。首次恢复完整数值复现需要本地冻结数据；仓库不包含行情、公告PDF、因子/标签表、预测、模型权重或明细账本。

无本地行情也可运行合成闭环及回归测试：

```bash
PYTHONPATH=src:scripts python scripts/demo_data_contract_v75.py --output /tmp/a-share-demo
PYTHONPATH=src:scripts python scripts/demo_data_contract_v75.py --output /tmp/a-share-demo-bad --corrupt-label
```

第二条命令应以非零状态退出。新测试覆盖非法优化参数、部分成交、T+1、现金/库存/五袖归因与授权边界。

## 数据与封板证据

研究期为2010–2024，2006–2009仅作预热。历史保留期固定为2025-01-02至2026-11-25；此前结果已查看，本轮按同一冻结方案重新执行，不能称为独立未见测试。

本地Data60位于`a_share_audited_research_v60/`，训练链位于`a_share_end_to_end_v60/`，旧历史验证为`a_share_final_holdout_v66/`；独立数据、模型、剩余闭环审核分别为V75、V76、V77。本版V78单独存放新账本与对照，不覆盖旧版本。完整文件清单、失败记录和外部假设留存在对应不可变快照。

历史源码按原哈希保存在`scripts/legacy/`，由`config/source_migrations_v75.yaml`至`config/source_migrations_v78.yaml`显式定位；不允许重定向市场数据、模型或账本。历史文件不随新研究改写。

## 报告与公开交付

主报告上限240行、15000字符，图表连续编号、公式预渲染，不追加实验日志。仅导出代码、配置、测试、当前报告及展示图：

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

更改因子、模型、持仓或执行规则需另立协议和新输出目录，不使用本轮结果调参后再次宣称独立验证。
