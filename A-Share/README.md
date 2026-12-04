# A-Share：A股截面选股研究

[PROJECT.md](PROJECT.md) 是唯一持续维护的研究报告；[公式预渲染副本](docs/PROJECT.html) 可下载后在浏览器打开。本文仅说明开发与复现。

## 当前链路

活动协议为 [data_repair_v49.yaml](config/data_repair_v49.yaml)，活动入口见 [current_research.yaml](config/current_research.yaml)。

- 只使用免费公开源，2006–2009日线预热，2010–2024研究；2025–2026收益继续隔离。
- 修订六个真实成交日的状态；公司行动按实施日期与条款核对，未知连接保留原价并断段，不能按低开推断分红。
- 东方财富实施记录、对未解释证券逐只补查的新浪分红/配股表、必要的一手公告分别归档；多来源不重复复权。
- 北交所仅在成交额与OHLC能唯一确定整数股数时修复零股记录；未解决的柱级矛盾不生成成交标签。
- 从固定原始分钟柱重提取执行窗；标签与回测共用原始窗口表和新版日级调整映射。
- 重建61列实际输入因子、Open/近Close/VWAP的1d/5d标签；原值归档，X在当日合资格截面填补并Rank，Y不填补。
- 信号t收盘后生成；t+1入场，五日标签在t+6退出，t+7保守成熟；按成熟日purge。
- Ridge与XGBoost固定参数重训五切分。组合主参考恢复原净额目标协议：1亿元、五目标袖、前200/留400、10%数量缓冲、余量持续维护；共用资金，实际只交易总持仓差额。历史费用、T+1、涨跌停、5%共享容量与冲击保留。
- 通过数据与12账户独立验收后，release.json封板；这是参考价再投资代理下的研究版本，未批准实盘。

单窗入场、五日强制到期的v49账户保留为压力对照，不能代替原低换手策略的复现。五日标签不等于每五日强制将整组股票卖出再买回。旧研究曾查看部分留出，不能称2025–2026为完全未见的独立验证。

## 环境与测试

推荐Python 3.12：

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

测试使用合成/临时样本，不下载全量数据，不触发预留期评价。

## 数据与结果复现

完整复现需要先取得报告中的公开源、历史不可变父版本及其哈希清单。仓库不附带行情或模型；仅克隆仓库不能直接运行全量实验。

在尚未封板的空输出目录中，按顺序运行：

```bash
export PYTHONPATH=src:scripts
python scripts/run_current_research.py --phase data
python scripts/run_current_research.py --phase fit
python scripts/run_current_research.py --phase execution
python scripts/run_current_research.py --phase audit
```

`data`依次补公告、构建北交所分钟修订、从原始柱提取窗口、重建因子/标签并独立验收。`audit`核对12个账户并封板。封板后拒绝覆盖数据或模型；若要修改规则，必须创建新版本。净额组合研究只读v49，不重训：

```bash
python scripts/diagnose_holding_regression_v50.py
python scripts/analyze_holding_regression_v50.py
python scripts/replicate_net_targets_v50.py
python scripts/audit_net_target_replication_v50.py
python scripts/publish_holding_regression_v50.py
```

最后运行下方的HTML预渲染命令。新的6个配对账户和12个策略复现账户保存于本地a_share_holding_regression_v50；行情、模型与预测仍是同一封板版本。

首次公共行动归档由collect_public_actions_v48.py获取；v49保留父证据并补查全部未解释证券。v48后缀的构建器和账户内核由v49协议显式复用，不代表复用旧模型或旧标签。

AuditedMinuteView读取固定原始五分钟父表、北交所修订及六个恢复交易日，再应用新日级尺度；不复制整个分钟库，也不沿用父表的旧复权字段。

报告公式预渲染：

```bash
npm install --prefix /tmp/quant-report-math markdown-it markdown-it-texmath katex
node scripts/render_report_html.js /tmp/quant-report-math/node_modules
```

## 文件与公开范围

| 路径 | 内容 |
|---|---|
| PROJECT.md | 当前结论、公式、图表和限制 |
| config/ | 协议、因子清单、费用和访问边界 |
| src/quant_research/ | 数据、时序、因子及回测模块 |
| scripts/ | 采集、构建、训练、审计、报告和代码导出 |
| tests/ | 算法、时序、边界和账本测试 |
| docs/figures/ | 报告展示图 |
| 本地data/、run_logs/ | 不上传的行情、模型、预测、验收和逐笔账本 |

代码与文档导出到独立空目录：

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

行情、模型、预测与明细账本均不进入Git。公开源的长期可用性、财务PIT假设和真实公司权益账本边界见报告。
