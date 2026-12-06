# A-Share：A股截面选股研究

唯一研究报告为[PROJECT.md](PROJECT.md)，[公式预渲染副本](docs/PROJECT.html)可下载后用浏览器打开。本文说明代码与复现。

Data60已合并600387遗漏的2,616条日线及公司行动日期修订，全市场61因子、六标签、缺失填补与截面变换重新生成；958组模型和638组只多实际权益账户全部用新数据重跑并独立审核。权益账本61补齐首商→王府井换股处理：旧股注销、新股请求权、登记及上市可卖分别记账。研究表12,448,093行，2025–2026继续隔离。全部实验结果是重复研究区间的条件比较，不是已证明的实盘alpha。

## 当前协议

[活动入口](config/current_research.yaml)、[数据协议](config/data_repair_v60.yaml)、[模型协议](config/end_to_end_v60.yaml)、[真实权益账本协议](config/physical_entitlements_v56.yaml)。

- 免费公开源，2006–2009预热、2010–2024研究；保留历史退出股票。
- 从原价重建；只按有日期、条款证据的公司行动连接调整序列，未知连接断段，不把普通低开当分红。
- 日线与同日分钟四价用同一核验倍率，成交股数、金额不缩放。完整原始五分钟分区已扫描；有效接口隔离错误柱，保留原值追溯。
- 主回测按原价持股记实际股息、送转、付费配股一次；登记、除权、现金到账、股份到账及可卖上市日期分别保存。
- 因子缺失按信号日候选截面中位数填补，全缺补0；原始无穷值保留排序，Y与OHLC不填补。财务估值的available date沿用供应商处理假设。
- `close5d`与`open5d`分别拟合：t日信号、t+1入场、t+6退出、保守t+7成熟；训练要求成熟日严格早于截止日。
- 五个静态切分，另比较扩展、5/8年滚动、1/3/6月更新；四个训练期IC统计基线、九类模型，不做大规模搜索。
- 1亿元、五目标袖、共享现金与净库存，前200/留400、10%股数缓冲；目标与实际持股分开，部分成交余量持续维护。
- 历史时点费用、印花税、T+1、涨跌停、容量与不利价差/冲击均入账。开盘以官方价为主，首五分钟量仅是竞价容量代理。
- 只多矩阵已审核；实际借券、特殊重整/换股、失败配股及投资者红利税仍有边界，不把旧代理只空/多空结果混进新账本。

## 环境

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d,full-study]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

OCR仅用于本地扫描公告，可选独立环境安装`rapidocr-onnxruntime==1.4.4`及`pdftoppm`。不上传PDF。

## 复现

完整运行依赖本地原始归档、公告和不可变父版本；仓库不附带行情、模型、预测或明细账本，仅克隆代码不能直接复核全量实验。

```bash
export PYTHONPATH=src:scripts
python scripts/run_current_research.py --phase data
python scripts/run_current_research.py --phase prepare
python scripts/run_current_research.py --phase fit
python scripts/run_current_research.py --phase execution --workers 32
python scripts/run_current_research.py --phase audit
python scripts/run_current_research.py --phase analysis
```

也可使用`--phase all`顺序执行。已有封板数据只验证哈希，不覆盖重建；拟合与回测验证并复用**同一Data60版本**的完整收据。科学设置变化必须新建版本，不能覆盖旧文件。联合封板保存报告、README和活动配置的不可变副本，后续仍可维护当前报告，而不破坏过去版本的证据。`analysis`必须通过全638个账户的完整性审核，不能排除失败项后发布结果。

计算资源按机器负载调整：拟合36进程×4线程，Data60提前回放从20增至96进程；换股修订后的账本61以96进程全量重放，最终8进程查账。模型协议中的40回放进程是初始资源计划，实际调度另记在本地compute_execution_addendum.json，不改变金融或模型参数。

本轮源修复依次由`collect_truncated_daily_v59.py`、`collect_action_dates_v59.py`等采集入口保存；`build_full_research_v60.py`合并并重算数据，`prepare_full_study_v60.py`生成新X/Y及统计量，`run_all_fits_v55.py`在显式v60配置下重新拟合，`replay_full_market_v61.py`绑定新行情、预测及权益快照。复用旧算法文件不等于复用旧数据或旧模型。

本地主要产物：

- `data/processed/a_share_audited_research_v60/release.json`：历史原价、61因子、六标签及调整证据。
- `data/processed/a_share_end_to_end_v60/prepared_daily/`：直接训练用日频表；模型训练不需要再扫描分钟归档。
- `data/processed/a_share_physical_replays_v61/`：新账户快照、逐股账本及全模块汇总。
- `data/processed/a_share_full_rebuild_v60/delivery_release.json`：数据、质量规则、新实验、报告的联合哈希。

分钟接口为`quant_research.full_market_minute_view.FullMarketMinuteView`，传入Data60目录与A-Share工作目录；原始柱保持不变，日级倍率和质量标记构成有效研究视图。它拒绝读取2025及之后。

公式预渲染：

```bash
npm install --prefix /tmp/quant-report-math markdown-it markdown-it-texmath katex
node scripts/render_report_html.js /tmp/quant-report-math/node_modules
```

## 公开范围

`src/`为算法，`scripts/`为采集、实验和审核入口，`config/`为协议，`tests/`为合成边界测试，`docs/figures/`为报告图。旧代码保留来源追踪，活动协议以`current_research.yaml`为准。

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

导出目录必须独立且为空。本地数据、模型、预测、账本、日志及公告不上传。旧项目看过部分历史留出结果，本轮隔离不会使它重新变成未见独立验证。
