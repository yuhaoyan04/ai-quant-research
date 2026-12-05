# A-Share：A股截面选股研究

唯一研究报告为[PROJECT.md](PROJECT.md)，[公式预渲染副本](docs/PROJECT.html)可下载后用浏览器打开。本文只说明代码与复现。

公司行动修订版因子/标签数据已封板，958组拟合已完成并独立审核；638组只多条件回放已在原价实际权益账本上通过核对。报告展示配对研究结果，最终策略及可部署性尚未封板。2025–2026收益仍隔离。

## 当前协议

[活动入口](config/current_research.yaml)、[数据协议](config/data_repair_v54.yaml)、[模型实验协议](config/end_to_end_v55.yaml)、[实际权益账本协议](config/physical_entitlements_v56.yaml)。

- 免费公开源；2006–2009日线预热，2010–2024研究。更晚归档不进入本轮训练或评估。
- 从未复权原价重建。现金、送转、配股按已核验实施日期和条款连接；普通低开不调平，未确认连接保留标记并断段。
- 因子与标签：日线与同日五分钟四价共用已核验倍率，成交股数和金额不缩放。保留参考价比例调整序列。
- 主回测：使用未复权价格和真实股数；登记日确定权益，除权日确认应收，按披露派息日收盘后入现金，送转股按上市日变为可卖持股。不能按参考价变化比例虚增持股，也不重复分红。权益日期补采和新账本验收尚未完成。
- 配股在最后缴款交易日，先预留当时可用现金再按权益比例认购；现金不足时跨发行按比例分配，未认购部分保留原价稀释损失。认购款、新股锁定及上市可卖分别记账，不能把配股当免费送股。
- 61个经过公式核验的因子。缺失在已知候选截面用有限值中位数填补，全缺补0；原始无穷值保留，Y和OHLC不填补。
- `close5d`、`open5d`分别训练，信号t、入场t+1、退出t+6，标签保守t+7成熟；按实际成熟日purge。
- 五组静态切分；另比较扩展、5/8年滚动训练及1/3/6月更新；四个因子统计基线、九种模型，参数固定。
- 1亿元、五目标袖、共享资金和净库存；前200/留400、10%股数缓冲，部分成交余量持续维护。X/Y、权重、风险扣分、执行价和容量分别作对照。
- 开盘以官方价为主，竞价量未观测，使用首五分钟量作容量代理。保留首柱VWAP执行敏感性。空头另外依赖条件借券和保证金假设。
- 独立检查调整链、标签、模型边界、现金、股数、T+1、费用、容量、日收益及五袖归因；缺少实际权益条款时继续补免费公开证据，不将缺失日假设成除权日。红利口径暂为投资者特定税项之前，不等同于免税声明。

## 环境

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d,full-study]'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

OCR只用于本地扫描公告，可选独立环境使用`rapidocr-onnxruntime==1.4.4`与`pdftoppm`；不修改主训练环境，不上传PDF。

## 复现

完整复现依赖本地原始归档及不可变父版本，仓库不附带行情、模型、预测或明细账本。仅克隆代码不能直接运行全量实验。

在新输出版本中重建数据：

```bash
export PYTHONPATH=src:scripts
python scripts/collect_differential_actions_v52.py
python scripts/extend_event_day_announcements_v52.py
python scripts/parse_differential_actions_v52.py
python scripts/complete_candidate_actions_v54.py
python scripts/run_action_rebuild_v54.py
```

采集脚本保存公告日期、PDF哈希与公式证据；少数跨文档更正/日期笔误由[action_document_links_v52.yaml](config/action_document_links_v52.yaml)逐条说明。无证据时不从价格反推行动。

数据就绪后：

```bash
python scripts/run_current_research.py --phase data
python scripts/run_current_research.py --phase fit
python scripts/collect_entitlement_calendar_v56.py
python scripts/collect_entitlement_alternatives_v56.py --help
python scripts/build_entitlement_registry_v56.py
python scripts/audit_entitlement_inventory_v56.py
python scripts/collect_rights_offers_v58.py
python scripts/archive_rights_offer_pairs_v58.py
python scripts/collect_withdrawn_schedule_v58.py
python scripts/review_withdrawn_schedule_v58.py
python scripts/build_entitlement_registry_v56.py
python scripts/build_rights_registry_v56.py
python scripts/prepare_exact_rights_terms_v58.py
python scripts/run_current_research.py --phase execution --workers 20
python scripts/run_physical_matrix_v58.py --matrix all --workers 32
python scripts/audit_physical_matrix_v58.py "data/processed/a_share_physical_replays_v58_working/<snapshot>"
python scripts/audit_stale_inventories_v58.py "data/processed/a_share_physical_replays_v58_working/<snapshot>"
python scripts/analyze_physical_matrix_v58.py "data/processed/a_share_physical_replays_v58_working/<snapshot>"
python scripts/run_current_research.py --phase analysis
```

已补齐3只股票的摘牌日期，并修复原定分红在登记日前撤销仍留在待核查队列、配股比例经浮点除法可能少算一股的问题。新输入下130组核心和638组完整只多对照已通过核对，8294个账本文件哈希一致，期末陈旧报价检查无待核查项。撤销旧日程不抹去后续实际分红，日频因子/标签及958组模型无需重训。统计按同标签、模型、切分配对，不删除失败案例；五切分有重叠，不当作独立证据。工作报告展示条件研究结果，旧代理回放与最终绩效封板入口仍暂停，特殊事件及借券可实施条件需另外核验。

封板文件拒绝覆盖；修改科学设置须新建版本。后缀v48/v51的构建器与算法由当前配置显式复用，不表示复用旧标签、旧模型或旧绩效。只读分钟接口为`quant_research.audited_minute_view.AuditedMinuteView`。

报告公式预渲染：

```bash
npm install --prefix /tmp/quant-report-math markdown-it markdown-it-texmath katex
node scripts/render_report_html.js /tmp/quant-report-math/node_modules
```

## 公开范围

`src/`为算法，`scripts/`为采集、实验和审计入口，`config/`为协议，`tests/`为合成样本及边界测试，`docs/figures/`为报告图。旧实现留作来源追踪，不作为活动协议。

代码与文档导出到独立空目录：

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

本地`data/`、模型、预测、逐股账本和下载公告不上传。历史留出曾被旧项目查看，本轮隔离不会使它重新成为完全未见的独立验证。
