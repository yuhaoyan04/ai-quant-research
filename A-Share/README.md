# A股截面选股研究平台

当前策略：[PROJECT.md](PROJECT.md)；带预渲染公式和内嵌图表的阅读版：[docs/PROJECT.html](docs/PROJECT.html)。正文只维护已确定方案，不追加实验日志。活动设置以`config/current_research.yaml`的`selected_strategy`为准。

当前审核数据与训练代码闭环，暂停真实模型拟合、策略搜索和回测；活动入口拒绝fit/execution请求。原策略保持Data60的61因子、RankX、RF/ExtraTrees、质量/低风险混合评分、1亿元只多五袖、原价权益账本。2010–2024用于研究，2006–2009仅预热。2025–2026已按冻结方案验证并归档，本轮不新增评估；历史已查看，不能再声称独立未见验证。只多偏好也不是事前择优证明。

## 环境与测试

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d,full-study]'
PYTHONPATH=src:scripts PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

公告文本处理需要`pdftotext`。代码仓库不含行情、PDF、训练表、模型、预测或明细账本；完整数值复现依赖本地数据和不可变快照。

## 核验入口

```bash
export PYTHONPATH=src:scripts
python scripts/run_current_research.py --phase audit
python scripts/verify_historical_release_v75.py --manifest data/processed/a_share_final_holdout_v66/delivery_release.json
```

完成封板的入口只核验，不覆盖旧结果或重跑测试。新研究按独立协议、预先声明对照、全部账户审核的流程进行，证据位于`data/processed/a_share_remaining_audit_v77/`；未达升级门槛不替换当前策略，不写入主报告。旧实验保存在各版本不可变快照，代码保留用于核验，不能将历史候选当当前配置。

审核已覆盖958份预测的全量数值重放、1,110份研究期账本、25份重点权益账户和1,846,777笔成交；另完成10次直接加权OLS数值诊断。修复优化器非有限控制参数绕过检查；未修改当前策略或新增留出期成绩。外部事实缺口记录在本地resolution_register.json，不能标成已证实。

无需本地行情即可执行合成数据闭环：

```bash
PYTHONPATH=src:scripts python scripts/demo_data_contract_v75.py --output /tmp/a-share-data-demo
# 故意改坏标签，下列命令必须以非零状态退出：
PYTHONPATH=src:scripts python scripts/demo_data_contract_v75.py --output /tmp/a-share-data-demo-bad --corrupt-label
```

该样例只验证公司行动尺度、61因子、六标签及截面处理，不训练研究模型、不产生收益成绩。旧源码按原哈希保存在`scripts/legacy/v74/`、`scripts/legacy/v75/`和`scripts/legacy/v76/`，不是活动入口；`config/source_migrations_v75.yaml`、`config/source_migrations_v76.yaml`及`config/source_migrations_v77.yaml`只允许历史Python源码定位，不允许重定向数据或账本。当前审核使用显式异常，`python -O`不能跳过校验。历史成绩与新审核分别封板。

关键资产：`a_share_audited_research_v60/`为原价、因子和标签，`a_share_end_to_end_v60/`为训练链，`a_share_final_holdout_v66/`为四组已冻结历史验证。均位于本地`data/processed/`。

## 报告与公开范围

```bash
npm install --prefix /tmp/quant-report-math markdown-it markdown-it-texmath katex
python scripts/run_remaining_audit_v77.py --phase analysis
python scripts/export_public_project.py --destination /tmp/a-share-public
```

报告上限240行、15000字符，发布时检查公式、连续编号、图表、活动策略及证据，禁止自动追加实验章节。仅导出代码、配置、合成测试、当前报告和汇总图，本地数据不上传。已封板后请使用正式入口核验；直接改写报告需新建版本，不能覆写封板档案。

财报available date为供应商假设，开盘容量、滑点、特殊权益及股息税存在报告中的明确边界；结果尚非稳定alpha或可部署承诺。
