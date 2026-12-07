# A股截面选股研究平台

活动报告：[PROJECT.md](PROJECT.md)；带预渲染公式与内嵌图表的阅读版：[docs/PROJECT.html](docs/PROJECT.html)。活动协议以`config/current_research.yaml`为准。

只多持仓迭代见报告第10节，仅在2010–2024研究区新增50组配对账户；冻结测试期未重跑。第9节事后归因只读取已封板账本，不重训或运行新回测。当前采用Data60的61个已核验基础因子、六列收益标签。研究期958组审核拟合及600组持仓/融资账户确定规则后，单独在2025-01-02至2026-11-25运行4组固定验证：只多/多空 × close5d/open5d。模型只用2025之前已经成熟的标签拟合，验证期不重训、不调参，四组结果完整展示。只多加入满额风险与换手约束，多空逐股记录融券利息、毛股息补偿、送转/配股/换股债务及逾期费用。精确结果见报告，不把可借券条件成绩当作实盘保证。

固定边界：2006–2009只预热，2010–2024研究与选型；用户授权后一次性验证2025-01-02至2026-11-25，并封存结论。默认研究入口仍拒绝2025之后数据，验证使用独立有界协议。五截止年2020至2024评估到2024年底，区间重叠且反复研究，不是五个独立验证集。因子t日收盘后可得，最早t+1交易，五日标签到t+6，保守t+7成熟并按成熟日期purge。1亿元、五目标袖、真实成交与原价权益账本；复权价仅用于因子/标签。

## 环境

```bash
cd A-Share
python3.12 -m venv .venv
source .venv/bin/activate
SETUPTOOLS_USE_DISTUTILS=local python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d,full-study]'
PYTHONPATH=src:scripts PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

公告转文本需要`pdftotext`；扫描件OCR可选本地独立环境，不上传PDF。分钟下载使用免费公开源；融券市场归档来自上交所、深交所免费历史接口，只有市场已借存量，没有券商新借库存与逐股历史合同费率。

## 复现与核验

完整复现依赖本地行情、公告及父版不可变快照。代码仓库不含行情、训练表、模型、预测或明细账本，仅克隆仓库不能复核全部数值。

```bash
export PYTHONPATH=src:scripts
python scripts/run_long_only_v68.py --phase audit
python scripts/run_final_evaluation_v66.py --verify
```

已有联合封板时，正式入口只核验，避免覆盖过去报告或重跑不同来源的结果。不要绕过正式入口调用技术接入脚本重新拼装测试。未封板时按data、prepare、fit、execution、audit、analysis顺序执行。当前研究复用已经由Data60重训并核验的拟合，持仓/融资变化单独建快照；新科学设置须新建版本。

主要入口：

- Data60：`scripts/run_final_research_v60.py`，已封板的原始数据、因子、标签和拟合链。
- 真实权益与借券成本：`scripts/run_strategy_study_v63.py`、`config/strategy_optimization_v63.yaml`。
- 融券存量规模压力：`scripts/run_strategy_study_v64.py`、`config/strategy_capacity_v64.yaml`。
- 多头侧风险配对：`scripts/run_strategy_study_v65.py`、`config/strategy_long_leg_v65.yaml`。
- 来源：`scripts/collect_share_exchange_v63.py`、`scripts/collect_borrow_market_v63.py`；已封板档案只校验，不重新覆盖下载。
- 最终保留期：`scripts/run_final_evaluation_v66.py --verify`、`config/final_holdout_v66.yaml`。
- 历史研究封板：`scripts/seal_strategy_v65.py --verify`；最终验证封板：`scripts/seal_final_holdout_v66.py --verify`。

本地目录：`data/processed/a_share_audited_research_v60/`为原价/因子/标签，`a_share_end_to_end_v60/prepared_daily/`为直接训练表，`a_share_strategy_v63/`、`a_share_strategy_v64/`、`a_share_strategy_v65/`为活动研究快照与逐股账本。`a_share_final_holdout_v66/`保存最终尾部数据、4个冻结模型、预测、实际权益和四组账户。版本66的`delivery_release.json`联合绑定最终输入、代码、结果及报告，并保留版本65历史研究封板。

报告公式预渲染：

```bash
npm install --prefix /tmp/quant-report-math markdown-it markdown-it-texmath katex
node scripts/render_long_only_v68.js /tmp/quant-report-math/node_modules
```

## 公开范围与边界

```bash
python scripts/export_public_project.py --destination /tmp/a-share-public
```

仅导出代码、配置、合成测试、报告和汇总图。目的目录必须独立且为空；本地数据、PDF、模型、预测、账本、日志不上传。只多未含投资者特定股息税；开盘竞价容量、实际借券供应/费率、配股空头补偿与违约费仍含明确情景假设。旧项目曾看过部分历史留出结果，因此这次只能称为历史保留期验证，不是从未见过的独立验证。封板后若改策略，这段数据也应视为已经用于研究。

最新只多持仓研究：`config/long_only_iteration_v68.yaml`；入口为`PYTHONPATH=src:scripts python scripts/run_long_only_v68.py --workers 24`，封板后再次调用仅校验。仅使用2010–2024与原有预测，已查看的保留期不再用于选型；结论见报告第10节。渲染使用`node scripts/render_long_only_v68.js /path/to/node_modules`。
