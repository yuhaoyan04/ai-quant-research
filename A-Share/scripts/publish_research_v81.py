"""Audit every new account and publish the research-period comparison."""
import json
import shutil
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files
from quant_research.account_audit_v77 import reconcile
from audit_remaining_v77 import readflows
from rebuild_research_v81 import B, save


def run():
    accepted = json.loads((B / "replay_acceptance.json").read_text())
    require(accepted["status"] == "PASS" and len(accepted["rows"]) == 40, "Incomplete account comparison")
    from analyze_final_holdout_v66 import interval
    from quant_research.research_prices_v81 import asof_prices
    source = ROOT / "data/processed/a_share_audited_research_v60"
    for name in ["restored_raw_bars.parquet", "bse_raw_bars.parquet"]:
        link = B / name
        if not link.exists():
            link.symlink_to(source / name)
    history = pd.read_parquet(B / "history.parquet")
    asof_prices(history, "2024-12-31").to_parquet(B / "adjusted_prices_20241231.parquet", index=False)
    del history
    from quant_research.strict_minute_view import StrictMinuteView
    from quant_research.research_prices_v81 import minute_prices_asof
    parent = ROOT / "data/processed/a_share_final_replay_v78/delivery_release.json"
    expected = dict(json.loads(parent.read_text())["files"])
    for name in ["history.parquet", "restored_raw_bars.parquet", "bse_raw_bars.parquet"]:
        expected[str((B / name).relative_to(ROOT))] = sha256(B / name)
    save(B / "minute_view_manifest.json", dict(files=expected))
    view = StrictMinuteView(B, ROOT, release=B / "minute_view_manifest.json")
    minute_cases = []
    for instrument, day, cutoff in [("sh.600519", "2024-06-19", "2024-06-19"),
                                    ("sh.600519", "2024-06-18", "2024-06-19"),
                                    ("sz.000018", "2013-06-21", "2013-06-21")]:
        raw = view.day(instrument, day)
        adjusted = minute_prices_asof(view, instrument, day, cutoff)
        require(np.array_equal(raw.shares, adjusted.shares) and np.array_equal(raw.amount, adjusted.amount),
                "Minute adjustment altered actual quantity")
        if day == cutoff:
            valid = adjusted.quote_valid
            require(np.allclose(adjusted.loc[valid, "qfq_close"], adjusted.loc[valid, "close"], rtol=0, atol=1e-12),
                    "Same-day as-of anchor uses future action")
        minute_cases.append(dict(instrument=instrument, day=day, cutoff=cutoff, bars=len(adjusted),
                                 multiplier=float(adjusted.qfq_multiplier.iloc[0])))
    save(B / "minute_view_acceptance.json", dict(status="PASS", cases=minute_cases))
    source_plan = json.loads((ROOT / "data/processed/a_share_remaining_audit_v77/detail_plan.json").read_text())
    originals = {Path(name).parent.name: (ROOT / name).parent for name in source_plan["accounts"]
                 if "/a_share_account_risk_v74/" in name and "__control/" in name}
    results = []
    for item in accepted["rows"]:
        folder = B / "replay_f64/accounts" / item["id"]
        r = json.loads((folder / "receipt.json").read_text())
        verify_files(folder, r["files"])
        frames = {name: pd.read_parquet(folder / (name + ".parquet")) for name in
                  ["nav", "positions", "fills", "claims", "sleeves"]}
        require(pd.to_datetime(frames["nav"].trade_date).max() < pd.Timestamp("2025-01-01"), "Research boundary exceeded")
        errors = reconcile(frames["nav"], frames["positions"], frames["fills"], frames["claims"],
                           readflows(folder), frames["sleeves"])
        reproduction_error = None
        if r["spec"]["depth"] == 12 and r["spec"]["execution_scenario"] == "reference":
            original_id = item["id"].replace("research81", "account74").removesuffix("__d12")
            old = pd.read_parquet(originals[original_id] / "nav.parquet")
            current_nav = frames["nav"]
            require(current_nav.trade_date.equals(old.trade_date), "Baseline account calendar changed")
            columns = ["nav", "cash", "return", "fees", "slippage", "overnight_pnl", "intraday_pnl", "corporate_action_pnl"]
            reproduction_error = float(np.max(np.abs(current_nav[columns].to_numpy() - old[columns].to_numpy())))
            require(reproduction_error < 1e-5, "Baseline ledger differs from frozen reference: " + str(reproduction_error))
        lower, upper = interval(frames["nav"]["return"].to_numpy())
        result = dict(r["result"], ledger_max_error=max(errors.values()), baseline_reproduction_max_error=reproduction_error,
                      sharpe_block95_lower=lower, sharpe_block95_upper=upper)
        results.append(result)
    full = pd.DataFrame(results)
    full.to_csv(B / "all_accounts.csv", index=False)
    f = full.loc[full.execution_scenario.eq("reference")].copy()
    f.to_csv(B / "accounts.csv", index=False)
    summaries = []
    for (label, depth), group in f.groupby(["label", "depth"]):
        require(len(group) == 5 and group.cut.nunique() == 5, "Missing fold")
        row = dict(label=label, depth=int(depth))
        for metric in ["sharpe", "cagr", "calmar", "max_drawdown", "annual_turnover"]:
            row.update({metric + "_median": float(group[metric].median()),
                        metric + "_min": float(group[metric].min()), metric + "_max": float(group[metric].max())})
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(B / "summary.csv", index=False)
    paired = f.pivot(index=["label", "cut"], columns="depth", values=["sharpe", "max_drawdown"])
    paired[("delta", "sharpe")] = paired[("sharpe", 16)] - paired[("sharpe", 12)]
    promote = all((paired.loc[label, ("delta", "sharpe")].median() > 0 and
                   (paired.loc[label, ("delta", "sharpe")] > 0).sum() >= 4 and
                   paired.loc[label, ("max_drawdown", 16)].max() <= paired.loc[label, ("max_drawdown", 12)].max())
                  for label in ["close5d", "open5d"])
    selected = 16 if promote else 12
    save(B / "selection.json", dict(selected_depth=selected, declared_primary_depth=12,
                                  criterion_passed=bool(promote), research_only=True))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = ROOT / "docs/figures/research_v81"
    figs.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
    benchmark = pd.read_parquet(ROOT / "data/processed/a_share_benchmark_repair_v80/benchmark_indices.parquet")
    benchmark = benchmark.loc[benchmark.trade_date.ge("2020-01-01") & benchmark.instrument_id.eq("sh.000300")].sort_values("trade_date")
    benchmark_nav = benchmark.close / benchmark.close.iloc[0]
    for column, label in enumerate(["close5d", "open5d"]):
        for depth in [12, 16]:
            row = f.loc[f.label.eq(label) & f.depth.eq(depth) & f.cut.eq("2020-01-01")].iloc[0]
            nav = pd.read_parquet(B / "replay_f64/accounts" / row.id / "nav.parquet")
            axes[0, column].plot(nav.trade_date, nav.nav / 1e8, label=f"depth {depth}")
            peak = np.maximum.accumulate(np.r_[1e8, nav.nav])[1:]
            axes[1, column].plot(nav.trade_date, nav.nav / peak - 1)
        axes[0, column].plot(pd.to_datetime(benchmark.trade_date), benchmark_nav, ls="--", color="gray",
                             label="CSI300 price only")
        axes[0, column].set_title(label + " | 2020 cutoff research replay")
        axes[0, column].legend()
        for ax in axes[:, column]:
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("NAV / initial capital")
    axes[1, 0].set_ylabel("Drawdown")
    fig.tight_layout()
    fig.savefig(figs / "paired_nav.png", dpi=160)
    plt.close(fig)
    sensitivity_rows = []
    for (label, scenario), group in full.loc[full.depth.eq(12)].groupby(["label", "execution_scenario"]):
        sensitivity_rows.append(dict(label=label, scenario=scenario, sharpe=float(group.sharpe.median()),
                                     cagr=float(group.cagr.median()), drawdown=float(group.max_drawdown.max()),
                                     long_exposure=float(group.mean_long.median())))
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(B / "execution_sensitivity.csv", index=False)
    generate_report(f, summary, selected, sensitivity)
    import yaml
    current = yaml.safe_load((ROOT / "config/current_research.yaml").read_text())
    current.update(version="research_reproduction_v81", status="RESEARCH_ONLY_AWAITING_USER_REVIEW",
                   active_research_entry="scripts/run_research_v81.py", active_execution_entry="scripts/run_research_v81.py",
                   active_research_protocol="config/research_v81.yaml", delivery_release=str((B / "delivery_release.json").relative_to(ROOT)),
                   daily=str((B / "daily").relative_to(ROOT)), prepared=str((B / "inputs").relative_to(ROOT)),
                   report_evidence=str(B.relative_to(ROOT)), report_publisher="scripts/publish_research_v81.py",
                   report_renderer="scripts/render_research_v81.js", new_fitting_enabled=True,
                   parameter_search_enabled=False, selected_depth=selected,
                   benchmark_research="data/processed/a_share_benchmark_repair_v80/benchmark_indices.parquet")
    current["five_minute_view"] = "quant_research.strict_minute_view.StrictMinuteView"
    current["five_minute_data_root"] = str(B.relative_to(ROOT))
    current["source_data_release"] = current.get("source_data_release", current["release"])
    current["release"] = str((B / "data_acceptance.json").relative_to(ROOT))
    current["logical_data_release"] = str((B / "data_acceptance.json").relative_to(ROOT))
    current["selected_strategy"].update(protocol="config/research_v81.yaml", max_depth=selected,
                                        status="RESEARCH_ONLY_PENDING_USER_REVIEW")
    current["active_evaluation_entry"] = None
    current["active_evaluation_protocol"] = None
    current["holdout"]["evaluation_completed"] = False
    current["holdout"]["historical_evaluation_previously_completed"] = True
    current["holdout"].update(outcome_evaluation_enabled=False, model_fitting_enabled=False,
                              model_selection_enabled=False, previously_observed=True)
    current = {key: current[key] for key in [
        "version", "status", "active_research_entry", "active_execution_entry", "active_research_protocol",
        "daily", "prepared", "five_minute_view", "five_minute_data_root", "factor_columns", "factor_count", "models", "labels", "capital_cny",
        "gross_target", "horizon", "entry", "label_exit", "label_known", "selected_depth", "selected_strategy",
        "source_data_release", "release", "logical_data_release", "delivery_release", "benchmark_research",
        "holdout", "active_evaluation_entry", "active_evaluation_protocol", "report", "report_evidence",
        "report_publisher", "report_renderer", "report_reading_copy", "production_approved"]}
    (ROOT / "config/current_research.yaml").write_text(yaml.safe_dump(current, sort_keys=False, allow_unicode=True))
    (ROOT / "README.md").write_text(
        "# A股横截面选股研究\n\n"
        "研究区间2010–2024，收盘信号预测下一交易日起五日收益。61因子、RankX、RF/ExtraTrees、"
        "质量及低风险评分、五袖组合与原价权益账本。\n\n"
        "报告见[PROJECT.md](PROJECT.md)，阅读版见[docs/PROJECT.html](docs/PROJECT.html)。\n\n"
        "当前协议为config/research_v81.yaml，统一入口为scripts/run_current_research.py。"
        "已完成版本只做哈希验收。完整复现需要本地行情，代码导出不包含数据和模型。\n\n"
        "\x60\x60\x60bash\n"
        "python3.12 -m venv .venv\n"
        "SETUPTOOLS_USE_DISTUTILS=local .venv/bin/python -m pip install -c requirements-dev.lock -e '.[dev,market-data,close1d,full-study]'\n"
        "export PYTHONPATH=src:scripts\n"
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q\n"
        ".venv/bin/python scripts/run_current_research.py --phase audit\n"
        "\x60\x60\x60\n\n"
        "2025–2026追加评估等待用户审核。此前历史结果已有查看记录。"
        "历史财务可用日期、竞价容量和冲击校准的假设在报告披露。\n")
    # Rendering reuses the established renderer and writes evidence in this revision.
    renderer = ROOT / "scripts/render_research_v81.js"
    require(renderer.exists(), "Missing reviewed report renderer")
    subprocess.run(["node", str(renderer), "/tmp/quant-report-math/node_modules"], cwd=ROOT, check=True)
    save(B / "analysis_acceptance.json", dict(status="PASS", accounts=40, selection=selected,
                                            source_sha256=sha256(__file__), holdout_accessed=False))


def generate_report(accounts, summary, selected, sensitivity):
    data = json.loads((B / "data_acceptance.json").read_text())
    fits = json.loads((B / "fit_acceptance.json").read_text())["results"]
    table = []
    for r in summary.to_dict("records"):
        table.append(f"| {r['label']} | {r['depth']} | {r['sharpe_median']:.3f} [{r['sharpe_min']:.3f}, {r['sharpe_max']:.3f}] | "
                     f"{r['cagr_median']:.2%} | {r['calmar_median']:.3f} | {r['max_drawdown_max']:.2%} | {r['annual_turnover_median']:.1f} |")
    ic = pd.DataFrame([dict(label=r["task"][0], family=r["task"][2], depth=r["task"][3], ic=r["daily_ic"]) for r in fits])
    ic_rows = []
    for key, group in ic.groupby(["label", "family", "depth"]):
        ic_rows.append(f"| {key[0]} | {key[1]} | {key[2]} | {group.ic.median():.4f} [{group.ic.min():.4f}, {group.ic.max():.4f}] |")
    headline_rows = summary.loc[summary.depth.eq(selected)].set_index("label")
    headline = (f"本轮采用树深{selected}。只多方案在五组研究切分中的净Sharpe中位数为"
                f"close5d的{headline_rows.loc['close5d', 'sharpe_median']:.3f}、"
                f"open5d的{headline_rows.loc['open5d', 'sharpe_median']:.3f}。"
                "基线预测与账本均已数值复现，模型增量收益仍需后续样本检验。")
    scenario_names = {"reference": "基准口径", "impact_double": "冲击加倍",
                      "capacity_one_percent": "参与率1%"}
    stress_table = []
    for row in sensitivity.to_dict("records"):
        stress_table.append(f"| {row['label']} | {scenario_names[row['scenario']]} | {row['sharpe']:.3f} | "
                            f"{row['cagr']:.2%} | {row['drawdown']:.2%} | {row['long_exposure']:.2%} |")
    intervals = []
    for label in ["close5d", "open5d"]:
        row = accounts.loc[accounts.label.eq(label) & accounts.depth.eq(selected) & accounts.cut.eq("2020-01-01")].iloc[0]
        intervals.append(f"{label}为[{row.sharpe_block95_lower:.3f}, {row.sharpe_block95_upper:.3f}]")
    text = r"""# A股横截面选股研究

## 1. 研究目标与结论

用每日收盘后可用的信息预测下一交易日起的五日收益，构建1亿元只多组合，评估选股、换手和执行成本如何共同决定收益。本轮复建数据、重新训练森林并重放研究期账户，待审核后决定是否追加历史保留期评估。历史保留期已有查看记录，研究结论按复用数据解释。

研究区间为2010–2024年，2006–2009年用于预热。两种标签、五个静态时间切分、两种森林树深组成固定比较，候选参数在本轮训练前登记。所有结果使用交易约束后的净收益。

![图 1 信号、组合、成交及权益账本的时序。](docs/figures/final_strategy_v74/workflow.png)

*图 1　收盘后形成信号，下一交易日执行，实际现金与持股决定每日净值。*

__HEADLINE__

## 2. 原始数据与除权除息

日频OHLC、成交股数、成交额、换手和估值来自BaoStock及公开补档。五分钟行情来自OpenFinMind、StockChina-Minute、neigezhu等免费归档并交叉补缺。按稳定证券标识和交易日历连接，保留退市历史。原档、下载记录、哈希、修订证据可追溯。

**表 1　本轮数据范围与处理口径。**

| 数据 | 数量与范围 | 审核口径 |
| --- | --- | --- |
| 日线历史 | 13,916,308行，2006–2024年 | 原价、状态、日期唯一性与几何关系 |
| 研究日表 | 12,448,093行，2010–2024年 | 全市场61因子、6标签重新生成 |
| 模型输入 | 11,448,840行 | 原值、RankX、Z与Y转换重新生成 |
| 五分钟原档 | 644,029,909根、32,210分区 | 原始异常保留，活动视图隔离坏柱 |
| 中证基准 | 沪深300、中证500、中证1000各3,643交易日 | 中证1000的2011年243天由官网补齐并与东方财富核对 |

中证1000在2014年10月17日前的序列属于发布前回溯数据。它用于描述性比较。市场风险因子使用沪深300。财务估值缺少逐条公告时间和修订记录，本项目采用供应商已完成可用日期筛选的研究假设。

### 公司行动与复权

非单位价格连接必须由已核验的真实生效日和公司行动条款解释，停牌期间的行动在复牌连接时核对累计条款。普通隔夜跳空保留。缺少证据时建立新的价格段，跨段收益标签保持缺失。

设上一交易日收盘为$C_{t-1}$，除权除息日现金比例为$D_t$，送转比例为$b_t$，配股比例和价格为$r_t,K_t$，参考价为

$$
R_t=\frac{C_{t-1}-D_t+r_tK_t}{1+b_t+r_t},\qquad a_t=\frac{R_t}{C_{t-1}}.
$$

以茅台2024-06-19为例，前收1521.50元、每股现金红利30.876元，理论参考价1490.624元，供应商按分给出1490.62元。历史价格连接系数为1490.62/1521.50，当日参考价收益为1501/1490.62−1。实际持股账本按1501元股价及一次现金到账计值。

送转、配股和特殊公司行动采用公告核验的具体条款。交易所参考价的摊薄比例可能与实际持股比例不同，两个口径分别进入价格连接与权益账本。

$$
\widetilde P_s^{(T)}=P_s\prod_{u=s+1}^{T}a_u,\qquad
g_t=\frac{C_t}{R_t}-1.
$$

这里$g_t$为参考价调整后的收益。复权属于按规则消除公司行动机械缺口的价格变换，实际账户收益另外由持股、现金红利和认购支出核算。所有同日分钟价使用相同日频系数，原始股数与成交额保留用于成交模拟。完整分钟复权由StrictMinuteView按新历史表读取，原始柱保持版本归档。提供截至2024年底锚定的展示表，以及按任意历史截止日重新锚定的日频和分钟读取接口。表中adjusted列表示指定asof的前复权价，causal列为原价乘截至当日的累计调整尺度。模型使用后者计算价格比值，避免将未来锚点带入输入。模型预测虽保存为float32，截面归一化统一转float64，避免在持仓取整时放大数值误差。

![图 2 茅台2006–2024年全研究期价格。](docs/figures/full_v60/moutai.png)

*图 2　原价、供应商比例复权和公告核验后复权；下方为对数轴。*

000018在2013-06-21的错收盘9.92已修成10.03，600387的旧下载截断也已修复。北交所80股、368元保留真实股数，均价为4.60元。无成交的延续报价无法生成成交端点。未确认公司行动保持分段，并报告因而缺失的标签。

## 3. 因子、X与Y

使用61个因子，涵盖市值、价值/质量代理、动量、反转、波动、趋势和流动性。示例包括对数流通市值、盈利收益率、账面市值比、20/60日动量、隔夜反转、60日残差波动、市场beta、RSI、MACD、Amihud。完整字段在配置中保存。


**表 2　代表性因子及公式；滚动价格使用当时已知的公司行动调整尺度。**

| 类型 | 代表因子 | 公式 |
| --- | --- | --- |
| 市值 | 对数流通市值 | $\log(C_tV_t/u_t)$，$u$为小数口径换手率 |
| 动量 | 20日动量 | $\widetilde C_t/\widetilde C_{t-20}-1$ |
| 价值/质量代理 | 盈利收益率、ROE代理 | $1/PE_{TTM}$、$PB_{MRQ}/PE_{TTM}$ |
| 波动 | 60日波动、beta | $\operatorname{Std}_{60}(g)$、$\operatorname{Cov}_{60}(g,r_m)/\operatorname{Var}_{60}(r_m)$ |
| 反转 | 隔夜反转 | $1-\widetilde O_t/\widetilde C_{t-1}$ |
| 流动性 | Amihud | $10^8\operatorname{Mean}_{20}(\lvert g_t\rvert/A_t)$，$A$为成交额 |

**表 3　预处理选型的既有研究证据。**

| 比较 | 观察 | 本轮固定口径 |
| --- | --- | --- |
| 原值/Z替代RankX | Ridge、XGB两标签20组中，净Sharpe改善6/20、8/20 | RankX；RF/ET专属全面优劣尚未证明 |
| 广池RF/ET的Y改为收益秩 | IC约0.083升至0.102，close前200条件五日毛收益0.579%降至0.430% | 收益减截面中位数 |
| 实际净仓成本参考下20%模型 vs 仅风格 | close/open的配对ΔSharpe中位数+0.024/−0.006，4/5与2/5改善 | 模型增量收益证据有限 |

既有对照中的模型与因子池范围各有不同，只作为固定候选口径的依据。RF/ET在当前61因子池上的全部XY组合尚未穷举。本轮直接配对比较固定RankX及收益减中位数，检验树深和执行敏感性。

X在当日合格信号截面填有限值中位数，全缺填0。源无穷值保留排序。并列取平均秩，单证券截面置0。缺失Y保留缺失，选股与X填补不看未来Y。模型输入中close5d有效11,294,342条，open5d有效11,316,922条；其余因端点、分段或成熟日不足保持缺失，正负无穷标签均为0条。

$$
X_{i,t}=2\frac{\operatorname{rank}(x_{i,t})-1}{N_t-1}-1,\qquad
Y_{i,t}=y_{i,t}-\operatorname{median}_{j:\,\operatorname{isfinite}(y_{j,t})}y_{j,t}.
$$

$t$收盘后形成因子，最早$t+1$成交，五日同一时钟退出为$t+6$。close端点取14:55柱的收价，open端点为官方开盘价。另保留open1d、close1d、尾盘VWAP1d/5d。

$$
y_t^{close5d}=\frac{\widetilde P_{t+6,14:55}}{\widetilde P_{t+1,14:55}}-1,\qquad
y_t^{open5d}=\frac{\widetilde O_{t+6}}{\widetilde O_{t+1}}-1.
$$

标签统一到$t+7$保守成熟。训练要求成熟日严格早于切分日，按交易日历执行purge。尾部尚未成熟及端点无效的Y不进入训练。复建后因子、端点、全部六标签与预处理矩阵逐项对照已封板参考，验收通过才启动模型训练。独立公式的微小浮点差异曾改变近似并列排名，本轮统一正式因子与分段累积口径，RankX要求逐值一致。

## 4. 模型训练与复杂度对照

五组均从2010年训练，分别在2020、2021、2022、2023、2024年初切分，静态测试至2024年底。测试区间重叠，分别汇报五切分中位数与范围，不能拼接成独立净值。经验超参固定，树深12与16进行预登记的有限比较。

RF与ExtraTrees均为128树、叶最少256、特征比例0.5、bootstrap样本比例0.10、种子42。每个训练日总抽样概率相同，单日内等权。单棵树的日期占比有抽样误差。

$$
p_{i,t}=\frac{1}{Tn_t},\qquad
L(\theta)=\frac{1}{T}\sum_t\frac{1}{n_t}\sum_i\frac{(Y_{i,t}-f_\theta(X_{i,t}))^2}{2}.
$$

本轮重新训练40个森林，并逐份核对训练边界、实际存储的日期权重、80个bootstrap根节点及保存预测。原深度12的20组预测必须复现旧结果，才能将深度16作为有效配对比较。两模型每日输出分别转截面秩，再等权混合。无参数训练期IC方向等权、IC加权及OLS/Ridge/Lasso/ElasticNet、提升树比较保存在既有实验中。OLS共线性下按截断正规方程基线解释。

**表 4　本轮森林日均RankIC，五切分中位数与最小/最大值。**

| 标签 | 模型 | 树深 | 日均RankIC中位数 [最小, 最大] |
| --- | --- | --- | --- |
__IC__

## 5. 组合构建与实际成交

模型混合评分记为$m$，质量代理均秩为$q$，总波动/下行波动/残差波动均秩为$v$，beta秩为$b$，固定评分为

$$
s_i=0.20m_i+0.25q_i-0.25v_i-0.30b_i.
$$

信号日与下单前按可知状态排除ST、*ST、停牌、退市、上市不足30日和已知20日ADV低于5000万元的股票。已有库存按实际权益和交易条件处理。日期级公告从下一交易日起使用。

资金1亿元，股票目标99%，五袖滚动，每日刷新一袖。每袖200候选，旧成员排在400内保留，股数变化不超过10%时维持目标。全部袖共享实际现金、库存及未成交目标。实际持股数由权重解与成交共同决定。

$$
\max_w\ \alpha^\top w-\lambda w^\top\Sigma w-\tau\lVert w-p\rVert_1,\quad
\boldsymbol 1^\top w=1,\quad0\le w_i\le c,\quad\beta^\top w\le B.
$$

$\alpha$由评分秩乘0.002得到，$\lambda=50$对应五日风险，$\tau=0.0015$。$\Sigma$为个股残差方差对角项加市场单因子协方差，风险输入只用信号日已知数据。$p$为刷新袖旧目标，$c=\max(0.03,1/n)$，$B=0.65$；不可行时采用最小可行beta加$10^{-5}$并记录。其余四袖固定；当前主优化采用单市场因子风险近似，尚未约束行业暴露或同时联合优化五袖。旧目标与实际净仓的成本参考对照已有实验，本轮固定旧目标以保持模型比较一致。

独立凸优化器验证目标值与约束，NaN/inf控制参数直接拒绝。目标函数中的换手项是规划惩罚，实际费用按成交另计。缓冲与未成交可能延长个股持有期。

**表 5　执行、权益和净值核算。**

| 环节 | 建模 |
| --- | --- |
| close成交 | 14:45已知报价定量，14:50–14:55真实VWAP加不利价差和冲击 |
| open成交 | 前收及已确认行动定量，官方开盘价加成本；首5分钟量的5%作为竞价容量代理 |
| 数量约束 | 窗口参与率5%、最小交易单位、T+1、涨跌停、部分成交；剩余净目标继续维护 |
| 历史费用 | 按交易日期设置印花税、过户费、经手与证管费；券商净佣金2.313bp，实际子订单最低5元 |
| 滑点 | 半价差至少2bp或半个tick，按已知波动/ADV及累计成交量积分计算平方根冲击，系数0.5 |
| 股东权益 | 原价持股、登记日确认权利、现金与送转按到账/可卖日交付；配股用可用现金认购 |
| 净值 | 每日官方收盘估值，昨日实际库存承担隔夜损益，当日成交后库存承担后续损益 |
| 空头 | 主方案只多；历史多空对照依赖券源假设与8%ACT360借券费及股息补偿 |

价差和冲击通过成交价进入一次净值，滑点列用于归因；经手和证管费并入佣金，相关明细列也只用于归因。权益账本在除息日确认应收，实际到账时应收转现金，股息只计一次。开盘交易也按每日收盘净值计算，不能将新目标权重应用到成交前的隔夜收益。每袖现金、库存、应收合计与总账一致。报价柱无法证明排队或竞价实际可成交量，冲击参数仍需真实成交校准。未计投资者特定股息税。

## 6. 整体策略的研究期结果

**表 6　1亿元只多净收益，五切分中位数与范围；最大回撤列为五组最坏值。**

| 标签 | 树深 | Sharpe中位数 [最小, 最大] | CAGR中位数 | Calmar中位数 | 最坏回撤 | 年换手中位数 |
| --- | --- | --- | --- | --- | --- | --- |
__TABLE__

固定选择规则要求两标签均提高Sharpe中位数、各至少4/5窗口改善且最坏回撤不增加。按规则本轮采用树深__DEPTH__。统计用于研究选型，未来收益需新的样本证据。

![图 3 两种标签与树深的研究期连续净值和回撤。](docs/figures/research_v81/paired_nav.png)

*图 3　训练截止2020年的账户，连续评估2020–2024年；每账户从1亿元现金起步，费用和权益按实际账本计；灰线为不含股息和成本的沪深300价格指数。*

每个账户从现金开始，区间内不按年度重置，期末库存按收盘价计值并保留待执行目标。Sharpe采用252交易日、零无风险利率，CAGR按自然时间计算，Calmar为CAGR除以最大回撤。该研究期反复使用，图表反映历史条件表现。模型评分仅占20%，质量、低波、低beta暴露也贡献收益，稳定模型增量alpha尚未确立。2020切分所选方案的Sharpe以20日循环区块、1000次、种子42估计95%区间，__INTERVALS__；区间只描述收益序列的不确定性，不消除反复选型影响。

**表 7　树深12固定参考方案的执行敏感性，五切分中位数；回撤列为最坏值。**

| 标签 | 情景 | 净Sharpe | CAGR | 最坏回撤 | 平均多头暴露 |
| --- | --- | --- | --- | --- | --- |
__STRESS__

基准采用5%窗口容量、冲击系数0.5。冲击加倍将系数增至1.0，容量收紧将窗口容量降至1%。情景用于暴露执行假设的影响，保留实际现金与部分成交，不按情景挑选宽松口径。暴露指标去掉最初20个建仓日，其他净值指标使用全段。

当前可审核交付包括新复权历史、日频因子与标签表、预处理矩阵、40份新模型、40份新账本及独立审计。原始数据与旧封板证据按版本保留，新增研究结果全部位于本轮目录。历史保留期等待用户审核后决定是否追加评估。
"""
    text = text.replace("__IC__", chr(10).join(ic_rows)).replace("__TABLE__", chr(10).join(table)).replace("__DEPTH__", str(selected)).replace("__INTERVALS__", "；".join(intervals)).replace("__STRESS__", chr(10).join(stress_table)).replace("__HEADLINE__", headline)
    (ROOT / "PROJECT.md").write_text(text)


if __name__ == "__main__":
    run()
