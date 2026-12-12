"""Integrate the fixed-score contrasts into one concise current report."""
import json, os, re, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from quant_research.strict_integrity import require, sha256
from quant_research.performance_attribution_v82 import hac_regression
from research_iteration_v83 import B, PARENT, ROOT, save, FAMILY

LABELS = ["close5d", "open5d"]
DISPLAY = {"control": "V82固定对照", "model_weight40": "模型占比40%", "model_only": "去风格打分",
    "model_robust_z": "模型输出稳健Z", "ensemble_cat_forest": "Cat70%＋森林30%", "ensemble_cat_ridge": "Cat70%＋Ridge30%",
    "ensemble_diverse": "Cat50%＋森林25%＋Ridge25%", "actual_sleeve": "按实际袖库存惩罚换手",
    "turnover_double": "L1换手惩罚×2", "buffer20": "股数缓冲20%", "candidate100": "每袖候选100只", "beta080": "beta上限0.80"}


def markdown(headers, rows):
    return pd.DataFrame(rows, columns=headers).to_markdown(index=False, disable_numparse=True)


def selected_characteristics(selected_specs):
    rows = []
    for s in selected_specs:
        folder = B / "physical/accounts" / s["id"]
        n = pd.read_parquet(folder / "nav.parquet")
        p = pd.read_parquet(folder / "positions.parquet")
        eligible = n.trade_date.iloc[20:]
        counts = p.loc[p.shares.gt(0)].groupby("trade_date").security_id.nunique().reindex(eligible, fill_value=0)
        largest = p.groupby("trade_date").value.max()/n.set_index("trade_date").nav
        rows.append(dict(label=s["label"], cut=s["cut"], mean_names=float(counts.mean()), max_name_weight=float(largest.reindex(eligible).max())))
    frame = pd.DataFrame(rows); frame.to_csv(B / "selected_holdings_characteristics.csv", index=False)
    return "；".join(f"{label}平均持股数的五切分中位数{g.mean_names.median():.0f}只，观察到的最大单股净值权重{g.max_name_weight.max():.2%}" for label, g in frame.groupby("label"))


def attribution(selected_specs):
    benchmark = pd.read_parquet(PARENT / "benchmark_total_return/csi300_total_return.parquet").set_index("trade_date").total_return
    benchmark.index = pd.DatetimeIndex(benchmark.index).as_unit("ns"); rows = []
    for s in selected_specs:
        n = pd.read_parquet(B / "physical/accounts" / s["id"] / "nav.parquet")
        prior = pd.read_parquet(PARENT / "physical/accounts" / f'modular82__{s["label"]}__{s["cut"][:4]}__prior_only' / "nav.parquet")
        require(n.trade_date.equals(prior.trade_date), "Attribution calendar differs")
        index = pd.DatetimeIndex(pd.to_datetime(n.trade_date)).as_unit("ns")
        market = benchmark.reindex(index).to_numpy(); y = n["return"].to_numpy()
        capm = hac_regression(y, market, 20)
        style = hac_regression(y, np.column_stack([market, prior["return"].to_numpy()]), 20)
        rows.append(dict(label=s["label"], cut=s["cut"], market_beta=capm["beta"][0],
            market_alpha_annual=capm["alpha_annual_arithmetic"], market_alpha_t=capm["alpha_t_hac"],
            style_adjusted_alpha_annual=style["alpha_annual_arithmetic"], style_adjusted_alpha_t=style["alpha_t_hac"]))
    frame = pd.DataFrame(rows); frame.to_csv(B / "selected_performance_attribution.csv", index=False)
    return frame


def figures(selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    dest = ROOT / "docs/figures/research_v83"; dest.mkdir(parents=True, exist_ok=True)
    paths = {"V82": lambda l: PARENT / "physical/accounts" / f"modular82__{l}__2020__full_catboost",
             "Selected": lambda l: B / "physical/accounts" / f"iteration83__{l}__2020__{selected}"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="col")
    fig2, ax2 = plt.subplots(1, 2, figsize=(13, 4))
    for j, label in enumerate(LABELS):
        for k, (name, path) in enumerate(paths.items()):
            f = pd.read_parquet(path(label) / "nav.parquet"); d = pd.to_datetime(f.trade_date)
            wealth = f.nav.to_numpy()/1e8; dd = 1-wealth/np.maximum.accumulate(np.r_[1., wealth])[1:]
            axes[0,j].plot(d, wealth, label=name, linewidth=1.6)
            axes[1,j].plot(d, -100*dd, label=name, linewidth=1.1)
            years = sorted(d.dt.year.unique()); r = []
            for year in years:
                ix = np.flatnonzero(d.dt.year.eq(year)); opening = 1e8 if ix[0]==0 else f.nav.iloc[ix[0]-1]
                r.append(100*(f.nav.iloc[ix[-1]]/opening-1))
            ax2[j].bar(np.arange(len(years))+(k-.5)*.35, r, width=.35, label=name)
            ax2[j].set_xticks(np.arange(len(years)), years)
        axes[0,j].set_title(label); axes[0,j].set_ylabel("NAV / initial capital")
        axes[1,j].set_ylabel("Drawdown (%)"); axes[0,j].legend()
        axes[1,j].set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"))
        axes[1,j].xaxis.set_major_locator(mdates.YearLocator()); axes[1,j].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax2[j].set_title(label); ax2[j].set_ylabel("Calendar-year net return (%)"); ax2[j].legend()
    for ax in axes.ravel(): ax.grid(alpha=.2)
    for ax in ax2: ax.axhline(0, color="gray", linewidth=.7)
    for f, name in [(fig, "final_nav.png"), (fig2, "annual_returns.png")]:
        f.tight_layout(); f.savefig(dest/name, dpi=150); plt.close(f)


def main():
    for stage in ["analysis", "signal_audit", "diagnostic", "stress"]:
        require(json.loads((B / f"{stage}_acceptance.json").read_text())["status"] == "PASS", "Missing " + stage)
    selection = json.loads((B / "selection.json").read_text()); selected = selection["selected"]
    plan = json.loads((B / "plan.json").read_text()); a = pd.read_csv(B / "paired_summary.csv")
    allaccounts = pd.read_csv(B / "accounts.csv"); chosen = [s for s in plan["specs"] if s["variant83"]==selected]
    require(len(chosen)==10, "Missing final pairs")
    final_name = "full_catboost" if selected=="control" else "full_catboost__"+selected
    def pair(v, key="sharpe_median", percentage=False):
        values = [a.loc[a.variant.eq(v)&a.label.eq(l), key].iloc[0] for l in LABELS]
        return " / ".join(f"{x:.1%}" if percentage else f"{x:.3f}" for x in values)
    rows = []
    for variant in dict.fromkeys(s["variant83"] for s in plan["specs"]):
        g = a.loc[a.variant.eq(variant)]
        rows.append([DISPLAY[variant], pair(variant), pair(variant, "annual_turnover_median"),
                     pair(variant, "mean_gross_median", True), "固定对照" if variant=="control" else "通过" if g.passed.all() else "未通过"])
    table = markdown(["单项改动", "净Sharpe close / open", "年换手 close / open", "暴露 close / open", "双标签门槛"], rows)
    mult = pd.read_csv(B / "multiplicity_diagnostic.csv")
    conclusion = ("无候选同时通过双标签门槛，保留V82。局部改善不直接升级。" if selected=="control" else
        f"{DISPLAY[selected]}通过双标签经济门槛，成为本轮研究候选；相对V82的共同区块多重比较p值（close/open）为"+
        " / ".join(f"{mult.loc[mult.variant.eq(selected)&mult.label.eq(l),'p_familywise'].iloc[0]:.3f}" for l in LABELS)+"，仍不称独立验证。")
    report = (PARENT / "publication/PROJECT.md").read_text()
    # Renumber only captions after the inserted table. Existing figures remain ordered.
    for number in [9, 8, 7]: report = report.replace(f"**表 {number}　", f"**表 {number+1}　")
    addition = "### 固定预测后的组合与模型混合对照\n\n"
    addition += r"V83新增120个账户，复用已审计预测。除表列改动外，数据、1亿元、五袖、成本及成交约束固定。森林采用240列RF/ET均秩，Ridge采用197列；混合比例预设，不按测试结果拟合。稳健Z为$\operatorname{clip}((\hat y-\operatorname{median}(\hat y))/(1.4826\operatorname{MAD}(\hat y)),-3,3)/3$；MAD为0时依次用IQR/1.349、全0回退。它同时改变模型相对强度，不能只归因于形状变换。模型占比改变时，其余风格比例不变。"+"\n\n"
    addition += "V82的L1参照为上一轮目标，属于目标平滑；实际袖方案改用执行前经济持股，仍不等同于全账户换手最小化。去风格打分仍保留风险和成交约束。\n\n"
    addition += "**表 7　本轮五组配对中位数，close/open并列；V82固定对照为full_catboost。**\n\n"+table+"\n\n"
    diagnostic = pd.read_csv(B / "execution_diagnostics.csv")
    binding = " / ".join(f"{diagnostic.loc[diagnostic.variant.eq('control')&diagnostic.label.eq(l),'beta_binding_fraction'].median():.1%}" for l in LABELS)
    addition += "升级要求两标签中位Sharpe各提高至少0.02、各赢4/5组、最坏回撤与CAGR中位数不变差、所有平均暴露≥90%且中位暴露至多减少1个百分点。"+conclusion+f" V82的beta上限激活比例中位数为{binding}，放宽上限未必改变仓位。\n\n"
    report = report.replace("## 6. 完整策略及结论", addition+"## 6. 完整策略及结论")
    report = report.replace("**表 6　权重配对比较；相同模型、信号、费用和容量。**", "**表 6　V82权重配对比较；固定61列森林组合、信号、费用和容量。**")
    report = report.replace("候选库279列；本轮确定的研究方案为 **full_catboost**", f"候选库279列；V83另完成120个固定预测账户，本轮确定的研究方案为 **{final_name}**")
    report = report.replace("630个账户的独立账本差异均小于0.000001元，10个控制账户净值逐值重现。", "630个原账户及120个新增账户均通过独立账本复算；新增10个控制账户精确重现V82，360个信号截面通过独立公式检查。")
    characteristics = selected_characteristics(chosen); attr = attribution(chosen)
    if selected != "control":
        s = chosen[0]; model_amount = s["model_weight"]; style = (1-model_amount)/.8
        report = report.replace("s_i=0.20m_i+0.25q_i-0.25v_i-0.30b_i", f"s_i={model_amount:.3f}m_i+{.25*style:.3f}q_i-{.25*style:.3f}v_i-{.30*style:.3f}b_i")
        report = report.replace("0.0015\\lVert w-p\\rVert_1", f"{s['turnover_cost']:.4f}\\lVert w-p\\rVert_1")
        report = report.replace("每袖200候选，旧成员在400名内保留，股数变化≤10%不调", f"每袖{s['names_total']}候选，旧成员在{2*s['names_total']}名内保留，股数变化≤{s['resize_band']:.0%}不调")
        report = report.replace("beta上限0.65", f"beta上限{s['beta_cap']:.2f}")
        report = report.replace("各模型输出先转当日截面秩；森林组合等权混合两模型秩。", f"最终模型混合为{s['model_mix']}，各模型先转截面秩后混合；模型输出变换为{s['output_transform']}。")
        if s["cost_reference"]=="actual_sleeve":
            report = report.replace("q为盈利/账面", "p为执行前已确认的本袖经济持股按决策报价折成的权重；未交付送转股计入，现金应收不当成股票。q为盈利/账面")
        continuous = allaccounts.loc[allaccounts.variant83.eq(selected)&allaccounts.cut.eq("2020-01-01")]
        text = "；".join(f"{r.label}：Sharpe {r.sharpe:.3f}、CAGR {r.cagr:.2%}、回撤{r.max_drawdown:.2%}" for r in continuous.sort_values("label").itertuples())
        report = re.sub(r"最长的2020–2024连续账户为.*?五切分中位数不等于这条五年连续业绩。", "最长的2020–2024连续账户为"+text+"。五切分中位数不等于这条五年连续业绩。", report)
        report = re.sub(r"close5d平均持股数的五切分中位数.*?候选数与实际持股数不同", characteristics+"。候选数与实际持股数不同", report)
        finalrows = []
        for v in ["control", selected]:
            for label in LABELS:
                r = a.loc[a.variant.eq(v)&a.label.eq(label)].iloc[0]
                finalrows.append(["V82" if v=="control" else final_name, label, f"{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]", f"{r.cagr_median:.2%}", f"{r.calmar_median:.3f}", f"{r.max_drawdown_max:.2%}", f"{r.annual_turnover_median:.1f}"])
        newtable = markdown(["方案", "标签", "净Sharpe中位数 [最小, 最大]", "CAGR中位数", "Calmar中位数", "最坏回撤", "年换手"], finalrows)
        report = re.sub(r"(\*\*表 8　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+", lambda m: m[1]+newtable+"\n", report)
        attrrows = []
        for r in attr.loc[attr.cut.eq("2020-01-01")].itertuples():
            attrrows.append([final_name, r.label, f"{r.market_beta:.2f}", f"{r.market_alpha_annual:.2%}", f"{r.market_alpha_t:.2f}", f"{r.style_adjusted_alpha_annual:.2%}", f"{r.style_adjusted_alpha_t:.2f}"])
        atable = markdown(["方案", "标签", "市场β", "市场调整α", "HAC t", "再控制风格α", "HAC t"], attrrows)
        report = re.sub(r"(\*\*表 9　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+", lambda m: m[1]+atable+"\n", report)
        figures(selected)
        report = report.replace("docs/figures/research_v82/final_nav.png", "docs/figures/research_v83/final_nav.png").replace("docs/figures/research_v82/annual_returns.png", "docs/figures/research_v83/annual_returns.png")
        report = report.replace("展示控制、所选及仅风格账户", "展示V82固定对照与本轮所选账户")
        report = re.sub(r"最终设置：full（279列）.*?各模块最好的设置未经联合回测不能直接拼接。", f"最终设置：{final_name}；279列Cat为主，{DISPLAY[selected]}，其余沿用V82。各模块最好的设置未经联合回测不能直接拼接。", report)
        report = re.sub(r"五切分净Sharpe中位数，所选close/open为.*?控制为1.222 / 1.156。", f"五切分净Sharpe中位数，当前close/open为{pair(selected)}，V82固定对照为{pair('control')}。", report)
        stress = json.loads((B / "stress_acceptance.json").read_text())["rows"]
        st = pd.DataFrame([dict(r["result"], label=r["label"], scenario=r["scenario"]) for r in stress])
        sr = []
        for (label, scenario), g in st.groupby(["label", "scenario"]):
            sr.append([label, "参与率1%" if scenario=="capacity_one_percent" else "冲击系数1.0", f"{g.sharpe.median():.3f} [{g.sharpe.min():.3f}, {g.sharpe.max():.3f}]", f"{g.max_drawdown.max():.2%}", f"{g.mean_gross.median():.1%}"])
        stable = markdown(["标签", "固定压力条件", "净Sharpe中位数 [最小, 最大]", "最坏回撤", "实际暴露中位数"], sr)
        report = re.sub(r"(\*\*表 10　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+", lambda m: m[1]+stable+"\n", report)
        report = report.replace("2024年贡献最大，2020年两标签的年度收益都为负；这些结果不能概括成每年稳定盈利。", "图5按真实连续账户拆分年度收益；不同年度贡献不同，不能概括成每年稳定盈利。")
        report = re.sub(r"原协议要求两标签Sharpe中位数均提高.*?未通过保留控制。", "本轮按表7预先固定的更严格双标签经济门槛升级；V82原选型与全部失败案例保持归档。", report)
        report = report.replace("本轮63方案共同用20日循环区块、2000次、种子42评价相对控制收益，多重比较校正p值：close5d=0.935；open5d=0.336。", "V82原63方案的诊断另存原档；V83新增11候选共同用20日循环区块、2000次、种子83评价相对V82的收益增量，p值见表7后的结论。")
    report = report.replace("本轮登记850个拟合", "V82登记850个拟合").replace("本轮63方案共同用", "V82原63方案共同用")
    report = report.replace("[完整配对统计](data/processed/a_share_research_v82/paired_summary.csv)", "[本轮配对统计](data/processed/a_share_research_v83/paired_summary.csv)")
    report = report.replace("[有效设置及账户结果](data/processed/a_share_research_v82/accounts_resolved.csv)", "[本轮账户结果](data/processed/a_share_research_v83/accounts.csv)")
    require(len(report.splitlines()) <= 300 and len(report) <= 19000, "Report exceeds concise budget")
    (ROOT / "PROJECT.md").write_text(report)
    settings = dict(chosen[0]); settings.update(name=final_name, input="rank", target="median", training_policy="static", factor_count=279,
        execution="unchanged_v81_actual_ledger", plan_sha256=sha256(B / "plan.json"), production_approved=False)
    settings["component_pools"] = {name: dict(pool=FAMILY[name][0], model=FAMILY[name][1]) for name in settings["model_mix"]}
    save(B / "final_strategy.json", settings)
    (ROOT / "config/final_strategy_v83.yaml").write_text(yaml.safe_dump(settings, sort_keys=False, allow_unicode=True))
    current = yaml.safe_load((PARENT / "publication/config/current_research.yaml").read_text())
    current.update(version="strategy_iteration_v83", active_research_entry="scripts/run_iteration_v83.py", active_execution_entry=None,
        active_research_protocol="config/iteration_v83.yaml", selected_strategy=settings, report_evidence=str(B.relative_to(ROOT)),
        delivery_release=str((B / "delivery_release.json").relative_to(ROOT)), report_publisher="scripts/publish_iteration_v83.py",
        models=list(dict.fromkeys(FAMILY[name][1] for name in settings["model_mix"])),
        protocol_resolution="config/final_strategy_v83.yaml")
    (ROOT / "config/current_research.yaml").write_text(yaml.safe_dump(current, sort_keys=False, allow_unicode=True))
    readme = (PARENT / "publication/README.md").read_text().replace("研究方案：full_catboost", "研究方案："+final_name)
    (ROOT / "README.md").write_text(readme)
    subprocess.run(["node", "scripts/render_iteration_v83.js", os.environ.get("QUANT_REPORT_NODE_MODULES", "/tmp/quant-report-math/node_modules")], cwd=ROOT, check=True)
    save(B / "publication_acceptance.json", dict(status="PASS", source_sha256=sha256(__file__), selected=selected,
        final_strategy=final_name, report_sha256=sha256(ROOT / "PROJECT.md"), holdout_accessed=False))
    print("Published", final_name, len(report.splitlines()), "lines", flush=True)


if __name__ == "__main__": main()
