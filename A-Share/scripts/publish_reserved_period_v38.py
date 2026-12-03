"""Integrate the authorized fixed-period evaluation into the single project report."""

from pathlib import Path
from report_version import is_unified_report, legacy_publish_blocked
import gzip
import re
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from quant_research.research_review import checked_file, digest
from fit_rich_factor_study import write_json
from evaluate_reserved_period_v38 import ROOT, P, CONFIG, CFG, load

FIG = ROOT / "docs/figures/reserved_v38"
NAMES = {"sh.000905": "中证500", "sh.000300": "沪深300", "sh.000852": "中证1000"}


def section():
    f = pd.read_csv(P / "period_metrics.csv")
    b = pd.read_csv(P / "benchmark_metrics.csv")
    a = pd.read_csv(P / "alpha_hac.csv")
    d = load(P / "execution_diagnostics.json")
    fit = load(P / "fit/manifest.json")
    audit = load(P / "audit.json")
    ci = load(P / "conditional_intervals.json")
    nav = pd.read_parquet(
        P / "backtest/runs/v38_xgb_final_joint_cash_volume_impact/nav.parquet"
    )
    nav.trade_date = pd.to_datetime(nav.trade_date)
    views = pd.read_parquet(P / "inputs/market_views.parquet")
    views.trade_date = pd.to_datetime(views.trade_date)
    cash_rows = []
    for year, group in nav.groupby(nav.trade_date.dt.year):
        mu = views.loc[views.trade_date.dt.year.eq(year), "market_mean5d"].mean()
        cash_rows.append(
            f"| {year} | {(group.cash/group.nav).mean():.1%} | {group.qp_exposure.mean():.1%} | {mu:.2%} |"
        )
    rows = []
    for r in f.itertuples():
        rows.append(
            f"| {r.period} | {r.observations} | {r.total_return:.2%} | {r.sharpe:.3f} | {r.cagr:.2%} | {r.calmar:.3f} | {r.max_drawdown:.2%} |"
        )
    alpha_rows = []
    selected = a.loc[a.newey_west_lags.eq(20) & a.annual_hurdle.eq(0)]
    for r in selected.itertuples():
        alpha_rows.append(
            f"| {NAMES.get(r.benchmark, '市场＋市值差代理')} | {r.annualized_alpha_arithmetic:.2%} | [{r.annualized_alpha_ci_low:.2%}, {r.annualized_alpha_ci_high:.2%}] | {r.alpha_hac_t_stat:.2f} | {r.beta:.3f} |"
        )
    benchmark_rows = []
    for r in b.itertuples():
        benchmark_rows.append(
            f"| {NAMES.get(r.benchmark,'按策略前一日实际股票仓位匹配的中证500')} | {r.total_return:.2%} | {r.cagr:.2%} | {r.sharpe:.3f} | {r.max_drawdown:.2%} |"
        )
    primary = selected.loc[selected.benchmark.eq("sh.000905")].iloc[0]
    style = selected.loc[selected.model.eq("market_plus_size_proxy")].iloc[0]
    interpretation = (
        "中证500 CAPM 的 alpha 点估计为正"
        if primary.annualized_alpha_arithmetic > 0
        else "中证500 CAPM 的 alpha 点估计不为正"
    )
    significance = (
        "名义 95% 区间高于零"
        if primary.annualized_alpha_ci_low > 0
        else "95% 区间没有完全高于零，不能确认显著正 alpha"
    )
    return (
        r"""### 8.5 授权后的固定留出期评估（v38）

**本次只打开一个事先固定的方案，评价后不调参、不换模型。** 用户于 2026-12-02 明确授权。区间为 2025-01-02 至 2026-11-25，始于 1 亿元现金，跨年不重置，末日按收盘估值，不人为全部平仓。旧项目曾查看截至 2026-09-30 的部分历史结果，因此准确名称是“预留时段验证”，不能恢复为全新独立证据。

| 固定环节 | 本次实际执行 |
|---|---|
| 原框架 | 61 因子、同日中位数/全缺零填补、RankX、五日相对收益 XGB；不是 v37 事后最高方案 |
| 拟合 | 只使用 2025 年前共同成熟的 1d/5d 样本，共 @@TRAIN@@ 行；最后标签可用日 @@KNOWN@@。股票头、市场头与缩放参数各拟合一次，2026 不使用 2025 标签重训 |
| 持仓 | 原联合现金 QP、五袖、缓冲；gamma=4、换手惩罚 15bp、股票/市场收益系数 0.25/0.5；无 PCA 新方案，无空头或融资 |
| 可更新项 | 当时已完成的风险、量额和状态信息可逐日更新；这是实时可得的风控输入，不是用留出标签重新拟合预测模型 |
| 执行 | 14:45 参考、14:49 下单、14:50–14:55 实际窗口；5% 成交上限、部分成交、T+1、锁板、历史费用、eta=0.5 冲击均保留 |
| 状态数据 | 原公告库仅到 2024；追加检索 2024Q4 至末日公告并解析正式摘牌日期，按公告次日可用处理，未由最终退出名单倒推历史排除 |
| 访问控制 | 历史研究入口仍默认封存；本次专用授权限定日期、训练截止和不可选型，输出明确记录已接触留出期 |

**先明确收益时序：模型输出是五日相对收益率，不是价格。** 训练时从端点收益减去同日训练截面中位数。下式 y 是减中位数前的端点收益；当前用次日 14:50–14:55 成交 VWAP 买入、再过五个交易日同窗口退出：

$$
y^{(5)}_{i,t}=\frac{P^{\rm adj,window}_{i,t+6}}{P^{\rm adj,window}_{i,t+1}}-1,\qquad
V_d=C_d+\sum_iq_{i,d}P^{\rm official\ close}_{i,d},\qquad
r_d=\frac{V_d}{V_{d-1}}-1.
$$

若用 1d 举例：周一盘后因子 → 周二尾盘买入 → 周三尾盘退出。100 元买入、当天收盘 101、次日尾盘 102 退出，整笔为 2%；每日记账是 1% 与约 0.9901%，复利后仍为 2%。只计算周二正式收盘到周三尾盘会漏掉第一段。调仓日还须计入新仓尾盘到正式收盘的盈亏。两个独立账本测试验证了这些情形；回测使用现金和实际股数，没有直接拼接五日标签。原始 `pre_close` 是昨收/除权参考价，不是这里的尾盘窗口价格。

| 区间 | 交易日 | 累计净收益 | 净 Sharpe | CAGR | Calmar | 最大回撤 |
|---|---|---|---|---|---|---|
@@PERIODS@@

![固定方案留出期净值、基准与回撤](docs/figures/reserved_v38/nav.png)

| 年份 | 平均实际现金 | QP 平均刷新袖目标股票比例 | 市场头平均五日收益预测 |
|---|---|---|---|
@@CASH_ROWS@@

2025 的高 Sharpe 不能代替全段评价，2026 的表现明显减弱。现金 QP 允许少持仓，市场头平均预测为负，刷新袖目标投资比例本身较低，说明大量现金并非仅由未成交造成。这与低市场 beta、资金收益偏低同时出现。此处是固定账户的诊断，并非另跑市场头消融后证明它是唯一原因；没有把提高仓位作为查看留出结果后的修正。

| 比较基准 | 累计收益 | CAGR | Sharpe | 最大回撤 |
|---|---|---|---|---|
@@BENCHMARKS@@

价格指数为无交易成本的比较基准，均以首个共同收盘点为 1；首日无历史持仓。仓位匹配项使用策略前一日实际股票比例，仅作事后归因，不能当成独立可交易策略或纯选股 alpha。

净策略收益与基准收益的回归定义为：

$$
r^{\rm net}_d-r_f=\alpha+\beta(r^{\rm index}_d-r_f)+\epsilon_d.
$$

下表 alpha 是日截距乘 252 的算术年化值，不是 CAGR 之差；使用 20 日 Newey–West 标准误，另完整保存 5/60 日及 2% 机会成本敏感性。多因子行加入“中证1000减沪深300”市值差代理；未完成行业、价值、动量等完整风格中性化。

| 回归基准 | 年化 alpha | HAC 95% 区间 | alpha t 值 | 市场 beta |
|---|---|---|---|---|
@@ALPHA@@

@@INTERPRETATION@@，@@SIGNIFICANCE@@。加入市场与市值差代理后，alpha 为 @@STYLE@@，t=@@STYLE_T@@。20 日块 bootstrap 的条件 Sharpe 区间为 [@@SR_LO@@, @@SR_HI@@]；这些区间不校正项目既往多轮选型，也不消除旧留出结果已被接触的事实。

**验收与限制。** @@ORDERS@@ 笔委托、@@FILLS@@ 笔成交独立对账，现金、费用、成交上限、日终股数/净值和 QP 时点均通过；平均现金 @@CASH@@，实际委托金额成交比例 @@FILL_RATE@@，2% 机会成本 Sharpe @@HURDLE@@。全候选窗口有 @@FLAGS@@ 个量额/VWAP 越界标记，实际成交使用这些窗口的次数为 0；无效柱由原成交规则拒绝。当前通过 @@TESTS@@ 项测试。

基准采用价格指数，缺少红利再投入口径，可能使相对全收益指数的 alpha 偏高。财报 available-date 假设、公司行动再投资代理、状态识别完整性及冲击参数未经真实订单校准的限制仍保留。正收益不等于正 alpha，正 alpha 点估计也不等于可部署或保证未来有效。本轮结果固定保存，不据此重选方案。

**投资目标纠正：低换手不等于低股票仓位。** 用户在本次评价后明确指出，希望资金保持投资、减少不必要调仓。当前自由现金 QP 的约束是股票权重和不超过 1，允许全部留现金；再叠加负市场收益预测、风险项和换手成本，自然可能选择不买。这是目标设定与用户需求不一致，不能用低波动或低换手掩盖，也不能把本次结果当成接近满仓选股策略的验收。

后续修订须先固定扣除必要费用预留后的股票预算，再在此预算内优化选股、风险与实际持仓变化；市场头退出主策略总仓位控制，保留为研究对照。换手惩罚不能降低投资预算：

$$
\min_{w\ge0}\;-\widehat\alpha^\top w+\frac{\lambda}{2}w^\top\Sigma w+\gamma\lVert w-w^{\rm actual}\rVert_1,
\qquad \sum_iw_i=E,\quad E=1-c_{\rm necessary\ reserve}.
$$

成交能力、现金、涨跌停或股票状态导致预算暂不可达时，须记录可达预算与短缺，不虚构成交或用融资补足；先确定可达投资预算，再优化收益风险与换手。此为依据用户投资目标修订的约束要求，尚未完成实现与历史验收，不宣称已经改善结果。2025–2026 已查看，后续修订回到 2010–2024 研究，不能再次称为首次独立留出验证。

复现：[固定评估协议](config/holdout_evaluation_v38.yaml) · [执行](scripts/evaluate_reserved_period_v38.py) · [独立审计](scripts/analyze_reserved_period_v38.py) · [时序测试](tests/test_tail_execution_accounting.py)。机器结果只在本地 `data/processed/a_share_reserved_evaluation_v38/`。

""".replace("@@TRAIN@@", f"{fit['training_rows']:,}")
        .replace("@@KNOWN@@", fit["last_label_known"][:10])
        .replace("@@PERIODS@@", "\n".join(rows))
        .replace("@@CASH_ROWS@@", "\n".join(cash_rows))
        .replace("@@BENCHMARKS@@", "\n".join(benchmark_rows))
        .replace("@@ALPHA@@", "\n".join(alpha_rows))
        .replace("@@INTERPRETATION@@", interpretation)
        .replace("@@SIGNIFICANCE@@", significance)
        .replace("@@STYLE@@", f"{style.annualized_alpha_arithmetic:.2%}")
        .replace("@@STYLE_T@@", f"{style.alpha_hac_t_stat:.2f}")
        .replace("@@SR_LO@@", f"{ci['sharpe'][0]:.3f}")
        .replace("@@SR_HI@@", f"{ci['sharpe'][1]:.3f}")
        .replace("@@ORDERS@@", f"{audit['orders']:,}")
        .replace("@@FILLS@@", f"{audit['fills']:,}")
        .replace("@@CASH@@", f"{d['mean_cash_weight']:.1%}")
        .replace("@@FILL_RATE@@", f"{d['value_fill_fraction']:.1%}")
        .replace("@@HURDLE@@", f"{d['annual_hurdle_2pct_sharpe']:.3f}")
        .replace("@@FLAGS@@", f"{d['window_range_flag_days']:,}")
        .replace("@@TESTS@@", str(load(P / "tests.json")["tests"]))
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists() or not (P / "tests.json").exists():
        return report
    report = re.sub(r"\n### 8\.5 授权后的固定留出期评估[\s\S]*$", "\n", report, count=1)
    report = re.sub(r"\| 最新预留期评估 \|[^\n]*\n", "", report)
    line = "| 最新预留期评估 | v38：2025–2026-11-25，一个固定方案、仅用 2025 年前标签拟合，结果见第 8.5 节；不据此调参 |\n"
    report = report.replace("| 留出边界 |", line + "| 留出边界 |", 1)
    report = re.sub(r"\| 投资目标纠正 \|[^\n]*\n", "", report)
    report = report.replace(
        "| 留出边界 |",
        "| 投资目标纠正 | 用户要求维持股票预算、减少换手；v38 自由现金版本与此不一致，不视作目标策略验收，预算约束版本待历史核验 |\n| 留出边界 |",
        1,
    )
    report = re.sub(
        r"\| 留出边界 \|[^\n]*",
        "| 留出边界 | v32–v37 未用于留出选型；v38 已明确授权并完成固定方案评价，预留期不能再称未查看 |",
        report,
        count=1,
    )
    notice = "以下第 2–8.4 节保留解封前的研究协议和历史结果，其中封存表述属于对应轮次；最新授权评估及收益时序统一见第 8.5 节。"
    report = re.sub(r"以下第 2–8\.[^\n]*\n\n", "", report)
    report = report.replace(
        "## 2. 整体流程与固定协议", notice + "\n\n## 2. 整体流程与固定协议", 1
    )
    report = re.sub(
        r"当前通过 \d+ 项测试。",
        f"当前通过 {load(P/'tests.json')['tests']} 项测试。",
        report,
    )
    report = (
        re.sub(r"\n{3,}", "\n\n", report.rstrip() + "\n\n" + section()).rstrip() + "\n"
    )
    from publish_invested_budget_v40 import enrich_report as budget_enrich
    from publish_persistent_targets_v41 import enrich_report as intent_enrich

    return intent_enrich(budget_enrich(report))


def publish():
    if legacy_publish_blocked(ROOT):
        return
    audit = load(P / "audit.json")
    tests = load(P / "tests.json")
    if any(tests[k] for k in ["failures", "errors", "skipped"]):
        raise ValueError("Evaluation tests are incomplete")
    for name, sha in tests["test_sources"].items():
        checked_file(ROOT / name, sha)
    if (
        not audit["holdout_accessed"]
        or audit["holdout_label_fitting"]
        or not audit["one_fixed_recipe"]
    ):
        raise ValueError("Unsafe evaluation report")
    checked_file(P / "registered_plan.json", audit["registered_plan_sha256"])
    checked_file(
        ROOT / "scripts/analyze_reserved_period_v38.py", audit["analysis_source_sha256"]
    )
    for name, sha in audit["files"].items():
        checked_file(P / name, sha)
    font = Path("/tmp/quant-report-font.otf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font)
        ).get_name()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    f = pd.read_parquet(P / "paired_daily_returns.parquet")
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 6.5),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    series = [("固定策略", f.strategy_return.to_numpy(), "#087f8c")] + [
        (NAMES[n], f[n].to_numpy(), c)
        for n, c in zip(CFG["benchmarks"], ["#8294a0", "#bd9a4b", "#a278a0"])
    ]
    for name, r, color in series:
        wealth = np.cumprod(1 + r)
        axes[0].plot(f.trade_date, wealth, label=name, color=color, linewidth=1.25)
        axes[1].plot(
            f.trade_date,
            100 * (wealth / np.maximum.accumulate(wealth) - 1),
            color=color,
            linewidth=1,
        )
    axes[0].set(
        title="固定框架：2025–2026 预留时段，扣费与模拟冲击后", ylabel="首个收盘点 = 1"
    )
    axes[0].legend(ncol=4, fontsize=8)
    axes[1].set(ylabel="回撤（%）")
    for ax in axes:
        ax.grid(alpha=0.15)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "nav.png", dpi=180)
    plt.close(fig)
    report = ROOT / "PROJECT.md"
    if not (P / "previous_report.md.gz").exists():
        (P / "previous_report.md.gz").write_bytes(
            gzip.compress(report.read_bytes(), mtime=0)
        )
    report.write_text(enrich_report(report.read_text()))
    path = ROOT / "config/current_research.yaml"
    m = yaml.safe_load(path.read_text())
    m["status"] = (
        "cash_variant_evaluated_investment_budget_requirement_needs_historical_verification"
    )
    m["holdout"].update(
        state="EVALUATED_FIXED_PROTOCOL",
        outcome_evaluation_enabled=True,
        model_fitting_enabled=False,
        model_selection_enabled=False,
        final_protocol_confirmation_required=False,
        authorization="config/holdout_evaluation_v38.yaml",
    )
    m["reserved_period_evaluation"] = dict(
        protocol=str(CONFIG.relative_to(ROOT)),
        results=str(P.relative_to(ROOT)),
        one_fixed_recipe=True,
        holdout_label_fitting=False,
        production_approved=False,
        meets_latest_invested_low_turnover_requirement=False,
    )
    m["investment_objective_correction"] = dict(
        user_requirement="Maintain stock investment budget while reducing turnover; high discretionary cash is not the intended solution.",
        required_constraint="Fixed stock budget after necessary fee reserve, or highest genuinely attainable budget under execution constraints; turnover penalty cannot reduce it.",
        market_head="Remove gross-equity timing from the primary stock-selection strategy; retain only as a research contrast.",
        implementation_and_historical_validation_complete=False,
        next_research_period="2010-2024; 2025-2026 already observed",
    )
    path.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    write_json(
        P / "release.json",
        dict(
            report_sha256=digest(report),
            audit_sha256=digest(P / "audit.json"),
            tests=load(P / "tests.json")["tests"],
            holdout_accessed=True,
            holdout_label_fitting=False,
            figures={str(p.relative_to(ROOT)): digest(p) for p in FIG.glob("*.png")},
        ),
    )


if __name__ == "__main__":
    publish()
