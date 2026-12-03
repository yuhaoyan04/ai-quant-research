"""Publish the mechanical investment repair, preserving negative historical results."""

from pathlib import Path
from report_version import is_unified_report, legacy_publish_blocked
import re
import json
import numpy as np
import pandas as pd
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.research_review import checked_file, digest
from fit_rich_factor_study import write_json
from research_persistent_targets_v41 import P, ROOT, load
import publish_invested_budget_v40 as parent

FIG = ROOT / "docs/figures/targets_v41"


def section():
    c = pd.read_csv(P / "all_continuous_results.csv")
    s = pd.read_csv(P / "all_static_results.csv")
    alpha = pd.read_csv(P / "alpha_hac.csv")
    rows = []
    for model in ["xgb", "ridge"]:
        for variant, label in [
            ("cash_reference", "原自由现金"),
            ("budget_sell_first", "预算优先/先卖后买"),
            ("persistent_target_sell_first", "预算优先/持续补单"),
        ]:
            r = c.loc[c.model.eq(model) & c.variant.eq(variant)].iloc[0]
            f = s.loc[s.model.eq(model) & s.variant.eq(variant)].sharpe
            rows.append(
                [
                    model.upper(),
                    label,
                    f"{r.warm_mean_stock_weight:.1%}",
                    f"{r.sharpe:.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.calmar:.3f}",
                    f"{r.max_drawdown:.2%}",
                    f"{r.annual_gross_turnover:.2f}",
                    f"{f.median():.3f} [{f.min():.3f}, {f.max():.3f}]",
                ]
            )
    results = parent.table(
        [
            "模型",
            "方案",
            "预热后股票占比",
            "连续 Sharpe",
            "CAGR",
            "Calmar",
            "最大回撤",
            "年双边换手",
            "五组 Sharpe 中位数 [最小,最大]",
        ],
        rows,
    )
    rows = []
    for r in alpha.loc[alpha.benchmark.eq("sh.000905")].itertuples():
        rows.append(
            [
                r.model.upper(),
                f"{r.annualized_alpha_arithmetic:.2%}",
                f"[{r.annualized_alpha_ci_low:.2%}, {r.annualized_alpha_ci_high:.2%}]",
                f"{r.alpha_hac_t_stat:.2f}",
            ]
        )
    alphas = parent.table(
        ["持续补单", "CSI500 年化 alpha", "HAC 95% 区间", "t 值"], rows
    )
    audit = load(P / "audit.json")
    return (
        r"""### 8.7 组合目标与当日委托分离（v41）

**目标保持有效，委托每日重建。** 旧逻辑在当日未成交委托过期后，未刷新袖只保留实际股数，买入缺口可能等到五天后才重新产生；“减少调仓”因此也减少了有效目标的完成机会。修复后，目标买 1,000 股、首日成交 400 股，次日仍尝试剩余 600 股，不需要先修改模型排名或换一批股票。

| 环节 | 本轮固定设置 |
|---|---|
| 组合目标 | 每袖保存整数目标股数及原始信号日，直到该袖下一次五日刷新；刷新时由新预测替换 |
| 追加买入 | 最新已知排名须仍在原 Top1300 深度且股票状态合格；失效就撤销买入缺口，不为凑满仓追买其他股票 |
| 成交委托 | 每日窗口结束过期，次日按新参考价重新提交差额；只有真实成交才更新持股和现金 |
| 计划容量 | 用过去窗口成交额/ADV 回退估计未来五个窗口的容量，匹配五袖刷新周期；这是计划估计，不保证可成交 |
| 实际容量 | 仍逐日限制为真实执行窗口成交量的 5%，不把五日计划量一次性塞进当日成交 |
| 集中度 | 全账户目标个股上限 2%；每袖 50–200 槽位，50 是由 2% 上限推导的保守最小分散度；锁定库存超限单列 |
| 公司行动 | 已持有标的按实际股数变化同步缩放目标；未持有标的遇除权参考价跳变则取消旧股数目标，等下次刷新重建 |
| 资金与状态 | 延续真实卖出净款、T+1、涨跌停、ST/退市、新股约束、历史费用与冲击；没有加入空头或融资 |

这是看到前 60 组诊断后登记的 **12 组机械修复对照**，累计 72 组，未重新拟合模型、搜超参或评价 2025–2026。保留原信号排序；新增的持续补单、五日计划容量和 2% 组合上限作为一个工程修复包评价，不能把变化全归因于单项补单开关。

@@RESULTS@@

![持续补单：股票占比与净值](docs/figures/targets_v41/comparison.png)

99% 股票/1% 现金是目标预算，不是每天收盘的硬比例；行情变化、未成交及旧目标会使实际比例偏离，执行器始终保证不透支且为每笔成交扣足费用。净值按实际成交后的每日账户收盘估值计算。标签仍是 t+1 至 t+6 的五日窗口收益；补单可能推迟真实入场，不能假装每笔都实现标签规定的完整持有区间，也不能用标签直接代替账户收益。五组静态窗口重叠、历史已反复使用；连续账户不重置资金，与静态中位数分开。

@@ALPHAS@@

**选型按任务语义。** 后续主候选采用“预算优先 + 持续补单”：先保留必要费用现金，在可行范围完成原选股目标，再控制换手；市场头不再决定总股票预算。没有可信的新买信号时可以保留现金，但相对预测共同偏负、风险惩罚高或不想换手，都不能单独成为主动大幅空仓的理由。成交不足仍可产生现金，不能为了更满仓取消执行约束。仓位修复通过不代表净收益改善或可以部署，收益、alpha 和回撤仍按上表如实评价。

新增 1,000→400→1,000 的跨日补单测试、失效撤销、公司行动缩放及原信号日期测试；累计 @@TESTS@@ 项测试通过。本轮 @@ORDERS@@ 笔委托、@@FILLS@@ 笔成交独立核对实际现金、5% 容量、税费、股数及净值；信号重试最多五个交易日，未偷看以后模型预测。

复现：[持续目标设置](config/persistent_targets_v41.yaml) · [历史运行入口](scripts/research_persistent_targets_v41.py) · [独立审计](scripts/analyze_persistent_targets_v41.py) · [补单边界测试](tests/test_persistent_target_intents.py)。本地逐笔证据保存在 `a_share_persistent_targets_v41`，不上 GitHub。
""".replace("@@RESULTS@@", results)
        .replace("@@ALPHAS@@", alphas)
        .replace("@@TESTS@@", str(load(P / "tests.json")["tests"]))
        .replace("@@ORDERS@@", f"{audit['orders']:,}")
        .replace("@@FILLS@@", f"{audit['fills']:,}")
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists() or not (P / "tests.json").exists():
        return report
    report = re.sub(r"\n### 8\.7 组合目标[\s\S]*$", "\n", report, count=1)
    report = re.sub(r"\| 最新投资预算修复 \|[^\n]*\n", "", report)
    report = report.replace(
        "| 留出边界 |",
        "| 最新投资预算修复 | v39–v41：99% 目标预算、真实成交资金、持续补单，累计 72 组历史账户；第 8.6–8.7 节，未重跑 2025–2026 |\n| 留出边界 |",
        1,
    )
    report = re.sub(
        r"\| 投资目标纠正 \|[^\n]*",
        "| 投资目标纠正 | 自由现金版本不再作主策略；预算优先且保留有效目标至下次刷新，不能用空仓代替低换手；收益有效性另行检验 |",
        report,
        count=1,
    )
    report = report.replace(
        "**当前固定研究基准：61 个因子 → RankX → 五日相对收益 XGBoost → 风险排序与配权 → 五袖缓冲持仓 → 尾盘限量成交。** 另设可关闭的 Ridge 市场头控制总仓位。",
        "**当前研究候选：61 个因子 → RankX → 五日相对收益 XGBoost → 预算优先配权 → 五袖缓冲与持续补单 → 尾盘限量成交。** Ridge 保留为同协议模型对照，市场头总仓位控制仅保留在旧对照中。",
    )
    report = re.sub(
        r"\*\*最新持仓候选为 v34 联合现金 QP。\*\*[^\n]*",
        "**最新候选为预算优先、先卖后买与持续补单。** 固定股票投资目标，保留实际成交限制；不再以大量空仓获得的 Sharpe 作为选股成功依据。第 8.6–8.7 节展示完整修复和负面结果，早期表格仅对应当时版本。",
        report,
        count=1,
    )
    report = report.replace(
        "![研究协议与交易时序](docs/figures/portfolio_v34/flow.png)",
        "![研究协议与交易时序](docs/figures/targets_v41/flow.png)",
        1,
    )
    report = report.replace(
        "| 资金 | 初始 1 亿元；不做空、不融资；允许现金与部分成交 |",
        "| 资金 | 初始 1 亿元；只做多、不融资；目标股票预算 99%，实际投资不足记录原因，允许部分成交并持续补单 |",
    )
    report = re.sub(
        r"当前通过 \d+ 项测试。",
        f"当前通过 {load(P/'tests.json')['tests']} 项测试。",
        report,
    )
    report = report.replace(
        "最新投资预算修复见第 8.6 节，收益时序见第 8.5 节。",
        "最新投资预算与持续补单修复见第 8.6–8.7 节，收益时序见第 8.5 节。",
    )
    report = (
        re.sub(r"\n{3,}", "\n\n", report.rstrip() + "\n\n" + section()).rstrip() + "\n"
    )
    from publish_execution_counterfactual_v42 import enrich_report as diagnostic_enrich

    return diagnostic_enrich(report)


def publish():
    if legacy_publish_blocked(ROOT):
        return
    audit = load(P / "audit.json")
    tests = load(P / "tests.json")
    if (
        audit["holdout_accessed"]
        or audit["total_including_parent"] != 72
        or any(tests[k] for k in ["failures", "errors", "skipped"])
    ):
        raise ValueError("Incomplete persistent-target review")
    for name, sha in audit["files"].items():
        checked_file(P / name, sha)
    checked_file(P / "registered_plan.json", audit["plan_sha256"])
    checked_file(
        ROOT / "scripts/analyze_persistent_targets_v41.py",
        audit["analysis_source_sha256"],
    )
    for name, sha in tests["test_sources"].items():
        checked_file(ROOT / name, sha)
    parent.publish()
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
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, layout="constrained")
    roots = {
        "cash_reference": ROOT / "data/processed/a_share_invested_budget_v39",
        "budget_sell_first": ROOT / "data/processed/a_share_invested_budget_v39",
        "persistent_target_sell_first": P,
    }
    for j, model in enumerate(["xgb", "ridge"]):
        for variant, color, label in [
            ("cash_reference", "#8c9aa1", "原自由现金"),
            ("budget_sell_first", "#cc963d", "预算优先"),
            ("persistent_target_sell_first", "#117f8b", "预算优先/持续补单"),
        ]:
            version = "v41" if variant == "persistent_target_sell_first" else "v39"
            nav = pd.read_parquet(
                roots[variant]
                / f"continuous/backtest/runs/{version}_{model}__{variant}/nav.parquet"
            )
            dates = pd.to_datetime(nav.trade_date)
            axes[0, j].plot(
                dates,
                100 * (1 - nav.cash / nav.nav).rolling(20, min_periods=1).mean(),
                color=color,
                label=label,
                linewidth=1,
            )
            axes[1, j].plot(dates, nav.nav / 1e8, color=color, label=label, linewidth=1)
        axes[0, j].set(
            title=model.upper(), ylabel="股票占比（20日均值，%）", ylim=(0, 105)
        )
        axes[0, j].legend(fontsize=8)
        axes[1, j].set(ylabel="连续净值 / 初始资金")
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "comparison.png", dpi=180)
    plt.close(fig)
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12, 5.2), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(0, 5.2))
    ax.axis("off")
    boxes = [
        (0.25, 3.65, "t 日收盘后", "日频因子 · 缺失填补 · RankX"),
        (3.25, 3.65, "冻结股票模型", "五日相对收益预测 → 截面排序"),
        (6.25, 3.65, "预算优先优化", "99% 目标 · 风险/换手/容量约束"),
        (9.25, 3.65, "五袖目标账本", "每袖五日刷新 · 保存信号来源"),
        (9.25, 1.3, "次日尾盘差额委托", "最新已知状态 · 14:45 参考价"),
        (6.25, 1.3, "实际成交与剩余需求", "5% 当日容量 · 税费/冲击 · T+1"),
        (3.25, 1.3, "现金/持股/每日净值", "只认实际成交 · 不用标签替代盈亏"),
        (0.25, 1.3, "历史训练独立支路", "t+1→t+6 标签 · t+7 成熟 · purge"),
    ]
    for x, y, title, body in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                2.5,
                1.05,
                boxstyle="round,pad=.10",
                facecolor="#edf5f7",
                edgecolor="#4c8692",
            )
        )
        ax.text(
            x + 1.25,
            y + 0.72,
            title,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
        )
        ax.text(x + 1.25, y + 0.30, body, ha="center", va="center", fontsize=7.5)

    def arrow(a, b):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops=dict(arrowstyle="->", color="#3f6871", lw=1.4),
        )

    for x in [2.85, 5.85, 8.85]:
        arrow((x, 4.15), (x + 0.25, 4.15))
    arrow((10.5, 3.5), (10.5, 2.5))
    arrow((9.1, 1.8), (8.9, 1.8))
    arrow((6.1, 1.8), (5.9, 1.8))
    arrow((7.5, 2.5), (7.5, 3.0))
    arrow((7.5, 3.0), (10.5, 3.0))
    ax.text(9, 3.15, "缺口次日重试；失效取消", ha="center", fontsize=8, color="#226a76")
    arrow((1.5, 2.5), (1.5, 3.05))
    arrow((1.5, 3.05), (4.5, 3.05))
    arrow((4.5, 3.05), (4.5, 3.5))
    ax.text(
        3.2,
        0.6,
        "未来标签只用于已成熟历史训练；当日交易只读当时可得的 X、预测与市场信息",
        ha="left",
        fontsize=9,
        color="#385c66",
    )
    fig.savefig(FIG / "flow.png", dpi=180)
    plt.close(fig)
    report = ROOT / "PROJECT.md"
    report.write_text(enrich_report(report.read_text()))
    config = ROOT / "config/current_research.yaml"
    m = yaml.safe_load(config.read_text())
    m["status"] = (
        "investment_budget_and_persistent_intents_repaired_historical_only_not_production"
    )
    m["investment_objective_correction"].update(
        evidence=str(P.relative_to(ROOT)), persistent_target_intents=True
    )
    m["active_portfolio_candidate"].update(
        variant="persistent_target_sell_first",
        protocol="config/persistent_targets_v41.yaml",
        entry="scripts/research_persistent_targets_v41.py",
        carry_target_intents=True,
        intent_horizon_sessions=5,
        max_account_name_weight=0.02,
        market_head_controls_stock_budget=False,
        selection_reason="Mechanical fidelity to the long stock-selection mandate, not the highest historical Sharpe.",
    )
    m["invested_budget_research"]["protocols"].append(
        "config/persistent_targets_v41.yaml"
    )
    m["invested_budget_research"]["cases"] = 72
    m["active_research_entry"] = "scripts/research_persistent_targets_v41.py"
    m["active_research_protocol"] = "config/persistent_targets_v41.yaml"
    m["active_research_evidence"] = str(P.relative_to(ROOT))
    config.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    write_json(
        P / "release.json",
        dict(
            report_sha256=digest(report),
            audit_sha256=digest(P / "audit.json"),
            tests=tests["tests"],
            cases=72,
            holdout_accessed=False,
            figures={str(p.relative_to(ROOT)): digest(p) for p in FIG.glob("*.png")},
        ),
    )


if __name__ == "__main__":
    publish()
