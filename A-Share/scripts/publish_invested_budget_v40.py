"""Publish the cash-budget repair and its complete, including negative, results."""

from pathlib import Path
from report_version import is_unified_report, legacy_publish_blocked
import re
import gzip
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import yaml
from quant_research.research_review import digest, checked_file
from fit_rich_factor_study import write_json
from research_stable_invested_v40 import ROOT, P, PARENT, load

FIG = ROOT / "docs/figures/invested_v40"
LABELS = {
    "cash_reference": "原自由现金",
    "budget_window_start": "预算优先/窗口初现金",
    "budget_sell_first": "预算优先/先卖后买",
    "capacity_budget_sell_first": "严格容量筛选",
    "stable_capacity_sell_first": "保留老仓/统一容量回退",
}


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def section():
    c = pd.read_csv(P / "all_continuous_results.csv")
    s = pd.read_csv(P / "all_static_results.csv")
    alpha = pd.read_csv(P / "all_alpha_hac.csv")
    rows = []
    pairs = []
    for model in ["xgb", "ridge"]:
        for variant in LABELS:
            r = c.loc[c.model.eq(model) & c.variant.eq(variant)].iloc[0]
            rows.append(
                [
                    model.upper(),
                    LABELS[variant],
                    f"{r.warm_mean_stock_weight:.1%}",
                    f"{r.sharpe:.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.calmar:.3f}",
                    f"{r.max_drawdown:.2%}",
                    f"{r.annual_gross_turnover:.2f}",
                ]
            )
            g = s.loc[s.model.eq(model) & s.variant.eq(variant)].sharpe
            pairs.append(
                [
                    model.upper(),
                    LABELS[variant],
                    f"{g.median():.3f} [{g.min():.3f}, {g.max():.3f}]",
                ]
            )
    results = table(
        [
            "模型",
            "方案",
            "预热后实际股票比例",
            "连续 Sharpe",
            "CAGR",
            "Calmar",
            "最大回撤",
            "年双边换手",
        ],
        rows,
    )
    folds = table(["模型", "方案", "五组 Sharpe 中位数 [最小,最大]"], pairs)
    rows = []
    for model in ["xgb", "ridge"]:
        for variant in [
            "budget_sell_first",
            "capacity_budget_sell_first",
            "stable_capacity_sell_first",
        ]:
            r = alpha.loc[
                alpha.model.eq(model)
                & alpha.variant.eq(variant)
                & alpha.benchmark.eq("sh.000905")
            ].iloc[0]
            rows.append(
                [
                    model.upper(),
                    LABELS[variant],
                    f"{r.annualized_alpha_arithmetic:.2%}",
                    f"[{r.annualized_alpha_ci_low:.2%}, {r.annualized_alpha_ci_high:.2%}]",
                    f"{r.alpha_hac_t_stat:.2f}",
                ]
            )
    alphas = table(["模型", "方案", "CSI500 年化 alpha", "HAC 95% 区间", "t 值"], rows)
    a, b = load(PARENT / "audit.json"), load(P / "audit.json")
    minimal = c.loc[c.variant.eq("budget_sell_first")].set_index("model")
    stable = c.loc[c.variant.eq("stable_capacity_sell_first")].set_index("model")
    return (
        r"""### 8.6 修复投资预算与低换手逻辑（v39–v40）

**修复目标：让优化器在维持股票投资预算的条件下减少换手，禁止把大量空仓当作低换手方案。** 本轮仅用 2010–2024，沿用冻结的 XGB/Ridge、61 列 RankX 与五日标签，不重训、不调模型超参、不重新查看 2025–2026。原自由现金版本保留为对照。

| 原实现问题 | 新的明确约束 |
|---|---|
| 股票权重和可取 0，负市场头与成本可能使“不买”最优 | 目标股票预算 99%，1% 为费用等必要预留；先求受现金、容量、可卖股数和个股上限约束的可达预算，再优化收益、风险与换手 |
| 相对收益预测的共同偏移影响总仓位 | 主策略移除市场头总仓位控制，预测按当日完整可评分截面中位数中心化；不能用相对分数整体为负判定市场应空仓 |
| 窗口初现金限制周转 | 保留保守对照；先卖后买版只在实际卖出成交并扣费后使用净款，未成交卖单不能提供购买力；不融资，T+1 股数不变 |
| 低流动性候选不能承载资金 | 在原 Top1300 候选内检查历史窗口容量及组合个股上限，保持每袖 40–200 个槽位；不能为了达到预算虚构成交 |
| 严格容量门槛反复作用于老仓，触发过度换股 | 追加修复：门槛仅约束新入场；保留仍满足原排名/状态退出规则的老仓，以组合总容量判断可达性；不按等权新买门槛清退小仓位 |
| 冷启动的选股/优化容量口径不同 | 两处统一用过去窗口成交额，缺档时回退到过去日 ADV 的 1%；再乘 5% 参与率，不读取执行日未来成交量 |

令 F 为预测时可知的现金、库存、容量和个股约束集合，可达投资预算与配权分两步：

$$
E^\star=\min\!\left(0.99,\max_{w\in\mathcal F}\boldsymbol 1^\top w\right),\qquad
\min_{w\in\mathcal F,\,\boldsymbol 1^\top w=E^\star}
-\widehat\alpha^\top w+\frac{\lambda}{2}w^\top\Sigma w+\gamma\lVert w-w^{\rm actual}\rVert_1+\operatorname{Cost}(w,w^{\rm actual}).
$$

不能卖出的存量可能高于名义预算，此时保留库存并记录超额；不能把不可行条件伪装成满足。初始建仓也要遵守真实容量，但软风险/换手项不能再主动降低已确定的投资预算。没有合格候选、训练期 OOF 没有正的尾部分组相对收益证据，或当日预测完全退化时，不启动新买入并记录原因；这只是相对选股信号保护，不保证绝对市场收益为正。

先登记并完成 48 组：两模型 × 四版本 × 五切分，加连续账户。严格容量版暴露出高换手和容量回退不一致后，另登记 12 组保留老仓的修复对照，合计 **60 组**；后 12 组属于诊断驱动追加，不冒充最初全部预注册或独立验证。原 48 组没有被覆盖。

@@RESULTS@@

股票比例在前 20 个交易日预热后统计；年换手为买卖金额合计口径，不能将低仓位版本的低换手直接当成高资金利用率下的交易效率。

![XGB 投资比例与净值：现金、预算和老仓保留](docs/figures/invested_v40/comparison.png)

@@FOLDS@@

五组窗口重叠，中位数及极值只描述稳定性；所有版本仍是反复使用过的研究历史。以下用日净收益对中证500价格指数回归，alpha 为日截距乘 252，标准误用 20 日 Newey–West；另外两种指数的结果完整归档，不把市场 beta 或价格指数遗漏分红的收益视为已完成风格中性化。

@@ALPHAS@@

**结论需要分开。** 投资预算、现金原因和成交约束可以通过账本验收；选股策略有效性要另看收益与 alpha。不能为了维持旧 Sharpe 而退回高现金，也不能仅因新版本更接近满仓，就宣称模型更有效。容量筛选改变了实际可投资股票分布，保留老仓则改变信号更新速度；本轮完整显示这些代价，不根据单个高值重新挑选年份或配方。

**v39–v40 阶段保留的最小修复候选为“预算优先/先卖后买”。** 它保持原模型排序、五袖与缓冲，去掉主动现金择时；选择依据是对原选股任务的忠实度，不是全表最高 Sharpe。预设的严格容量主比较及追加老仓版本均完整保留，但不因更满仓就升级为默认。最小修复的预热后股票比例为 XGB @@X_EQUITY@@、Ridge @@R_EQUITY@@，资金使用仍受预测容量、个股上限、现金周转和实际回放成交限制；没有证明市场真实可成交量就是该预测上限。

老仓保护后，接近满仓版本仍有 XGB @@X_TURN@@、Ridge @@R_TURN@@ 的年双边换手，并未解决所有换手问题；其 alpha 区间仍含零。当前不能宣称“1 亿元、接近满仓、低换手、稳定正 alpha”已同时达标。后续应在研究段核验可投资股票池与训练分布、持仓缓冲及执行时段，而不是根据已查看的留出期继续追选参数。

**验收证据。** 原 12 个现金参考账户的 7 类账本逐值一致；累计 @@ORDERS@@ 笔委托、@@FILLS@@ 笔成交完成独立对账。新增可达预算和真实卖出净款检查，独立线性规划验证预算上限；负预测、极大换手惩罚、无现金、低容量、不能卖出的股票及未来流动性反例均有测试。当前通过 @@TESTS@@ 项测试。现金分类为必要预留、预测可达性不足、无可支持的新买信号及实际未成交等，未把所有余额解释为主动择时。

同一五分钟柱内先卖后买是执行时序近似，不能据此证明逐笔买卖一定都能依次完成；窗口初现金版本保留为保守对照。公司行动代理、财报点时性及冲击参数的既有假设仍在。本轮继续只做多，没有加入免费借券或未建模的空头收益。2025–2026 已被查看，修订后的结果不能再称首次留出验证。

复现：[48 组预算修复](config/invested_budget_v39.yaml) · [12 组老仓/回退修复](config/stable_invested_budget_v40.yaml) · [预算算法测试](tests/test_invested_allocation.py) · [老仓与时点测试](tests/test_stable_invested_members.py)。本地证据分别在 `a_share_invested_budget_v39` 与 `a_share_stable_invested_budget_v40`。

""".replace("@@RESULTS@@", results)
        .replace("@@FOLDS@@", folds)
        .replace("@@ALPHAS@@", alphas)
        .replace("@@ORDERS@@", f"{a['orders']+b['orders']:,}")
        .replace("@@FILLS@@", f"{a['fills']+b['fills']:,}")
        .replace("@@TESTS@@", str(load(P / "tests.json")["tests"]))
        .replace("@@X_EQUITY@@", f"{minimal.loc['xgb','warm_mean_stock_weight']:.1%}")
        .replace("@@R_EQUITY@@", f"{minimal.loc['ridge','warm_mean_stock_weight']:.1%}")
        .replace("@@X_TURN@@", f"{stable.loc['xgb','annual_gross_turnover']:.2f}")
        .replace("@@R_TURN@@", f"{stable.loc['ridge','annual_gross_turnover']:.2f}")
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists() or not (P / "tests.json").exists():
        return report
    report = re.sub(r"\n### 8\.6 修复投资预算[\s\S]*$", "\n", report, count=1)
    report = re.sub(r"\| 最新投资预算修复 \|[^\n]*\n", "", report)
    report = report.replace(
        "| 留出边界 |",
        "| 最新投资预算修复 | v39–v40：预算优先、实际成交资金、老仓保护；60 组历史对照，现金与换手和收益分别验收，详见第 8.6 节 |\n| 留出边界 |",
        1,
    )
    report = report.replace(
        "以下第 2–8.4 节保留解封前的研究协议和历史结果，其中封存表述属于对应轮次；最新授权评估及收益时序统一见第 8.5 节。",
        "以下第 2–8.5 节保留对应轮次的协议和历史结果，封存/待修复表述属于当时状态；最新投资预算修复见第 8.6 节，收益时序见第 8.5 节。",
    )
    report = re.sub(
        r"当前通过 \d+ 项测试。",
        f"当前通过 {load(P/'tests.json')['tests']} 项测试。",
        report,
    )
    return (
        re.sub(r"\n{3,}", "\n\n", report.rstrip() + "\n\n" + section()).rstrip() + "\n"
    )


def publish():
    if legacy_publish_blocked(ROOT):
        return
    a = load(P / "audit.json")
    t = load(P / "tests.json")
    if (
        a["holdout_accessed"]
        or a["total_including_parent"] != 60
        or any(t[k] for k in ["failures", "errors", "skipped"])
    ):
        raise ValueError("Incomplete stable budget review")
    for name, sha in a["files"].items():
        checked_file(P / name, sha)
    checked_file(
        ROOT / "scripts/analyze_stable_invested_v40.py", a["analysis_source_sha256"]
    )
    checked_file(P / "registered_plan.json", a["plan_sha256"])
    for name, sha in t["test_sources"].items():
        checked_file(ROOT / name, sha)
    f = Path("/tmp/quant-report-font.otf")
    if f.exists():
        font_manager.fontManager.addfont(str(f))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(f)
        ).get_name()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, layout="constrained")
    for variant, color in [
        ("cash_reference", "#8294a0"),
        ("budget_sell_first", "#447cbb"),
        ("capacity_budget_sell_first", "#cf8b24"),
        ("stable_capacity_sell_first", "#087f8c"),
    ]:
        root = P if variant == "stable_capacity_sell_first" else PARENT
        strategy = f"{'v40' if root==P else 'v39'}_xgb__{variant}"
        n = pd.read_parquet(root / f"continuous/backtest/runs/{strategy}/nav.parquet")
        dates = pd.to_datetime(n.trade_date)
        axes[0].plot(
            dates,
            100 * (1 - n.cash / n.nav).rolling(20, min_periods=1).mean(),
            label=LABELS[variant],
            color=color,
            linewidth=1,
        )
        axes[1].plot(
            dates, n.nav / 1e8, label=LABELS[variant], color=color, linewidth=1
        )
    axes[0].set(
        title="XGB：投资比例提高之后，须重新检验选股收益",
        ylabel="股票占比（20日均值，%）",
        ylim=(0, 105),
    )
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].set(ylabel="连续净值 / 初始资金")
    for ax in axes:
        ax.grid(alpha=0.15)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "comparison.png", dpi=180)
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
        "investment_budget_logic_repaired_historical_results_not_deployment_approval"
    )
    m["investment_objective_correction"].update(
        implementation_and_historical_validation_complete=True,
        evidence=str(P.relative_to(ROOT)),
        stock_budget=0.99,
        cash_reserve=0.01,
        market_head_controls_gross_exposure=False,
        shorting=False,
        performance_improvement_guaranteed=False,
    )
    m["active_portfolio_candidate"] = dict(
        implementation="src/quant_research/invested_allocation.py",
        variant="budget_sell_first",
        allocation_adapter_required=True,
        desired_stock_budget=0.99,
        necessary_cash_reserve=0.01,
        market_head_controls_stock_budget=False,
        cash_shortfalls_logged=True,
        keep_original_stock_ranking=True,
        shorting=False,
        selection_reason="Minimal objective/funding repair preserving the stock selection signal; not the highest historical Sharpe.",
        close_to_full_investment_and_low_turnover_both_verified=False,
        production_approved=False,
    )
    m["invested_budget_research"] = dict(
        protocols=[
            "config/invested_budget_v39.yaml",
            "config/stable_invested_budget_v40.yaml",
        ],
        cases=60,
        models=["xgb", "ridge"],
        holdout_accessed=False,
        conditional_followup_disclosed=True,
        production_approved=False,
    )
    path.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    write_json(
        P / "release.json",
        dict(
            report_sha256=digest(report),
            audit_sha256=digest(P / "audit.json"),
            parent_audit_sha256=digest(PARENT / "audit.json"),
            tests=t["tests"],
            holdout_accessed=False,
            cases=60,
            figures={str(p.relative_to(ROOT)): digest(p) for p in FIG.glob("*.png")},
        ),
    )


if __name__ == "__main__":
    publish()
