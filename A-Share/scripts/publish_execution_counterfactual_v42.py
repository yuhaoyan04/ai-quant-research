"""Report execution-only ideal-fill diagnostics without promoting them to reality."""

from pathlib import Path
from report_version import is_unified_report, legacy_publish_blocked
import re
import pandas as pd
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.research_review import checked_file, digest
from fit_rich_factor_study import write_json
from research_execution_counterfactual_v42 import ROOT, P, PARENT, CFG, load
from publish_invested_budget_v40 import table

FIG = ROOT / "docs/figures/execution_v42"
LABELS = {
    "strict_reference": "当前真实约束",
    "uncapped_valid": "仅取消成交量上限",
    "full_fill_impact": "均可成交/保留滑点冲击",
    "full_fill_fee_only": "均可成交/仅扣税费",
}


def section():
    c = pd.read_csv(P / "all_continuous_results.csv")
    s = pd.read_csv(P / "all_static_results.csv")
    rows = []
    diagnostics = []
    for model in CFG["models"]:
        for mode, label in LABELS.items():
            r = c.loc[c.model.eq(model) & c.variant.eq(mode)].iloc[0]
            f = s.loc[s.model.eq(model) & s.variant.eq(mode)].sharpe
            rows.append(
                [
                    model.upper(),
                    label,
                    f"{r.sharpe:.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.max_drawdown:.2%}",
                    f"{r.warm_mean_stock_weight:.1%}",
                    f"{f.median():.3f} [{f.min():.3f}, {f.max():.3f}]",
                ]
            )
            if mode != "strict_reference":
                diagnostics.append(
                    [
                        model.upper(),
                        label,
                        f"{r.annual_gross_turnover:.2f}",
                        f"{r.modeled_slippage_bps:.2f}",
                        f"{r.fallback_notional_fraction:.2%}",
                        f"{r.over_5pct_notional_fraction:.1%}",
                    ]
                )
    results = table(
        [
            "模型",
            "成交假设",
            "连续 Sharpe",
            "CAGR",
            "最大回撤",
            "预热后股票占比",
            "五组 Sharpe 中位数 [最小,最大]",
        ],
        rows,
    )
    execution = table(
        [
            "模型",
            "成交假设",
            "年双边换手",
            "实际模拟滑点(bp)",
            "参考价回退成交金额占比",
            "超过原5%上限的成交金额占比",
        ],
        diagnostics,
    )
    a = load(P / "audit.json")
    t = load(P / "tests.json")
    x = c.loc[c.model.eq("xgb")].set_index("variant")
    r = c.loc[c.model.eq("ridge")].set_index("variant")
    conclusion = (
        f"连续账户中，理想成交且仅扣税费的 XGB/Ridge Sharpe 为 {x.loc['full_fill_fee_only','sharpe']:.3f}/{r.loc['full_fill_fee_only','sharpe']:.3f}，"
        f"严格对照为 {x.loc['strict_reference','sharpe']:.3f}/{r.loc['strict_reference','sharpe']:.3f}；"
        f"理想成交最大回撤仍为 {x.loc['full_fill_fee_only','max_drawdown']:.2%}/{r.loc['full_fill_fee_only','max_drawdown']:.2%}。"
        "本轮没有显示仅放宽成交就能显著提升当前框架的 Sharpe；不能把充分持仓后的风险主要归咎于无法成交。"
    )
    return (
        r"""### 8.8 假设所有股票能成交，Sharpe 会怎样（v42）

**这是当前 v41 策略的执行条件对照。** 模型、61 个 RankX 因子、相对收益标签、股票池、五袖、99% 投资目标、个股上限及持仓优化算法全部保持；只替换执行器。规划阶段仍用过去五个窗口估计容量，没有把无限成交假设反向注入选股。实际成交变化会影响以后库存与优化结果，因此是同一规则下的动态账户比较，不是同一组冻结订单的静态重算。

| 版本 | 放开的条件 | 保留的条件 |
|---|---|---|
| 当前真实约束 | 无 | 5% 真实窗口成交量、有效成交价、涨跌停/停牌、委托限价、原滑点冲击与历史税费 |
| 仅取消成交量上限 | 撤掉执行时的 5% 数量限制 | 仍需真实有效成交价，保留涨跌停、停牌、委托保护价、滑点冲击与税费 |
| 均可成交/保留滑点冲击 | 进一步忽略停牌、涨跌停和委托保护价阻挡；无有效尾盘成交时用已知下单参考价 | 原价差与平方根冲击、历史税费；冲击仍使用真实成交量/历史 ADV，没有放大分母 |
| 均可成交/仅扣税费 | 同上，并取消价差、冲击与 ST 卖出折价 | 历史手续费和印花税；不做空、不融资、T+1 与交易单位规则仍保留 |

“均可成交”只针对已有合法参考价的已提交目标订单，仍受实际现金和可卖库存约束；没有参考价的标的不凭空造价下单，也不读取未来日线收盘价充当成交价。状态筛选仍排除新买 ST、已知退市股与新股；持仓遭遇退市时仍沿用终值规则。参考价回退是理想报价假设，不能当成真实有对手方。

@@RESULTS@@

![执行约束对照：连续净值和回撤](docs/figures/execution_v42/comparison.png)

上述连续账户覆盖 2020–2024；五组静态切分分别从 2020/2021/2022/2023/2024 开始、均结束于 2024，保持原训练边界与 purge。仅用已冻结预测，不重新拟合，不评价 2025–2026。五个静态窗口重叠，极值与中位数描述稳定性，不能视为独立验证。

@@EXECUTION@@

保留原成本档还沿用超出 5% 基础容量后的 8bp 平方根冲击项。以单只股票当日一笔净委托为例，实际成交 q 股，参考成交价 p 元，真实窗口成交量 V 股，历史日成交额 ADV，日波动率 sigma：

$$
c=\max(1,\lfloor0.05V\rfloor),\qquad
\operatorname{Slip}_{\rm bp}
=\max(2,50/p)
+\frac{16}{3}\frac{[(q-c)_+]^{3/2}}{q\sqrt c}
+\frac{2}{3}10^4\eta\sigma\sqrt{\frac{qp}{ADV}},\qquad \eta=0.5.
$$

这是已有模型向较大参与率的外推，不是经真实盘口校准的精确交易成本；ST 卖出另加原 50bp 折价。仅扣税费档将这些滑点项全部置零，因此同时给出一个不依赖冲击外推的理想报价对照。

重复补单会重复计入委托次数和尝试金额，因此委托成交率不能直接理解为目标仓位完成比例；实际股票占比与净值才反映账户的投资结果。放开成交后也没有以预计卖出金额提前垫付买入。

**本轮结论。** @@CONCLUSION@@

**解释口径。** 比较“真实约束→仅取消量限”看数量约束的影响，再比较“取消量限→理想可成交”看其他交易阻挡与报价回退的影响；最后比较两档理想成交看执行成本敏感性。这些 Sharpe 差值不具有可加的损失分解含义，也不代表模型重新优化后的极限。理想成交即便提高 Sharpe，也不能作为可实现策略表现，更不能把已有回撤全部归因于成交模拟。

本轮新增 **36 组**，另复用已审计的 12 个 v41 严格对照；新账本 @@ORDERS@@ 笔委托、@@FILLS@@ 笔成交通过数量、现金、T+1、费用、真实流动性冲击公式及每日净值检查。当前通过 @@TESTS@@ 项测试。三档均属于诊断设置，**未替换当前实际约束策略**。

复现：[诊断设置](config/execution_counterfactual_v42.yaml) · [运行入口](scripts/research_execution_counterfactual_v42.py) · [执行器与假设](scripts/execution_counterfactual_v42.py) · [独立检查](scripts/analyze_execution_counterfactual_v42.py)。本地证据在 `a_share_execution_counterfactual_v42`，不上传数据或逐笔账本。
""".replace("@@RESULTS@@", results)
        .replace("@@EXECUTION@@", execution)
        .replace("@@CONCLUSION@@", conclusion)
        .replace("@@ORDERS@@", f"{a['orders']:,}")
        .replace("@@FILLS@@", f"{a['fills']:,}")
        .replace("@@TESTS@@", str(t["tests"]))
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists() or not (P / "tests.json").exists():
        return report
    report = re.sub(r"\n### 8\.8 假设所有股票[\s\S]*$", "\n", report, count=1)
    report = re.sub(r"\| 最新成交假设对照 \|[^\n]*\n", "", report)
    report = report.replace(
        "| 留出边界 |",
        "| 最新成交假设对照 | v42：36 组执行条件诊断，复用 12 个严格对照；数量限制、可成交假设与成本分别比较；第 8.8 节 |\n| 留出边界 |",
        1,
    )
    report = re.sub(
        r"当前通过 \d+ 项测试。",
        f"当前通过 {load(P/'tests.json')['tests']} 项测试。",
        report,
    )
    report = (
        re.sub(r"\n{3,}", "\n\n", report.rstrip() + "\n\n" + section()).rstrip() + "\n"
    )
    from publish_long_short_v43 import enrich_report as short_enrich

    return short_enrich(report)


def publish():
    if legacy_publish_blocked(ROOT):
        return
    audit = load(P / "audit.json")
    tests = load(P / "tests.json")
    if (
        audit["holdout_accessed"]
        or audit["new_accounts"] != 36
        or any(tests[k] for k in ["failures", "errors", "skipped"])
    ):
        raise ValueError("Incomplete execution diagnostic")
    for name, sha in audit["files"].items():
        checked_file(P / name, sha)
    checked_file(P / "registered_plan.json", audit["plan_sha256"])
    checked_file(
        ROOT / "scripts/analyze_execution_counterfactual_v42.py",
        audit["analysis_source_sha256"],
    )
    for name, sha in tests["test_sources"].items():
        checked_file(ROOT / name, sha)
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
    colors = ["#8d999f", "#2e7da8", "#df9b39", "#0e8c7b"]
    for j, model in enumerate(CFG["models"]):
        for (mode, label), color in zip(LABELS.items(), colors, strict=True):
            root = PARENT if mode == "strict_reference" else P
            strategy = (
                f"v41_{model}__persistent_target_sell_first"
                if mode == "strict_reference"
                else f"v42_{model}__{mode}"
            )
            n = pd.read_parquet(
                root / f"continuous/backtest/runs/{strategy}/nav.parquet"
            )
            dates = pd.to_datetime(n.trade_date)
            axes[0, j].plot(dates, n.nav / 1e8, label=label, color=color, linewidth=1)
            axes[1, j].plot(
                dates, 100 * (n.nav / n.nav.cummax() - 1), color=color, linewidth=1
            )
        axes[0, j].set(title=model.upper(), ylabel="连续净值 / 初始资金")
        axes[0, j].legend(fontsize=7.5)
        axes[1, j].set(ylabel="回撤（%）")
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "comparison.png", dpi=180)
    plt.close(fig)
    from publish_persistent_targets_v41 import enrich_report as parent_enrich

    report = ROOT / "PROJECT.md"
    report.write_text(enrich_report(parent_enrich(report.read_text())))
    current = ROOT / "config/current_research.yaml"
    m = yaml.safe_load(current.read_text())
    m["execution_counterfactual_study"] = dict(
        protocol="config/execution_counterfactual_v42.yaml",
        entry="scripts/research_execution_counterfactual_v42.py",
        evidence=str(P.relative_to(ROOT)),
        new_accounts=36,
        reused_references=12,
        holdout_accessed=False,
        primary_strategy_changed=False,
        not_a_realistic_execution_claim=True,
    )
    current.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    write_json(
        P / "release.json",
        dict(
            report_sha256=digest(report),
            audit_sha256=digest(P / "audit.json"),
            tests=tests["tests"],
            holdout_accessed=False,
            new_accounts=36,
            figures={str(p.relative_to(ROOT)): digest(p) for p in FIG.glob("*.png")},
        ),
    )


if __name__ == "__main__":
    publish()
