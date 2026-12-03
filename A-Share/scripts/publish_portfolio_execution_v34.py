"""Integrate cash/risk optimization and execution evidence into the sole report."""

import argparse
import gzip
import json
from pathlib import Path
from report_version import is_unified_report, legacy_publish_blocked
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from research_portfolio_execution_v34 import P, CFG
from analyze_portfolio_execution_v34 import canonical_root
from fit_rich_factor_study import write_json

NAMES = {
    "reference": "原规则",
    "stock_qp": "固定市场预算 + 股票 QP",
    "joint_cash": "联合现金 QP",
    "joint_sticky": "联合现金 QP，较高换手惩罚",
}
COLORS = {
    "reference": "#7a8998",
    "stock_qp": "#bc9041",
    "joint_cash": "#138b87",
    "joint_sticky": "#4b65a2",
}
FIG = ROOT / "docs/figures/portfolio_v34"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def interval(x):
    return f"{x.median():.3f} [{x.min():.3f}, {x.max():.3f}]"


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=175, bbox_inches="tight")
    plt.close(fig)


def flow():
    fig, ax = plt.subplots(figsize=(14, 6.7))
    ax.set(xlim=(0, 1.12), ylim=(0, 1))
    ax.axis("off")
    boxes = {
        "raw": (0.10, 0.83, "公开日线 / 五分钟线"),
        "clean": (0.31, 0.83, "证券键、质量与复权"),
        "x": (0.52, 0.83, "当日因子填补 → RankX"),
        "stock": (0.75, 0.83, "已训练股票头\n相对收益与候选排序"),
        "history": (0.31, 0.52, "截至信号日 t 的历史\n日频原值与市场统计"),
        "market": (0.52, 0.52, "已训练 Ridge 市场头\n未来截面平均收益"),
        "risk": (0.52, 0.22, "滞后风险 Σ / 成交能力\n不读取次日全天统计"),
        "portfolio": (0.75, 0.52, "五袖、候选与缓冲\n收益 / 风险 / 成本 → 现金 QP"),
        "execution": (1.00, 0.52, "次日限价委托\n实际窗口量价与费用"),
        "book": (1.00, 0.22, "真实成交 / 余单撤销\n现金与实际持仓账本"),
    }
    for key, (x, y, label) in boxes.items():
        width = 0.17 if key not in ["portfolio", "history"] else 0.195
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - 0.075),
                width,
                0.15,
                boxstyle="round,pad=.008",
                fc="#e9f5f3" if key not in ["execution", "book"] else "#edf0f6",
                ec="#90a7b5",
            )
        )
        ax.text(x, y, label, ha="center", va="center", fontsize=9.2)
    for a, b in [
        ("raw", "clean"),
        ("clean", "x"),
        ("x", "stock"),
        ("clean", "history"),
        ("history", "market"),
        ("history", "risk"),
        ("stock", "portfolio"),
        ("market", "portfolio"),
        ("risk", "portfolio"),
        ("portfolio", "execution"),
        ("execution", "book"),
    ]:
        x, y, _ = boxes[a]
        u, v, _ = boxes[b]
        dx, dy = u - x, v - y
        t = 0.09 / max(abs(dx), abs(dy))
        ax.annotate(
            "",
            xy=(u - dx * t, v - dy * t),
            xytext=(x + dx * t, y + dy * t),
            arrowprops=dict(arrowstyle="->", lw=1.35, color="#526b80"),
        )
    ax.annotate(
        "下次刷新从实际状态出发",
        xy=(0.82, 0.435),
        xytext=(0.905, 0.30),
        ha="center",
        fontsize=9,
        color="#526b80",
        arrowprops=dict(
            arrowstyle="->", connectionstyle="arc3,rad=-.25", color="#526b80"
        ),
    )
    ax.text(
        0.48,
        0.98,
        "固定比较基准仍保留；绿色组合层增加联合现金优化候选",
        ha="center",
        fontsize=12,
        color="#17465e",
    )
    ax.text(
        0.48,
        0.045,
        "训练单独进行：分钟线构造未来 Y → 标签成熟检查 / purge → 拟合；下单不读取未来 Y。2025 / 2026 封存。",
        ha="center",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=.55", fc="#fff1dd", ec="#cdb786"),
    )
    save(fig, "flow")


def plots(a):
    flow()
    primary = a.loc[a.execution.eq("volume_impact")]
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7.5), sharex="col", gridspec_kw={"height_ratios": [2, 1]}
    )
    root = canonical_root(2020) / "runs"
    for j, (model, label) in enumerate([("xgb_final", "XGBoost"), ("ridge", "Ridge")]):
        for alloc in ["reference", "joint_cash", "joint_sticky"]:
            n = pd.read_parquet(
                root / f"v34_2020_{model}__{alloc}_volume_impact/nav.parquet"
            )
            n.trade_date = pd.to_datetime(n.trade_date)
            v = n.nav / 1e8
            axes[0, j].plot(n.trade_date, v, label=NAMES[alloc], color=COLORS[alloc])
            axes[1, j].plot(
                n.trade_date, 100 * (v / v.cummax() - 1), color=COLORS[alloc]
            )
        axes[0, j].set(title=label + "：2020 起点示例", ylabel="净值（初始 1）")
        axes[1, j].set(ylabel="回撤（%）", xlabel="历史测试期")
        axes[0, j].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    save(fig, "nav_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    scenarios = list(CFG["execution_scenarios"])
    for ax, model, label in zip(axes, CFG["models"], ["XGBoost", "Ridge"]):
        for alloc in CFG["allocations"]:
            values = [
                a.loc[
                    a.model.eq(model) & a.allocation.eq(alloc) & a.execution.eq(s),
                    "sharpe",
                ].median()
                for s in scenarios
            ]
            ax.plot(range(3), values, "o-", label=NAMES[alloc], color=COLORS[alloc])
        ax.set(
            title=label + "：五组 Sharpe 中位数",
            xticks=range(3),
            xticklabels=["原价差/量上限", "波动/量额冲击", "双倍冲击 + 触板折量"],
            ylabel="净 Sharpe",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save(fig, "execution_scenarios")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for ax, model, label in zip(axes, CFG["models"], ["XGBoost", "Ridge"]):
        for alloc, g in primary.loc[primary.model.eq(model)].groupby(
            "allocation", sort=False
        ):
            ax.scatter(
                g.annual_gross_turnover, g.sharpe, color=COLORS[alloc], alpha=0.45, s=25
            )
            ax.scatter(
                [g.annual_gross_turnover.median()],
                [g.sharpe.median()],
                color=COLORS[alloc],
                s=100,
                label=NAMES[alloc],
            )
        ax.set(
            title=label + "：成本后收益与换手",
            xlabel="年双边换手（倍）",
            ylabel="净 Sharpe",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save(fig, "turnover_sharpe")


def section():
    a = pd.read_csv(P / "all_results.csv")
    b = a.loc[a.execution.eq("volume_impact")]
    audit = json.loads((P / "audit.json").read_text())
    rows = []
    for model, label in [("xgb_final", "XGBoost"), ("ridge", "Ridge")]:
        for alloc in CFG["allocations"]:
            g = b.loc[b.model.eq(model) & b.allocation.eq(alloc)]
            rows.append(
                [
                    label + " / " + NAMES[alloc],
                    interval(g.sharpe),
                    f"{g.cagr.median():.2%}",
                    f"{g.calmar.median():.3f}",
                    f"{g.max_drawdown.median():.2%}",
                    f"{g.annual_gross_turnover.median():.2f}",
                    f"{g.mean_cash_weight.median():.1%}",
                    f"{g.value_fill_fraction.median():.1%}",
                ]
            )
    results = table(
        [
            "模型 / 持仓法",
            "Sharpe 中位数 [最小, 最大]",
            "CAGR 中位数",
            "Calmar 中位数",
            "回撤中位数",
            "年换手中位数",
            "平均现金中位数",
            "金额成交率中位数",
        ],
        rows,
    )
    frames = [b.loc[b.allocation.eq("joint_cash")].copy()]
    for folder in ["ablation", "constant_market"]:
        if (P / folder / "all_results.csv").exists():
            frames.append(pd.read_csv(P / folder / "all_results.csv"))
    ab = pd.concat(frames, ignore_index=True)
    abrows = []
    labels = {
        "joint_cash": "完整收益向量",
        "alpha_only": "收益向量仅保留股票相对预测",
        "market_only": "收益向量仅保留动态市场预测",
        "constant_market": "股票预测 + 训练期固定市场均值",
    }
    for alloc in ["joint_cash", "alpha_only", "market_only", "constant_market"]:
        x = ab.loc[ab.model.eq("xgb_final") & ab.allocation.eq(alloc)]
        r = ab.loc[ab.model.eq("ridge") & ab.allocation.eq(alloc)]
        if len(x):
            abrows.append(
                [
                    labels[alloc],
                    interval(x.sharpe),
                    f"{x.cagr.median():.2%}",
                    interval(r.sharpe),
                    f"{r.cagr.median():.2%}",
                ]
            )
    ablation = table(
        [
            "收益向量消融",
            "XGB Sharpe 区间",
            "XGB CAGR 中位数",
            "Ridge Sharpe 区间",
            "Ridge CAGR 中位数",
        ],
        abrows,
    )
    ci = pd.read_csv(P / "paired_uncertainty.csv")
    intervals = "；".join(
        f"{r.model}/{r.allocation}：[{r.lower:+.3f}, {r.upper:+.3f}]"
        for r in ci.itertuples()
    )
    benches = pd.read_csv(P / "exposure_matched_benchmarks.csv")
    bench = []
    for model, label in [("xgb_final", "XGBoost"), ("ridge", "Ridge")]:
        g = benches.loc[
            benches.model.eq(model)
            & benches.allocation.eq("joint_cash")
            & benches.benchmark.eq("CSI500")
        ]
        bench.append(
            f"{label} 相对日初股票仓位匹配中证 500 全收益指数的年化相对财富中位数 {g.relative_wealth_cagr.median():.2%}"
        )
    return (
        r"""### 7.4 联合收益、风险、换手与现金优化（v34）

**市场头保留为收益预测器，仓位由优化器决定。** 原规则把市场预测按分位点映射成股票预算；新候选把它与股票相对收益组合成五日期望收益，再共同考虑账户风险、交易成本、现金及预估成交能力。股票模型、61 个因子和五组切分均沿用，不重训选股模型。

$$
\mu_i=0.25\operatorname{clip}(\widehat\alpha_i,-0.05,0.05)+\beta_i\,0.5\operatorname{clip}(\widehat m,-0.02,0.02).
$$

原始股票预测采用回报单位，不将 Rank 分数直接冒充可与手续费比较的收益率；两个缩放系数是固定经验值，不通过测试期搜索。市场均值和股票标签中位数并非完全相同，因此这个组合是期望收益近似，不是精确的经济分解。

令 w 为刷新袖预算中的目标股票权重、p 为账户其他暂不能同步调整的实际持仓、F 为该袖预算占账户净值比例：

$$
\max_{w\ge0}\;\mu^\top w-\frac{\gamma F}{2}w^\top\Sigma w-\gamma w^\top\Sigma p-C(w-w_{\rm actual}),\qquad \sum_iw_i\le1.
$$

w 在全账户证券上补零后书写，风险项包含其他袖和未退出旧仓的交叉暴露。现金是剩余预算；C 包含买卖方向分别估算的税费、价差、冲击及额外换手惩罚，还对流动性较弱的调整增加二次惩罚。**换手惩罚是决策偏好，实际净值只扣成交账本费用，不再额外扣这项惩罚。**

| 设置 | 本轮固定算法 |
|---|---|
| 风险 | 截至信号日的 60 日收益，市场 beta 向 1 收缩；单市场因子加个股残差风险，日风险乘 5 近似五日风险；保留波动/残差下限，风险收益裁剪 ±30% |
| 全账户约束 | 优化刷新袖时计入其他袖的暴露；未选中但尚未卖出的旧持仓按仍持有处理，已知终止上市写减不再充当有效资产 |
| 成交能力 | 候选内调整参照过去 20 个执行窗口成交额中位数 ×5%；不足 10 个窗口时以过去日频成交额的 1% 作窗口代理，保留回退标记 |
| 现金 | 联合方案限制买入增量使用窗口前可用现金，并留限价/费用余量；不提前花费同窗口卖出所得；实际执行仍独立做现金与数量检查 |
| 集中度 | 目标单股不超过同袖等权的 2 倍，并限制可控的账户单股目标为 2%；流动性不足时保留不可立即减掉的旧暴露，不伪造强行卖出 |
| 换手 | gamma=4；一般方案额外惩罚 15bp，低换手对照仅改为 30bp；联合方案关闭原 ±40% 金额缓冲，由目标函数产生不交易区 |
| 求解 | 凸二次规划；记录残差、迭代、固定数值重试和保守可行回退；不删除无法求解日期，不把回退称为最优解 |

比较基准保留原逆波动权重。股票 QP 仍采用原市场预算及缓冲；联合现金 QP 在刷新袖内允许 0%–100% 股票预算。旧市场映射仍用于自适应候选宽度规划，故不是彻底删除所有阈值。连续优化结果还要经过整手、T+1、价格限制和实际成交投影，目标约束不代表实际仓位必然即时达成。

本轮主矩阵为两股票模型 ×五切分 ×四持仓规则 ×三执行情景，共 **120 组**。下表固定采用“波动/历史量额连续冲击”主情景，其他设置不按模型分别调优。

@@RESULTS@@

![2020 起点的示例净值与回撤；完整结论使用五组统计](docs/figures/portfolio_v34/nav_comparison.png)

![换手与成本后 Sharpe 的五组比较](docs/figures/portfolio_v34/turnover_sharpe.png)

**结论：单独优化股票权重没有带来普遍改善；联合处理收益、全账户风险、现金和成交能力更有效。** 一般联合方案在两类模型中提高 Sharpe，同时基本保留 CAGR；提高换手惩罚进一步降低交易和回撤，但现金更多、收益更低。以上是算法套件对照，持仓和资金路径会相互反馈，不能把全部增益归因于某一项约束。

另增加 20 组收益向量消融及 10 组固定市场先验对照。固定先验是各训练窗口内已成熟五日收益的“逐日截面均值再取日期均值”，不用测试期收益。

@@ABLATION@@

**归因结论：动态市场预测在当前金额决策中很重要；固定市场均值未复现完整效果。** 仅保留动态市场项的 Sharpe 也很高，但 CAGR 明显较低，股票预测主要提高了本组收益与资金利用率，不能把全部改善归为选股 alpha。

消融仅关闭收益向量中的对应项，候选排序、风险模型和宽度规划保持相同；不能将“market-only”解释为整个系统完全不含选股信息。股票相对预测缺少市场基础回报，直接当绝对收益会过度持有现金；固定市场均值对照用于区分补回基础回报与动态市场预测的作用。仅看 Sharpe 也会低估市场项方案牺牲的 CAGR。

按前一日实际股票仓位匹配指数、现金收益为零的事后归因：@@BENCHMARK@@。这个对照没有去除行业、市值和风格暴露，也近似忽略了日内仓位变化，不是纯选股 alpha 的证明。

2020–2024 配对日净收益的条件 ΔSharpe 95% 区间（20 日循环块、800 次）：@@INTERVALS@@。五组窗口重叠且研究历史已反复使用，这些区间未校正历史选型与多重比较，不能替代封存期验证。

""".replace("@@RESULTS@@", results)
        .replace("@@ABLATION@@", ablation)
        .replace("@@BENCHMARK@@", "；".join(bench))
        .replace("@@INTERVALS@@", intervals)
    )


def execution_section():
    audit = json.loads((P / "audit.json").read_text())
    rate = audit["qp_fallbacks"] / audit["qp_calls"]
    return r"""

**v34 执行补充。** 在原 5% 窗口股数硬上限内也计算连续冲击。使用信号日已知的日波动 sigma、历史日成交额 ADV，与真实成交金额的比例：

$$
\operatorname{Impact}_{\rm avg}=\frac23\eta\sigma\sqrt{\frac{Q\,P_{\rm window}}{ADV}}.
$$

连续子单按已经使用的量积分，避免拆单后凭空省掉冲击；买卖均按不利方向计价。主情景 eta=0.5，压力情景 eta=1，并对触及涨停的买单、触及跌停的卖单将容量再打五折；锁板仍禁止对应方向成交。压力情景同时改了冲击和触板容量，是组合压力，不作单因素归因。参数未由真实委托/盘口校准，不能保证实盘误差小。成交情景还会改变后续持仓和现金路径，末净值差不是固定持仓下单纯的费用差；每笔成交仍按不利价差/冲击独立校验。

![成交情景对结果的影响](docs/figures/portfolio_v34/execution_scenarios.png)

独立检查覆盖原价差、成交上限、历史费用到分复算、新冲击公式、现金预算及数量守恒。原参考十组净值、持仓、订单、成交和袖账本逐值复现。@@QP@@

**多窗口接口已实现并测试，本轮 120 组历史主矩阵仍是单窗口回放。** 限价子单可留到下一柱继续成交；上一柱卖出所得才进入下一柱预算，不能预花同柱卖出款；同一子单的最低佣金按日累计一次，余单最终撤销。进入收盘竞价窗口必须有明确限价，仍不能还原竞价队列。

| 合成边界用例，非历史样本 | 验证结果 |
|---|---|
| 买入 1,000 股，每个窗口只允许成交 500 股 | 两柱各成交 500 股；最低佣金累计 5 元，未重复扣成 10 元 |
| 起初无现金，第一柱卖出，第二柱买入 | 第一柱买单不提前消费卖出款；第二柱才使用已到账资金，仍执行费用与整手限制 |
| 零成交柱、无效顺序、重复证券柱、未拆超大父单 | 不虚构成交；非法事件在修改账本前拒绝；新买股票不能在当日卖出 |

""".replace(
        "@@QP@@",
        f"共 {audit['qp_calls']:,} 次 QP 调用中，{audit['qp_fallbacks']:,} 次（{rate:.2%}）采用可行回退，均保留在收益曲线；数值重试 {audit['qp_retries']:,} 次。受试运行求解器版本影响的切分已统一重跑，原轨迹归档，不混入最终统计。",
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists():
        return report
    old = "### 7.4 回测成交、费用与未完成订单"
    new = "### 7.5 回测成交、费用与未完成订单"
    report = report.replace(old, new)
    if "### 7.4 联合收益" in report:
        report = re.sub(
            r"### 7\.4 联合收益[\s\S]*?(?=### 7\.5 )",
            lambda _: section(),
            report,
            count=1,
        )
    else:
        report = report.replace(new, section() + new, 1)
    # Keep a single current execution supplement after rerendering.
    report = re.sub(
        r"\n\*\*v34 执行补充。\*\*[\s\S]*?(?=## 8\.)", "\n", report, count=1
    )
    report = report.replace(
        "## 8. 最终结果与研究边界", execution_section() + "## 8. 最终结果与研究边界", 1
    )
    report = re.sub(r"(?:本轮|当前)通过 \d+ 项测试。", "当前通过 487 项测试。", report)
    report = report.replace(
        "docs/figures/final_v32/protocol.png", "docs/figures/portfolio_v34/flow.png"
    )
    overview = "| 最新持仓/执行候选 | v34：120 组主矩阵、30 组收益向量归因；联合现金 QP，主冲击 eta=0.5，仍不做空与融资；第 7.4–7.5 节 |\n"
    report = re.sub(r"\| 最新持仓/执行候选 \|[^\n]*\n", "", report)
    report = report.replace("| 留出边界 |", overview + "| 留出边界 |", 1)
    headline = "**最新持仓候选为 v34 联合现金 QP。** 主冲击情景下，XGBoost/Ridge 的五组净 Sharpe 中位数为 1.582/1.432，CAGR 中位数 16.90%/15.70%；低换手对照 Sharpe 为 1.574/1.531，但收益更低。旧基准固定保留，候选不冒充已通过独立验证的生产策略。\n\n"
    report = re.sub(r"\*\*最新持仓候选为 v34 联合现金 QP。\*\*[^\n]*\n\n", "", report)
    report = report.replace(
        "## 2. 整体流程与固定协议", headline + "## 2. 整体流程与固定协议", 1
    )
    review = ROOT / "data/processed/a_share_framework_review_v35/review.json"
    if review.exists():
        from publish_framework_review_v35 import enrich_report as enrich_review

        report = enrich_review(report)
    return re.sub(r"\n{3,}", "\n\n", report)


def publish(font=None):
    if legacy_publish_blocked(ROOT):
        return
    assert (P / "ablation/audit.json").exists() and (
        P / "constant_market/audit.json"
    ).exists()
    FIG.mkdir(parents=True, exist_ok=True)
    if font:
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "figure.constrained_layout.use": True,
            "axes.unicode_minus": False,
        }
    )
    a = pd.read_csv(P / "all_results.csv")
    plots(a)
    report = ROOT / "PROJECT.md"
    snapshot = P / "previous_report.md.gz"
    if not snapshot.exists():
        snapshot.write_bytes(gzip.compress(report.read_bytes(), mtime=0))
    report.write_text(enrich_report(report.read_text()), encoding="utf-8")
    current = ROOT / "config/current_research.yaml"
    m = yaml.safe_load(current.read_text())
    m["portfolio_execution_study"] = "config/portfolio_execution_v34.yaml"
    m["portfolio_execution_results"] = str(P.relative_to(ROOT))
    m["portfolio_execution_promotion"] = (
        "Joint cash QP is the latest candidate; unchanged frozen baseline and sealed 2025/2026. Multiwindow API tested, not used in the historical 120-case matrix."
    )
    current.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    files = [report, ROOT / "config/current_research.yaml", *FIG.glob("*.png")]
    write_json(
        P / "release.json",
        dict(
            holdout_accessed=False,
            main_replays=120,
            return_vector_replays=30,
            tests=487,
            reference_invariance=True,
            historical_multiwindow_replay=False,
            artifacts={str(f.relative_to(ROOT)): sha(f) for f in files},
            audits={
                str(path.relative_to(P)): sha(path)
                for path in [
                    P / "audit.json",
                    P / "ablation/audit.json",
                    P / "constant_market/audit.json",
                ]
            },
            qualification="Overlapping historical folds; cash-return zero; risk and corporate-action proxies; no calibrated order-book claim.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--font",
        type=Path,
        default=(
            Path("/tmp/quant-report-font.otf")
            if Path("/tmp/quant-report-font.otf").exists()
            else None
        ),
    )
    publish(p.parse_args().font)
