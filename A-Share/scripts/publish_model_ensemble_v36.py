"""Publish controlled ensemble comparisons into the single maintained report."""

import argparse
import gzip
from pathlib import Path
from report_version import is_unified_report, legacy_publish_blocked
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from quant_research.ingest import ROOT
from quant_research.research_review import checked_file, digest
from research_model_ensemble_v36 import CFG, P, load
from fit_rich_factor_study import write_json

FIG = ROOT / "docs/figures/ensemble_v36"
LABELS = {
    "xgb": "XGBoost",
    "ridge": "Ridge",
    "rf": "RF",
    "extratrees": "ExtraTrees",
    "xr_raw50": "XGB/Ridge 收益 50/50",
    "xr_raw75": "XGB/Ridge 收益 75/25",
    "family_raw": "三家族收益等权",
    "xr_rank50": "XGB/Ridge 排名 50/50",
    "family_rank": "三家族排名等权",
    "xr_oof": "OOF 学习凸混合",
}


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def plots():
    static = pd.read_csv(P / "static_results.csv")
    cont = pd.read_csv(P / "continuous_results.csv")
    names = list(CFG["recipes"])
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6), layout="constrained", sharey=True)
    for i, name in enumerate(names):
        g = static.loc[static.model.eq(name)].sharpe
        axes[0].plot([g.min(), g.max()], [i, i], color="#91abb7", linewidth=2)
        axes[0].scatter(g.median(), i, color="#087f8c", s=30, zorder=3)
        for allocation, execution, offset, color, label in [
            ("reference", "volume_impact", -0.17, "#80909a", "原持仓"),
            ("joint_cash", "volume_impact", 0, "#087f8c", "联合现金"),
            ("joint_cash", "cautious", 0.17, "#c58d2b", "联合现金压力"),
        ]:
            value = cont.loc[
                cont.model.eq(name)
                & cont.allocation.eq(allocation)
                & cont.execution.eq(execution),
                "sharpe",
            ].iloc[0]
            axes[1].scatter(
                value, i + offset, color=color, s=26, label=label if i == 0 else None
            )
    axes[0].set(title="五组静态联合持仓：中位数与最小/最大", xlabel="净 Sharpe")
    axes[1].set(title="连续账户：同一资金/仓位跨年", xlabel="净 Sharpe")
    axes[0].set_yticks(y, [LABELS[n] for n in names])
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(axis="x", alpha=0.15)
    fig.savefig(FIG / "comparison.png", dpi=180)
    plt.close(fig)
    corr = pd.read_csv(P / "continuous_complementarity.csv")
    bases = ["xgb", "ridge", "rf", "extratrees"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for ax, col, title in zip(
        axes,
        ["prediction_rank_correlation", "error_correlation"],
        ["同日预测排序相关", "同日相对收益预测误差相关"],
    ):
        values = (
            corr.pivot(index="first", columns="second", values=col)
            .reindex(index=bases, columns=bases)
            .to_numpy()
        )
        ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=1)
        ax.set_xticks(range(4), [LABELS[n] for n in bases], rotation=20)
        ax.set_yticks(range(4), [LABELS[n] for n in bases])
        ax.set_title(title)
        for i in range(4):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    (
                        f"{values[i,j]:.4f}"
                        if col == "error_correlation"
                        else f"{values[i,j]:.2f}"
                    ),
                    ha="center",
                    va="center",
                    color="white" if values[i, j] > 0.65 else "black",
                )
    fig.savefig(FIG / "complementarity.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 6),
        layout="constrained",
        sharex=True,
        gridspec_kw=dict(height_ratios=[2, 1]),
    )
    # Fixed before results: anchors, primary fixed blend, family and learned blend.
    for name, color in [
        ("xgb", "#5c6b73"),
        ("ridge", "#a0a8ad"),
        ("xr_raw50", "#087f8c"),
        ("family_raw", "#cf8b24"),
        ("xr_oof", "#9157a0"),
    ]:
        path = (
            P
            / "continuous/backtest/runs"
            / f"v36_{name}__joint_cash_volume_impact/nav.parquet"
        )
        n = pd.read_parquet(path, columns=["trade_date", "nav"])
        dates = pd.to_datetime(n.trade_date)
        wealth = n.nav.to_numpy() / 1e8
        axes[0].plot(dates, wealth, label=LABELS[name], color=color, linewidth=1.2)
        axes[1].plot(
            dates,
            (wealth / np.maximum.accumulate(wealth) - 1) * 100,
            color=color,
            linewidth=1,
        )
    axes[0].set(
        title="预先指定的联合持仓方案，2020–2024 连续账户", ylabel="净值 / 初始资金"
    )
    axes[0].legend(ncol=3, fontsize=9)
    axes[1].set(ylabel="回撤（%）")
    axes[1].set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"))
    for ax in axes:
        ax.grid(alpha=0.15)
    fig.savefig(FIG / "nav.png", dpi=180)
    plt.close(fig)


def section():
    static = pd.read_csv(P / "static_results.csv")
    continuous = pd.read_csv(P / "continuous_results.csv")
    c = continuous.loc[
        continuous.allocation.eq("joint_cash")
        & continuous.execution.eq("volume_impact")
    ].set_index("model")
    delta = pd.read_csv(P / "paired_fold_deltas.csv").set_index("model")
    prediction = pd.read_csv(P / "continuous_prediction_metrics.csv").set_index("model")
    hurdle = pd.read_csv(P / "hurdle_sensitivity.csv")
    mix = pd.read_csv(P / "mixing_audit.csv")
    rows = []
    for name in CFG["recipes"]:
        g = static.loc[static.model.eq(name)]
        r = c.loc[name]
        rows.append(
            [
                LABELS[name],
                f"{g.sharpe.median():.3f} [{g.sharpe.min():.3f}, {g.sharpe.max():.3f}]",
                f"{int(delta.loc[name,'better_folds'])}/5",
                f"{r.sharpe:.3f}",
                f"{r.cagr:.2%}",
                f"{r.calmar:.3f}",
                f"{r.annual_gross_turnover:.2f}",
            ]
        )
    results = table(
        [
            "预测方式",
            "五组 Sharpe 中位数 [最小, 最大]",
            "优于 XGB 组数",
            "连续 Sharpe",
            "连续 CAGR",
            "连续 Calmar",
            "连续年换手",
        ],
        rows,
    )
    rows = []
    for name in [
        "xgb",
        "ridge",
        "xr_raw50",
        "xr_rank50",
        "family_raw",
        "family_rank",
        "xr_oof",
    ]:
        r = c.loc[name]
        p = prediction.loc[name]
        rows.append(
            [
                LABELS[name],
                f"{p.raw_rank_ic:.4f}",
                f"{p.selection_rank_ic:.4f}",
                f"{p.top200_excess5d * 10000:.1f}bp",
                f"{r.mean_cash_weight:.1%}",
                f"{r.value_fill_fraction:.1%}",
                f"{r.max_drawdown:.2%}",
            ]
        )
    diagnostic = table(
        [
            "预测方式",
            "纯收益预测 RankIC",
            "最终选股分数 RankIC",
            "Top200 五日相对收益",
            "平均现金",
            "金额成交率",
            "最大回撤",
        ],
        rows,
    )
    primary = c.loc["xr_raw50"]
    base = c.loc["xgb"]
    change = f"50/50 收益混合相对 XGBoost：连续 Sharpe {primary.sharpe-base.sharpe:+.3f}，CAGR {primary.cagr-base.cagr:+.2%}，最大回撤 {primary.max_drawdown-base.max_drawdown:+.2%}；五组配对 ΔSharpe 中位数 {delta.loc['xr_raw50','median_delta']:+.3f}"
    ci = pd.read_csv(P / "paired_uncertainty.csv")
    q = ci.loc[ci.model.eq("xr_raw50") & ci.block.eq(20)].iloc[0]
    h = hurdle.loc[
        hurdle.model.eq("xr_raw50")
        & hurdle.allocation.eq("joint_cash")
        & hurdle.execution.eq("volume_impact")
    ].iloc[0]
    a = load(P / "audit.json")
    bounds = "、".join(f"{int(r.fold)}：{r.xgb_weight:.1%}" for r in mix.itertuples())
    return (
        r"""### 6.4 多模型混合：互补性、量纲与可交易效果（v36）

**研究问题：固定单模型和交易系统，混合预测能否稳定改善收益、风险和换手？** 本轮输入仍为 61 列 RankX，标签仍为五日相对收益。XGBoost、Ridge、RF、ExtraTrees 全部沿用各切分的冻结模型；市场头、1 亿元、五袖、状态筛选、税费及成交约束保持相同。

| 混合方式 | 固定定义 |
|---|---|
| 单模型 | XGBoost、Ridge、RF、ExtraTrees，均重新走相同回放流程作对照 |
| 收益混合 | XGBoost/Ridge 50/50、75/25；三家族等权为 XGB 1/3、Ridge 1/3、RF/ExtraTrees 各 1/6，避免两个 bagging 模型获得双倍家族权重 |
| 排名混合 | 同日各模型先转 Rank，再按 50/50 或三家族等权平均；仅改变选股排序，QP 仍使用对应的原始收益混合 |
| OOF 学习混合 | XGB/Ridge 的非负凸权重，仅使用训练期滚动样本外预测；权重向 50/50 收缩，XGB 权重限定 10%–90%，不搜索边界与惩罚系数 |

混合权重是预测系数，不是资产持仓权重，也不等于把资金分给两个独立策略。收益率与排序的两个通道明确分开。令 R_t 为同日 RankX，q 为原有历史风险倾斜：

$$
\widehat\alpha^{\rm ens}_{i,t}=\sum_m w_m\widehat\alpha^{(m)}_{i,t},\qquad
s^{\rm raw}_{i,t}=R_t(\widehat\alpha^{\rm ens}_{i,t})+0.65q_{i,t},\qquad
s^{\rm rank}_{i,t}=R_t\!\left(\sum_mw_mR_t(\widehat\alpha^{(m)}_{i,t})\right)+0.65q_{i,t}.
$$

QP 的收益向量仍按第 7.4 节构造，不能把无量纲 Rank 当成收益率与交易成本比较。收益混合与排名混合的配对使用相同的原始收益向量，可检查选股顺序改变的影响；实际持仓、现金及成交路径会随之反馈。

OOF 在 2016–2019 额外完成 8 次 Ridge/XGB 拟合，参数与原模型一致；例如预测 2016 年的模型只训练至 2015 年末。随后复用各冻结模型在其测试首年的预测，例如 2010–2019 训练的模型只贡献 2020 年 OOF 预测。这是训练内部交叉拟合，没有新增独立验证集或超参数搜索。外层截止 c 的混合训练样本只来自基模型未参与拟合的年份，且 1d/5d 标签均在 c 前成熟：

$$
w_c=\arg\min_{0.1\le w\le0.9}\left\{\mathbb E_{\rm day}\left[(y^{\rm rel}-w\widehat\alpha^{X}-(1-w)\widehat\alpha^{R})^2\right]+0.1\mathbb E_{\rm day}\left[(\widehat\alpha^{X}-\widehat\alpha^{R})^2\right]\,(w-0.5)^2\right\}.
$$

日期等权，日内股票等权；目标只对该训练集合减同日中位数。学习到的 XGB 权重：@@WEIGHTS@@。这优化的是预测误差，不是 Sharpe；达到边界也不代表实盘最优权重。OOF 防止本次权重拟合使用自身训练预测或外层未来标签，不能消除先前反复使用研究历史的选型偏差。

![连续年度模型的预测与误差互补性](docs/figures/ensemble_v36/complementarity.png)

相关矩阵使用有效标签截面内的每日相关再按日期平均。误差相对同日收益中位数计算，共享不可预测的个股收益会抬高误差相关；低预测相关本身也不能证明新增信息有用。

**完整比较为 50 组静态账户、20 组连续主情景账户、10 组连续压力账户，共 80 组。** 下表五组统计固定使用联合现金 QP 和主冲击；连续列来自逐年换模型、资金/持仓不重置的同口径账户。未按各年结果挑选配方。

@@RESULTS@@

![五组极值与连续账户的完整比较](docs/figures/ensemble_v36/comparison.png)

@@PRIMARY@@。这是预先指定主比较；其 20 日配对块 ΔSharpe 95% 条件区间为 [@@LOW@@, @@HIGH@@]，不作多轮历史选择校正或独立验证声明。

@@DIAGNOSTIC@@

Top200 先按当日完整候选分数选出，再对其中有效标签计算五日收益减当日有效截面均值，最后日期等权；是成本前、重叠窗口的诊断，不能复利成策略净值。标签覆盖率约 99.8%，缺失仍可能非随机。整体 IC 更高不保证头部股票收益更高。

原始收益模型输出幅度不同，等权收益混合会同时改变预测幅度、选股和现金利用率。因此结果不全部归因于独立 alpha 的分散化；IC、回撤、换手和现金需一起看。纯收益混合与同权重排名混合的纯收益 IC 相同，而最终排序和实际持仓可以不同。

![预先指定的两单模型与三混合方案净值、回撤](docs/figures/ensemble_v36/nav.png)

50/50 主混合在固定 2% 年利率门槛、现金不计息下的连续 Sharpe 为 @@HURDLE@@。更高冲击情景与逐年结果全部保留，不只展示最好的一条曲线。

**本轮没有获得稳定超越 XGBoost 的混合方案，继续保留原候选。** 预先指定的 50/50 主比较未获支持；75/25 与 OOF 混合各在 3/5 静态切分改善，但在联合现金、主冲击情景下，全部混合的连续 Sharpe 都低于 XGBoost。三家族混合提高全截面 IC，却未提高 Top200 相对收益，五组静态 Sharpe 均更低。混合普遍减少换手，75/25 的连续回撤也略低，但收益风险指标没有共同胜出。主 50/50 的现金比 XGB 更少、成交率差异较小，不能把退步直接解释为现金拖累或成交不足；仍需区分选股尾部、预测校准与交易路径的贡献。

原逆波动持仓下，50/50 排名混合的连续 Sharpe 为 1.491，对照 XGB 为 1.474；切换到联合现金后为 1.557 对 1.611。这是小幅、条件性的差异，说明混合与持仓规则需要配对研究，不能外推为 ensemble 普遍无效。压力情景同时改变冲击与触板容量，成交路径会变化；个别净值更高也不代表滑点创造收益。

股票模型混合、股票收益校准和市场择时是不同问题；本轮只研究股票头混合，市场头保持不变。下一项值得验证的是训练期 OOF 的收益幅度/头部校准，以及不同因子分支形成的互补模型，不用外层测试收益重新选择混合权重。

验证包括独立求解混合权重、逐年标签成熟检查、80 组净值指标独立复算、原 XGB/Ridge 静态及连续账本逐值复现，以及 @@ORDERS@@ 笔委托、@@FILLS@@ 笔成交独立对账。原有财报点时性、公司行动及冲击校准假设继续适用，2025/2026 未打开。

复现：[方案配置](config/model_ensemble_v36.yaml) · [研究入口](scripts/research_ensemble_platform_v36.py) · [量纲与未来标签反例测试](tests/test_model_ensemble.py)。明细与账本位于本地 `data/processed/a_share_model_ensemble_v36/`。

""".replace("@@WEIGHTS@@", bounds)
        .replace("@@RESULTS@@", results)
        .replace("@@PRIMARY@@", change)
        .replace("@@LOW@@", f"{q.lower:+.3f}")
        .replace("@@HIGH@@", f"{q.upper:+.3f}")
        .replace("@@DIAGNOSTIC@@", diagnostic)
        .replace("@@HURDLE@@", f"{h.sharpe_2pct_hurdle:.3f}")
        .replace("@@ORDERS@@", f"{a['orders']:,}")
        .replace("@@FILLS@@", f"{a['fills']:,}")
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists() or not (P / "tests.json").exists():
        return report
    report = re.sub(r"\n### 6\.4 多模型混合[\s\S]*?(?=\n## 7\.)", "\n", report, count=1)
    report = report.replace(
        "## 7. 从分数到持仓与真实成交", section() + "## 7. 从分数到持仓与真实成交", 1
    )
    row = "| 最新模型混合 | v36：4 个单模型、6 种混合、80 组回放；IC 改善未形成稳定的净回测优势，保留 XGB；第 6.4 节 |\n"
    report = re.sub(r"\| 最新模型混合 \|[^\n]*\n", "", report)
    report = report.replace("| 留出边界 |", row + "| 留出边界 |", 1)
    report = re.sub(
        r"当前通过 \d+ 项测试。",
        f"当前通过 {load(P/'tests.json')['tests']} 项测试。",
        report,
    )
    advanced = ROOT / "data/processed/a_share_advanced_pipeline_v37"
    if (advanced / "audit.json").exists() and (advanced / "tests.json").exists():
        from publish_advanced_pipeline_v37 import enrich_report as enrich_advanced

        report = enrich_advanced(report)
    return re.sub(r"\n{3,}", "\n\n", report)


def publish(font=None):
    if legacy_publish_blocked(ROOT):
        return
    a = load(P / "audit.json")
    checked_file(P / "registered_plan.json", a["registered_plan_sha256"])
    checked_file(
        ROOT / "scripts/analyze_model_ensemble_v36.py", a["analysis_source_sha256"]
    )
    if (
        a["holdout_accessed"]
        or a["static_replays"] != 50
        or a["continuous_replays"] != 30
    ):
        raise ValueError("Incomplete ensemble matrix")
    metrics_audit = load(P / "metrics_audit.json")
    if metrics_audit["cases"] != 80:
        raise ValueError("Performance metrics audit is incomplete")
    checked_file(
        ROOT / "scripts/audit_ensemble_metrics_v36.py", metrics_audit["source_sha256"]
    )
    t = load(P / "tests.json")
    if t["failures"] or t["errors"] or t["skipped"]:
        raise ValueError("Ensemble tests did not pass")
    for name, expected in t["test_sources"].items():
        checked_file(ROOT / name, expected)
    FIG.mkdir(parents=True, exist_ok=True)
    if font:
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
        }
    )
    plots()
    report = ROOT / "PROJECT.md"
    if not (P / "previous_report.md.gz").exists():
        (P / "previous_report.md.gz").write_bytes(
            gzip.compress(report.read_bytes(), mtime=0)
        )
    report.write_text(enrich_report(report.read_text()))
    current = ROOT / "config/current_research.yaml"
    m = yaml.safe_load(current.read_text())
    m["ensemble_study"] = dict(
        protocol="config/model_ensemble_v36.yaml",
        entry="scripts/research_ensemble_platform_v36.py",
        evidence=str(P.relative_to(ROOT)),
        candidate_automatically_promoted=False,
        holdout_approved=False,
    )
    current.write_text(yaml.safe_dump(m, allow_unicode=True, sort_keys=False))
    write_json(
        P / "release.json",
        dict(
            holdout_accessed=False,
            candidate_automatically_promoted=False,
            report_sha256=digest(report),
            audit_sha256=digest(P / "audit.json"),
            tests=t["tests"],
            evidence={
                p.name: digest(p)
                for p in [
                    P / "registered_plan.json",
                    P / "audit.json",
                    P / "metrics_audit.json",
                    P / "tests.json",
                    *P.glob("*.csv"),
                ]
            },
            figures={str(p.relative_to(ROOT)): digest(p) for p in FIG.glob("*.png")},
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
