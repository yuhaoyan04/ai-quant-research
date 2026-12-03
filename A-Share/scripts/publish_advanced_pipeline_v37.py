"""Publish input/output/risk ablations, without test-selected promotion."""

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
from research_advanced_pipeline_v37 import CFG, P, load
from fit_rich_factor_study import write_json

FIG = ROOT / "docs/figures/advanced_v37"
LABELS = {
    "xgb": "原 XGBoost",
    "ridge": "原 Ridge",
    "ridge_gaussian": "Ridge 高斯分位",
    "ridge_whiten": "Ridge 高斯去相关",
    "ridge_conditional": "Ridge 条件残差高斯",
    "xgb_conditional": "XGB 条件残差 Rank",
    "xgb_scale": "XGB OOF 线性校准",
    "xgb_curve": "XGB OOF 单调校准",
    "ridge_curve": "Ridge OOF 单调校准",
}


def return_unit_section():
    root = P / "return_units_followup"
    audit = load(root / "audit.json")
    continuous = pd.read_csv(root / "continuous_results.csv")
    parent = pd.read_csv(P / "continuous_results.csv").set_index(
        ["model", "allocation", "execution"]
    )
    hurdle = pd.read_csv(root / "hurdle_sensitivity.csv").set_index(
        ["model", "allocation", "execution"]
    )
    rows = []
    for model in ["xgb_scale", "xgb_curve", "ridge_curve"]:
        for profile in ["legacy", "pca10", "pca08"]:
            r = continuous.loc[
                continuous.model.eq(model)
                & continuous.allocation.eq(profile)
                & continuous.execution.eq("volume_impact")
            ].iloc[0]
            old = parent.loc[(model, profile, "volume_impact")]
            h = hurdle.loc[(model, profile, "volume_impact")]
            rows.append(
                [
                    LABELS[model] + "/" + profile,
                    f"{r.sharpe:.3f}",
                    f"{r.sharpe-old.sharpe:+.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.calmar:.3f}",
                    f"{h.realized_volatility:.2%}",
                    f"{r.mean_cash_weight:.1%}",
                ]
            )
    results = table(
        [
            "校准后系数 1.0",
            "连续 Sharpe",
            "对同方案 0.25 的变化",
            "CAGR",
            "Calmar",
            "实际年化波动",
            "平均现金",
        ],
        rows,
    )
    primary = continuous.loc[
        continuous.model.eq("xgb_curve")
        & continuous.allocation.eq("pca10")
        & continuous.execution.eq("volume_impact")
    ].iloc[0]
    h = hurdle.loc[("xgb_curve", "pca10", "volume_impact")]
    return f"""**量纲诊断后的追加对照：保留原 138 组，另登记 42 组，不覆盖原实验。** 原 XGB 对 Top200 的五日相对收益预测约 110bp，观察均值约 35bp；OOF 单调校准后预测约 41bp。原组合层的经验系数 0.25 会再压缩一次；这不代表代码算错，也不能预设全部取消一定最优，因此只追加 0.25 对 1.0 的匹配比较，市场项和所有约束不变。

追加发生在查看预测诊断及部分原实验结果之后，**不是事后声称全都预注册，也不是新的独立验证**。只调整已校准三种输出的系数，新增 30 组静态、12 组连续/压力账户；本轮累计 180 组。每年仍使用训练期 OOF 校准，不按测试表现挑选年度系数。

{results}

追加主比较 XGB 单调校准/PCA10 的 Sharpe 为 {primary.sharpe:.3f}，CAGR 为 {primary.cagr:.2%}，2% 机会成本门槛下 Sharpe 为 {h.sharpe_2pct:.3f}。新增 {audit['orders']:,} 笔委托、{audit['fills']:,} 笔成交通过相同审计；预测信号不变，仅收益置信系数改变。全部追加结果保留，不根据最高单项值重新命名主方案。

"""


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def common_risk_section():
    root = P / "common_risk_repair"
    a = load(root / "audit.json")
    c = pd.read_csv(root / "continuous_results.csv")
    s = pd.read_csv(root / "static_results.csv")
    rows = []
    for model in ["xgb", "xgb_conditional", "xgb_curve"]:
        for profile in ["pca_only", "pca10"]:
            r = c.loc[
                c.model.eq(model)
                & c.allocation.eq(profile)
                & c.execution.eq("volume_impact")
            ].iloc[0]
            g = s.loc[s.model.eq(model) & s.allocation.eq(profile)].sharpe
            rows.append(
                [
                    LABELS[model] + "/" + profile,
                    f"{g.median():.3f} [{g.min():.3f}, {g.max():.3f}]",
                    f"{r.sharpe:.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.max_drawdown:.2%}",
                    f"{r.annual_gross_turnover:.2f}",
                ]
            )
    results = table(
        [
            "保留第一主成分风险",
            "五组 Sharpe 中位数 [最小,最大]",
            "连续 Sharpe",
            "CAGR",
            "最大回撤",
            "年换手",
        ],
        rows,
    )
    old = pd.read_csv(P / "risk_forecast_calibration.csv")
    new = pd.read_csv(root / "risk_forecast_calibration.csv")
    rows = []
    for label, frame, model, profile in [
        ("原单市场风险模型", old.loc[old.phase.eq("initial")], "xgb", "legacy"),
        ("初版 PCA10", old.loc[old.phase.eq("initial")], "xgb", "pca10"),
        ("共同风险修复 PCA10", new, "xgb", "pca10"),
        (
            "单调校准/初版 PCA10，系数 1",
            old.loc[old.phase.eq("units")],
            "xgb_curve",
            "pca10",
        ),
        ("单调校准/共同风险修复 PCA10，系数 1", new, "xgb_curve", "pca10"),
    ]:
        r = frame.loc[frame.model.eq(model) & frame.allocation.eq(profile)].iloc[0]
        rows.append(
            [
                label,
                f"{r.rms_forecast_annual_volatility:.2%}",
                f"{r.aligned_realized_annual_volatility:.2%}",
                f"{r.variance_ratio:.2f}",
            ]
        )
    calibration = table(
        [
            "各方案日终持仓对应的风险预测",
            "预测年化波动（RMS）",
            "对齐次日实际年化波动",
            "实际/预测方差",
        ],
        rows,
    )
    primary = c.loc[
        c.model.eq("xgb_curve")
        & c.allocation.eq("pca10")
        & c.execution.eq("volume_impact")
    ].iloc[0]
    best = (
        c.loc[c.execution.eq("volume_impact")]
        .sort_values("sharpe", ascending=False)
        .iloc[0]
    )
    all_continuous = pd.concat(
        [
            c,
            pd.read_csv(P / "continuous_results.csv"),
            pd.read_csv(P / "return_units_followup/continuous_results.csv"),
        ]
    )
    overall = all_continuous.loc[
        all_continuous.execution.eq("volume_impact")
    ].sharpe.max()
    outcome = (
        "本轮未实现连续净 Sharpe 2"
        if overall < 2
        else "历史连续账户出现 Sharpe 2 以上结果，仍需独立验证"
    )
    return f"""**风险诊断后的结构修复：另登记 37 组，共保留 217 组。** 初版 PCA 的共同风险统一乘 0.5，虽然保留个股方差且矩阵为半正定，却低估分散多头组合的共同波动。原模型预测与实际约 10.1%/10.3%；初版 PCA10 约 7.2%/10.3%。这属于风险模型设定缺陷，不能把低预测波动解释成持仓已经更安全。

最后追加固定修复：第一主成分权重从 0.5 恢复到 1，其余仍为 0.5；从个股剩余方差扣除新增对角项，保留每日 1% 波动下限。只变换既有历史快照，不拟合测试期放大倍数；XGB、条件残差 XGB 的收益系数仍为 0.25，单调校准为 1。30 组静态、6 组连续主情景和 1 组较高冲击账户单独归档；同样属于诊断后追加研究。

{calibration}

预测使用当时可用的风险快照与实际日终持仓，比较下一日账户收益；使用均方根波动，避免用平均波动低估组合风险。次日尾盘调仓、费用和公司行动代理仍使两者不构成精确等式。此表仅用于评价，没有将误差倍率反馈给交易参数。

{results}

![共同风险修复前后：风险校准与连续 Sharpe](docs/figures/advanced_v37/risk_repair.png)

修复主方案的连续 Sharpe 为 {primary.sharpe:.3f}；修复组连续主情景最高为 {best.sharpe:.3f}，均不将其自动替换为默认模型。新增 {a['orders']:,} 笔委托、{a['fills']:,} 笔成交经过相同守恒和时点审计。

**最终结论：{outcome}，全表连续主情景最高为 {overall:.3f}。** 输入、收益校准、持仓风险分别做了消融；复杂风险模型是否胜过原方法、风险预测是否更准确与 Sharpe 是否更高须分别验证。保留原默认框架与完整负结果，不再根据这段历史继续追选参数；2025/2026 封存不动。

"""


def plots():
    c = pd.read_csv(P / "continuous_results.csv")
    s = pd.read_csv(P / "static_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained", sharey=True)
    for i, name in enumerate(CFG["sources"]):
        for policy, offset, color in [
            ("legacy", -0.12, "#80929d"),
            ("pca10", 0.12, "#087f8c"),
        ]:
            g = s.loc[s.model.eq(name) & s.allocation.eq(policy)].sharpe
            axes[0].plot(
                [g.min(), g.max()], [i + offset, i + offset], color=color, alpha=0.6
            )
            axes[0].scatter(
                g.median(),
                i + offset,
                color=color,
                s=28,
                label=policy if i == 0 else None,
            )
        for policy, offset, color in [
            ("legacy", -0.18, "#80929d"),
            ("pca10", 0, "#087f8c"),
            ("pca08", 0.18, "#cf8b24"),
        ]:
            value = c.loc[
                c.model.eq(name)
                & c.allocation.eq(policy)
                & c.execution.eq("volume_impact"),
                "sharpe",
            ].iloc[0]
            axes[1].scatter(
                value, i + offset, color=color, s=28, label=policy if i == 0 else None
            )
    axes[0].set_yticks(range(9), [LABELS[n] for n in CFG["sources"]])
    axes[0].invert_yaxis()
    axes[0].set(title="五组静态 Sharpe：中位数及最小/最大", xlabel="净 Sharpe")
    axes[1].set(title="连续账户：原风险、PCA10、PCA08", xlabel="净 Sharpe")
    for ax in axes:
        ax.grid(axis="x", alpha=0.15)
        ax.legend(fontsize=8)
    fig.savefig(FIG / "comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11, 6),
        layout="constrained",
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    choices = [
        ("xgb", "legacy", "#70828d"),
        ("xgb", "pca10", "#447cbb"),
        ("xgb_curve", "legacy", "#b18b32"),
        ("xgb_curve", "pca10", "#087f8c"),
        ("xgb_conditional", "pca10", "#985c9e"),
    ]
    for model, policy, color in choices:
        n = pd.read_parquet(
            P
            / "continuous/backtest/runs"
            / f"v37_{model}__{policy}_volume_impact/nav.parquet",
            columns=["trade_date", "nav"],
        )
        dates = pd.to_datetime(n.trade_date)
        wealth = n.nav.to_numpy() / 1e8
        axes[0].plot(
            dates,
            wealth,
            color=color,
            label=LABELS[model] + "/" + policy,
            linewidth=1.1,
        )
        axes[1].plot(
            dates,
            (wealth / np.maximum.accumulate(wealth) - 1) * 100,
            color=color,
            linewidth=1,
        )
    axes[0].set(
        title="预先指定的输入/校准/风险对照；连续资金与五袖持仓",
        ylabel="净值 / 初始资金",
    )
    axes[0].legend(ncol=2, fontsize=8)
    axes[1].set(
        ylabel="回撤（%）",
        xlim=(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31")),
    )
    for ax in axes:
        ax.grid(alpha=0.15)
    fig.savefig(FIG / "nav.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained")
    for ax, year in zip(axes, [2020, 2024]):
        curve = load(P / f"fold_{year}/calibration/xgb_final.json")
        q = np.asarray(curve["midpoints"]) * 100
        ax.plot(
            q,
            np.array(curve["empirical"]) * 100,
            ".:",
            color="#b6a067",
            label="OOF 逐日分桶均值",
        )
        ax.plot(
            q,
            np.array(curve["linear_prior"]) * 100,
            "--",
            color="#8294a0",
            label="OOF 线性先验",
        )
        ax.plot(
            q, np.array(curve["curve"]) * 100, color="#087f8c", label="收缩后单调曲线"
        )
        ax.set(
            title=f"{year} 起点：仅使用之前成熟 OOF",
            xlabel="风险倾斜分数分位（%）",
            ylabel="未来五日相对收益（%）",
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.15)
    fig.savefig(FIG / "calibration.png", dpi=180)
    plt.close(fig)
    old = pd.read_csv(P / "risk_forecast_calibration.csv")
    new = pd.read_csv(P / "common_risk_repair/risk_forecast_calibration.csv")
    repair = pd.read_csv(P / "common_risk_repair/continuous_results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), layout="constrained")
    forecast, realized, sharpes = [], [], []
    for frame, result, profile in [
        (old.loc[old.phase.eq("initial")], c, "legacy"),
        (old.loc[old.phase.eq("initial")], c, "pca10"),
        (new, repair, "pca10"),
    ]:
        r = frame.loc[frame.model.eq("xgb") & frame.allocation.eq(profile)].iloc[0]
        forecast.append(r.rms_forecast_annual_volatility * 100)
        realized.append(r.aligned_realized_annual_volatility * 100)
        sharpes.append(
            result.loc[
                result.model.eq("xgb")
                & result.allocation.eq(profile)
                & result.execution.eq("volume_impact"),
                "sharpe",
            ].iloc[0]
        )
    x = np.arange(3)
    labels = ["原风险", "初版 PCA10", "共同风险修复 PCA10"]
    axes[0].bar(x - 0.18, forecast, 0.36, label="预测 RMS", color="#8294a0")
    axes[0].bar(x + 0.18, realized, 0.36, label="配对实际", color="#087f8c")
    axes[0].set(ylabel="年化波动（%）", title="同一 XGB 分数：风险预测与实际")
    axes[0].legend()
    axes[1].bar(x, sharpes, color=["#8294a0", "#cf8b24", "#087f8c"])
    axes[1].set(ylabel="连续净 Sharpe", title="风险校准与绩效是两个问题", ylim=(0, 2.1))
    axes[1].axhline(2, color="#b25b5b", linestyle="--", linewidth=1)
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=8)
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(FIG / "risk_repair.png", dpi=180)
    plt.close(fig)


def section():
    s = pd.read_csv(P / "static_results.csv")
    c = pd.read_csv(P / "continuous_results.csv")
    c = c.loc[c.execution.eq("volume_impact")].set_index(["model", "allocation"])
    paired = pd.read_csv(P / "paired_fold_deltas.csv").set_index(
        ["model", "allocation"]
    )
    h = pd.read_csv(P / "hurdle_sensitivity.csv").set_index(
        ["model", "allocation", "execution"]
    )
    rows = []
    base = c.loc[("xgb", "legacy")]
    g = s.loc[s.model.eq("xgb") & s.allocation.eq("legacy")].sharpe
    rows.append(
        [
            "原 XGB / legacy",
            f"{g.median():.3f} [{g.min():.3f}, {g.max():.3f}]",
            "—",
            f"{base.sharpe:.3f}",
            f"{base.cagr:.2%}",
            f"{base.calmar:.3f}",
            f"{base.annual_gross_turnover:.2f}",
            f"{base.mean_cash_weight:.1%}",
        ]
    )
    for name in CFG["sources"]:
        row = c.loc[(name, "pca10")]
        g = s.loc[s.model.eq(name) & s.allocation.eq("pca10")].sharpe
        rows.append(
            [
                LABELS[name] + " / PCA10",
                f"{g.median():.3f} [{g.min():.3f}, {g.max():.3f}]",
                f"{int(paired.loc[(name,'pca10'),'better_folds'])}/5",
                f"{row.sharpe:.3f}",
                f"{row.cagr:.2%}",
                f"{row.calmar:.3f}",
                f"{row.annual_gross_turnover:.2f}",
                f"{row.mean_cash_weight:.1%}",
            ]
        )
    results = table(
        [
            "方案",
            "五组 Sharpe 中位数 [最小,最大]",
            "优于原 XGB",
            "连续 Sharpe",
            "CAGR",
            "Calmar",
            "年换手",
            "平均现金",
        ],
        rows,
    )
    rows = []
    for policy in ["legacy", "pca_only", "legacy10", "pca10", "pca08"]:
        row = c.loc[("xgb", policy)]
        risk = h.loc[("xgb", policy, "volume_impact")]
        rows.append(
            [
                policy,
                f"{row.sharpe:.3f}",
                f"{row.cagr:.2%}",
                f"{row.max_drawdown:.2%}",
                f"{risk.realized_volatility:.2%}",
                f"{row.risk_projection_days:.0f}",
                f"{row.risk_budget_relaxed_days:.0f}",
            ]
        )
    ablation = table(
        [
            "固定原 XGB 的持仓对照",
            "Sharpe",
            "CAGR",
            "最大回撤",
            "实际日收益年化波动",
            "投影日期数",
            "预算无法满足日期数",
        ],
        rows,
    )
    primary = c.loc[("xgb_curve", "pca10")]
    ph = h.loc[("xgb_curve", "pca10", "volume_impact")]
    best = (
        c.loc[c.index.get_level_values("allocation").isin(["legacy", "pca10", "pca08"])]
        .sort_values("sharpe", ascending=False)
        .iloc[0]
    )
    bestkey = c.loc[
        c.index.get_level_values("allocation").isin(["legacy", "pca10", "pca08"])
    ].sharpe.idxmax()
    summary = f"预设主方案 XGB 单调校准 + PCA10：连续 Sharpe {primary.sharpe:.3f}、CAGR {primary.cagr:.2%}、Calmar {primary.calmar:.3f}，最大回撤 {primary.max_drawdown:.2%}；2% 机会成本门槛下 Sharpe {ph.sharpe_2pct:.3f}。主方案相对原 XGB 的 Sharpe 变化为 {primary.sharpe-base.sharpe:+.3f}。"
    besttext = f"本轮连续主情景的历史最高为 {LABELS[bestkey[0]]}/{bestkey[1]}，Sharpe {best.sharpe:.3f}、CAGR {best.cagr:.2%}；这是全表中的事后描述，不把它改称预设主方案或自动部署候选。"
    a = load(P / "audit.json")
    ci = pd.read_csv(P / "paired_uncertainty.csv")
    q = ci.loc[
        ci.model.eq("xgb_curve") & ci.allocation.eq("pca10") & ci.block.eq(20)
    ].iloc[0]
    actual = pd.read_csv(P / "actual_risk_diagnostics.csv")
    risk = actual.loc[
        actual.model.eq("xgb_curve")
        & actual.allocation.eq("pca10")
        & actual.execution.eq("volume_impact")
    ].iloc[0]
    return (
        r"""### 6.5 输入输出校准与统计风险预算（v37）

**研究问题：改善特征表达、把分数校准成收益，再用账户风险约束降低回撤，能否比继续混合模型更有效？** 固定 61 列因子、五日标签和原模型超参，新拟合 20 次模型；不改变股票状态筛选、1 亿元、五袖、实际现金、5% 成交容量、历史费用或滑点。五组扩展切分与连续账户分开汇报，2025/2026 继续封存。

| 环节 | 本轮固定设置及作用 |
|---|---|
| 高斯分位 | 当前截面平均名次用 Blom 概率转标准正态；保留并列，单股截面为 0 |
| 条件残差 | 每日把其他因子对截距、市值 Rank、成交额 Rank 回归，再对残差排名；两个控制因子仍保留，并非把整个策略做市值/流动性中性 |
| 训练期去相关 | 高斯输入的训练期日期等权协方差，20% 对角收缩后 Cholesky 白化；只用起点前共同成熟样本拟合。它改变 Ridge 的正则几何，不增加信息 |
| OOF 收益校准 | 复用 2016 起的真实滚动样本外预测；线性斜率限定 0.25–4；单调曲线用 20 桶逐日均值及 252 个伪日的线性先验收缩，均只用训练期成熟标签 |
| 输出量纲 | 对预测和真实收益按训练日截面均值中心化；预测时只中心化当日预测。校准结果是五日收益率单位，原候选排序不变，单独检验配权输入 |
| 统计风险 | 每月末用此前 120 日收益估计 5 个主成分，初版低秩权重 0.5；仅风险估计将日收益截到 ±30%，缺值用当日市场中位收益填补，少于 96 日历史回退对角方差 0.0009；剩余方差下限 0.0001，不借用未来行业分类 |
| 风险预算 | 原 QP 为对照；主风险方案为 PCA + 10% 年化事前风险预算，8% 为固定次要对照；另做仅 PCA、仅原风险预算的消融 |

高斯与训练白化的定义为：

$$
G_{i,t}=\Phi^{-1}\!\left(\frac{\operatorname{rank}_t(X_{i,t})-0.375}{n_t+0.25}\right),\quad
S_c=0.8\widehat\Sigma_{G,\mathcal T_c}+0.2\operatorname{diag}(\widehat\Sigma_{G,\mathcal T_c}),\quad
X^W=(G-\widehat\mu_{\mathcal T_c})L_c^{-\top},\quad S_c=L_cL_c^\top.
$$

截面变换只看当日已完成数据，白化参数只看训练段。校准也只取基模型未参与拟合年份的预测，且标签可用日严格早于外层起点；没有在测试曲线上搜索斜率、桶数、风险预算或超参。

![训练期 OOF 的风险分数—未来收益校准](docs/figures/advanced_v37/calibration.png)

**风险目标不是实际风险保证。** PCA 风险矩阵由低秩加载 B 与剩余方差 D 构造；给定其他袖实际权重 p、刷新袖占账户比例 F：

$$
\Sigma_d=BB^\top+D,\qquad
252(p+Fw)^\top\Sigma_d(p+Fw)\le\sigma_*^2.
$$

先求原形式的现金/容量约束 QP，再沿目标仓位与“按预测容量可减持到的最低仓位”之间寻找满足风险预算的最大保留点。这是可行线段上的投影，**不是精确的二次约束优化最优解**。被动持仓已超预算时，选线段最小风险点并标记放宽；实际部分成交、价格变动也会使最终持仓超出目标。风险只控制预测分布，未把模型估计当成真实协方差。

本轮为 **100 组静态、29 组连续主情景、9 组连续压力账户，共 138 组**。下表预设 PCA10 作为输入/输出方案的共同持仓规则，原 XGB/legacy 作为统一参照；原风险下的全部对应方案也保留在图和机器表。

@@RESULTS@@

![五组静态与连续账户的全部输入输出方案](docs/figures/advanced_v37/comparison.png)

@@SUMMARY@@ @@BEST@@

@@ABLATION@@

这组固定原 XGB 的消融用于区分协方差与风险投影的作用；其他行同时改变输入或校准时，不能把收益全部归因于组合层。预算未满足日期保留在净值，不删除困难行情或失败样本。

![预先指定的原模型、校准与风险对照净值](docs/figures/advanced_v37/nav.png)

主方案 20 日配对块 ΔSharpe 95% 条件区间为 [@@LOW@@, @@HIGH@@]。年度片段、2%/3% 利率门槛、实际波动、仓位匹配指数和较高冲击情景全部归档；此前已多次使用研究历史，不能把超过 2 的某个历史数值称为独立验证。仓位匹配指数也未消除行业、市值或风格暴露。

以同一决策风险快照计算主方案实际日终持仓风险，平均年化预测波动为 @@ACTUAL@@，@@ABOVE@@ 的有持仓日期超过 10% 预算；这是部分成交与价格变化后的检查，不能用目标仓位的波动冒充真实持仓已达标。

验证包括输入变换与校准的未来数据反例测试、138 组绩效独立复算、现金/税费/容量守恒、投影可行性、风险快照时点，以及原 XGB/Ridge 账本逐值复现。共检查 @@ORDERS@@ 笔委托、@@FILLS@@ 笔成交。财报点时性、公司行动经济账本和真实冲击校准的既有假设仍保留，不自动替换默认模型。

@@RETURN_UNITS@@

@@COMMON_RISK@@

复现：[固定方案](config/advanced_pipeline_v37.yaml) · [量纲追加方案](config/advanced_return_units_v37.yaml) · [共同风险修复](config/advanced_common_risk_v37.yaml) · [顺序运行](scripts/research_advanced_platform_v37.py) · [核心反例测试](tests/test_advanced_pipeline.py)。本地机器证据在 `data/processed/a_share_advanced_pipeline_v37/`。

""".replace("@@RESULTS@@", results)
        .replace("@@SUMMARY@@", summary)
        .replace("@@BEST@@", besttext)
        .replace("@@ABLATION@@", ablation)
        .replace("@@LOW@@", f"{q.lower:+.3f}")
        .replace("@@HIGH@@", f"{q.upper:+.3f}")
        .replace("@@ACTUAL@@", f"{risk.mean_actual_weight_forecast_sigma:.2%}")
        .replace("@@ABOVE@@", f"{risk.fraction_above_budget:.1%}")
        .replace("@@ORDERS@@", f"{a['orders']:,}")
        .replace("@@FILLS@@", f"{a['fills']:,}")
        .replace("@@RETURN_UNITS@@", return_unit_section())
        .replace("@@COMMON_RISK@@", common_risk_section())
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not all(
        (P / name).exists()
        for name in [
            "audit.json",
            "tests.json",
            "return_units_followup/audit.json",
            "common_risk_repair/audit.json",
        ]
    ):
        return report
    report = re.sub(
        r"\n### 6\.5 输入输出校准[\s\S]*?(?=\n## 7\.)", "\n", report, count=1
    )
    report = report.replace(
        "## 7. 从分数到持仓与真实成交", section() + "## 7. 从分数到持仓与真实成交", 1
    )
    line = "| 最新输入输出与持仓研究 | v37：原 138 组 + 42 组量纲对照 + 37 组共同风险修复，累计 217 组；追加由诊断触发，未自动替换默认框架；第 6.5 节 |\n"
    report = re.sub(r"\| 最新输入输出与持仓研究 \|[^\n]*\n", "", report)
    report = report.replace("| 留出边界 |", line + "| 留出边界 |", 1)
    report = re.sub(
        r"当前通过 \d+ 项测试。",
        f"当前通过 {load(P/'tests.json')['tests']} 项测试。",
        report,
    )
    report = re.sub(r"\n{3,}", "\n\n", report)
    reserved = ROOT / "data/processed/a_share_reserved_evaluation_v38"
    if (reserved / "audit.json").exists() and (reserved / "tests.json").exists():
        from publish_reserved_period_v38 import enrich_report as enrich_reserved

        report = enrich_reserved(report)
    return report


def publish(font=None):
    if legacy_publish_blocked(ROOT):
        return
    a = load(P / "audit.json")
    t = load(P / "tests.json")
    if (
        a["holdout_accessed"]
        or a["static_replays"] != 100
        or a["continuous_replays"] != 38
        or any(t[k] for k in ["failures", "errors", "skipped"])
    ):
        raise ValueError("Incomplete advanced study audit")
    checked_file(P / "registered_plan.json", a["registered_plan_sha256"])
    checked_file(
        ROOT / "scripts/analyze_advanced_pipeline_v37.py", a["analysis_source_sha256"]
    )
    for name, sha in a["files"].items():
        checked_file(P / name, sha)
    for name, sha in t["test_sources"].items():
        checked_file(ROOT / name, sha)
    units = load(P / "return_units_followup/audit.json")
    if units["static_replays"] != 30 or units["continuous_replays"] != 12:
        raise ValueError("Incomplete return-unit follow-up")
    checked_file(ROOT / "scripts/analyze_return_units_v37.py", units["source_sha256"])
    checked_file(P / "return_units_followup/registered_plan.json", units["plan_sha256"])
    for name, sha in units["files"].items():
        checked_file(P / "return_units_followup" / name, sha)
    repair = load(P / "common_risk_repair/audit.json")
    if (
        repair["static_replays"] != 30
        or repair["continuous_replays"] != 7
        or repair["holdout_accessed"]
    ):
        raise ValueError("Incomplete common-risk repair")
    checked_file(ROOT / "scripts/analyze_common_risk_v37.py", repair["source_sha256"])
    checked_file(P / "common_risk_repair/registered_plan.json", repair["plan_sha256"])
    risk_notes = load(P / "risk_forecast_calibration_notes.json")
    checked_file(P / "risk_forecast_calibration.csv", risk_notes["file_sha256"])
    checked_file(
        ROOT / "scripts/diagnose_risk_forecasts_v37.py", risk_notes["source_sha256"]
    )
    for name, sha in repair["files"].items():
        checked_file(P / "common_risk_repair" / name, sha)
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
    m["advanced_pipeline_study"] = dict(
        protocol="config/advanced_pipeline_v37.yaml",
        entry="scripts/research_advanced_platform_v37.py",
        evidence=str(P.relative_to(ROOT)),
        candidate_automatically_promoted=False,
        holdout_approved=False,
    )
    current.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    write_json(
        P / "release.json",
        dict(
            holdout_accessed=False,
            candidate_automatically_promoted=False,
            report_sha256=digest(report),
            audit_sha256=digest(P / "audit.json"),
            return_units_audit_sha256=digest(P / "return_units_followup/audit.json"),
            common_risk_audit_sha256=digest(P / "common_risk_repair/audit.json"),
            accounts=217,
            tests=t["tests"],
            figures={str(f.relative_to(ROOT)): digest(f) for f in FIG.glob("*.png")},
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
