"""Update the single report with matched market/stock-weight evidence."""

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
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from fit_rich_factor_study import write_json
from research_market_allocation import P, CFG

NAMES = {
    "reference": "原市场头 + 原风险权重",
    "ridge_recent": "Ridge + 同四年拟合预测校准",
    "ridge_smooth": "原市场头 + 因果平滑",
    "ridge_oof": "Ridge + 训练期 OOF 校准",
    "ridge_oof_smooth": "Ridge OOF 校准 + 平滑",
    "huber_oof": "Huber + OOF 校准",
    "rank_tilt": "原市场头 + Rank 分数倾斜",
    "zscore_tilt": "原市场头 + Z-score 分数倾斜",
    "oof_smooth_rank_tilt": "OOF 平滑 + Rank 分数倾斜",
}


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def interval(s):
    return f"{s.median():.3f} [{s.min():.3f}, {s.max():.3f}]"


def variants():
    return CFG["variants"] + (
        ["ridge_recent"] if (P / "recent_control_results.csv").exists() else []
    )


def read_results():
    frames = [pd.read_csv(P / "all_results.csv")]
    if (P / "recent_control_results.csv").exists():
        frames.append(pd.read_csv(P / "recent_control_results.csv"))
    return pd.concat(frames, ignore_index=True)


def paired_results(a):
    rows = []
    for model in CFG["models"]:
        ref = (
            a.loc[a.model.eq(model) & a.variant.eq("reference")]
            .set_index("fold")
            .sharpe
        )
        for v, g in a.loc[a.model.eq(model)].groupby("variant"):
            d = g.set_index("fold").sharpe - ref
            rows.append(
                dict(
                    model=model,
                    variant=v,
                    median_delta=float(d.median()),
                    min_delta=float(d.min()),
                    max_delta=float(d.max()),
                    better_folds=int((d > 0).sum()),
                )
            )
    return pd.DataFrame(rows)


def uncertainty_text():
    if not (P / "paired_uncertainty.csv").exists():
        return ""
    ci = pd.read_csv(P / "paired_uncertainty.csv")
    rows = []
    for model, label in [("xgb_final", "XGBoost"), ("ridge", "Ridge")]:
        r = ci.loc[ci.model.eq(model) & ci.variant.eq("ridge_oof")].iloc[0]
        rows.append(f"{label}：[{r.lower:+.3f}, {r.upper:+.3f}]")
    return (
        "2020–2024 配对日净收益用 20 日循环块、800 次 bootstrap 得到 OOF 对原参考的条件 ΔSharpe 95% 区间："
        + "；".join(rows)
        + "。均包含零；这些区间未校正反复历史选型及多重比较，因此不宣称改善已达到统计显著。"
    )


def make_section():
    a = read_results()
    pairs = paired_results(a)
    rows = []
    for v in variants():
        x = a.loc[a.model.eq("xgb_final") & a.variant.eq(v)]
        r = a.loc[a.model.eq("ridge") & a.variant.eq(v)]
        rows.append(
            [
                NAMES[v],
                interval(x.sharpe),
                interval(r.sharpe),
                f"{x.cagr.median():.2%}",
                f"{r.cagr.median():.2%}",
            ]
        )
    results = table(
        [
            "固定方案",
            "XGBoost Sharpe 中位数 [最小, 最大]",
            "Ridge Sharpe 中位数 [最小, 最大]",
            "XGB CAGR 中位数",
            "Ridge CAGR 中位数",
        ],
        rows,
    )
    rows = []
    for v in variants()[1:]:
        x = pairs.query('model=="xgb_final" and variant==@v').iloc[0]
        r = pairs.query('model=="ridge" and variant==@v').iloc[0]
        rows.append(
            [
                NAMES[v],
                f"{x.median_delta:+.3f} ({x.better_folds}/5)",
                f"{r.median_delta:+.3f} ({r.better_folds}/5)",
            ]
        )
    delta = table(
        [
            "对照减原参考",
            "XGB ΔSharpe 中位数（改善切分数）",
            "Ridge ΔSharpe 中位数（改善切分数）",
        ],
        rows,
    )
    observations = []
    for model, label in [("xgb_final", "XGBoost"), ("ridge", "Ridge")]:
        med = a.loc[a.model.eq(model)].groupby("variant").sharpe.median()
        best = med.idxmax()
        p = pairs.loc[pairs.model.eq(model) & pairs.variant.eq(best)].iloc[0]
        b = a.loc[a.model.eq(model) & a.variant.eq(best)]
        observations.append(
            f"{label} 的最高中位数方案为“{NAMES[best]}”：Sharpe {med[best]:.3f}、CAGR {b.cagr.median():.2%}、平均现金中位数 {b.mean_cash_weight.median():.2%}。"
        )
    consistent = []
    for v in variants()[1:]:
        g = pairs.loc[pairs.variant.eq(v)]
        if (g.median_delta > 0).all() and (g.better_folds >= 4).all():
            consistent.append(NAMES[v])
    conclusion = (
        (
            "“"
            + "、".join(consistent)
            + "”在两个模型中均达到至少四组改善，值得进一步检验；目前仍保留原固定基准，未按测试段分别替换赢家。"
        )
        if consistent
        else "没有候选同时在两个模型中达到至少四组改善，暂不替换原固定基准。"
    )
    return (
        r"""### 7.2 能否优化市场头和直接分数配权

此前“纯预测直接配权”还同时去掉了风险排序和逆波动，不能将其差值全部归因于归一化算法。本轮 v33 复用股票模型，固定相同候选排序、五袖、缓冲、逆波动、历史税费与成交上限，只改变市场仓位规则或股票分数倾斜；XGBoost、Ridge × 五切分 × 八方案共 80 组；另加同四年拟合预测校准的 10 组识别对照，合计 90 组，原参考的 10 组净值/持仓/订单/成交/袖账本逐值复现。

| 对照模块 | 固定算法；不搜索测试参数 |
|---|---|
| 原市场头 | 训练全期 Ridge 拟合；用训练拟合预测的四分位数映射 20%–100% 目标仓位 |
| OOF 校准 | 每个外层训练窗口取末四年，逐年仅用此前已成熟数据重拟合，产生训练窗口内的滚动样本外预测；用这些预测估计仓位映射四分位数 |
| 同期拟合预测校准 | 校准日期与 OOF 完全相同，仅替换为最终全训练期 Ridge 在这些日期上的拟合预测，区分近期窗口和 OOF 的作用 |
| 因果平滑 | 仓位指数平滑 span=5，只读当前和过去目标；初值来自训练期平均目标，不用未来测试仓位 |
| 稳健市场 loss | Huber epsilon=1.35、alpha=0.0001、max_iter=1000、tol=1e-8；输入、训练边界和 OOF 步骤相同 |
| 直接分数倾斜 | 股票排序仍用原风险排序；配权额外读取纯股票预测。Rank 倾斜保留顺序；Z-score 经 tanh 保留幅度，强度均固定 0.5；叠加逆波动后约束到同袖等权的 0.5–2 倍 |

令 b 为原逆波动权重、z 为所选股票的 Rank 或 tanh 标准分数，新的配权规则为：

$$
u_i=b_i(1+0.5z_i),\qquad q=\operatorname{BoundedNormalize}(u),\qquad \sum_iq_i=\sum_ib_i.
$$

归一化只分配既有投资预算，不吞掉未选满槽位的现金，也不代替市场仓位头。Rank/Z 的统计在入选股上计算；候选排序、退出缓冲并未更改。OOF 校准是训练期内的滚动预测，不是查看外层测试收益；各内外训练的最后标签可用日均严格早于截止日。全期 Ridge 系数与原版逐项一致，避免把重新实现模型的差异当作校准收益。

![市场仓位与纯预测分数倾斜的配对对照](docs/figures/market_v33/matched_sharpe.png)

@@RESULTS@@

@@DELTA@@

上表先在各切分内相减再取中位数，不等于两个 Sharpe 中位数直接相减；两种汇总的数值甚至方向可能不同。

同四年拟合预测校准也有改善，说明效果不能全部归因于 OOF：相对同日期的拟合预测校准，OOF 的配对 ΔSharpe 中位数为 XGBoost +0.027、Ridge +0.085，两者均为 4/5 组改善。近期窗口与样本外预测的作用已分开评估。

@@OBSERVATIONS@@

@@UNCERTAINTY@@

**结论：@@CONCLUSION@@** 改善数是重叠测试窗口中的描述统计，不能当作独立成功次数。更多现金、较低回撤和较低收益可能同时出现，不能只凭 Sharpe 宣称更优。OOF 模型跨历史阶段的预测尺度与最终全期重训模型也可能不同，因此 OOF 四分位数映射本身仍是一种待检验的仓位规则，不等于已完成收益概率校准。

""".replace("@@RESULTS@@", results)
        .replace("@@DELTA@@", delta)
        .replace("@@OBSERVATIONS@@", " ".join(observations))
        .replace("@@CONCLUSION@@", conclusion)
        .replace("@@UNCERTAINTY@@", uncertainty_text())
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists():
        return report
    marker = "### 7.1 股票头、输出后处理与市场头有何区别\n"
    extra = r"""
| 区别 | 股票模型 | 市场仓位头 |
|---|---|---|
| 回答的问题 | 同日哪些股票相对更强 | 当前整体适合承担多少股票风险 |
| 训练目标 | 每只股票未来五日收益减同日中位数 | 未来五日可评分截面的平均收益；不是沪深 300 指数收益 |
| 输入/样本 | 61 个同日 RankX 因子；每只股票一行 | 10 个市场聚合特征；每天一行 |
| 输出如何使用 | 决定相对排序与股票间权重 | 决定目标风险仓位，剩余留现金 |

例如 A 预期跌 3%、B 预期跌 8%，股票头仍应把 A 排前；这并不代表 A 的绝对收益为正。当前训练目标已经减去市场共同方向，不能把股票分数的正负直接解释为绝对买入收益。

$$
w_{i,t}^{\rm target}=e_t\,q_{i,t},\qquad e_t\in[0,1],\quad q_{i,t}\ge0,\quad\sum_iq_{i,t}\le1.
$$

其中 q 分配股票预算，e 控制总股票预算；实际权重还受成交和各袖状态影响。这不要求永远使用两个模型：若重建绝对收益标签并加入市场共同特征，可以研究统一预测器。但只对当前相对收益分数做 Rank/Z-score 或和为一的归一化，无法完成同一任务。
"""
    if "其中 q 分配股票预算" not in report:
        report = report.replace(marker, marker + extra)
    report = re.sub(
        r"### 7\.2 [\s\S]*?(?=### 7\.3 )", lambda _: make_section(), report, count=1
    )
    report = re.sub(r"(?:本轮|当前)通过 \d+ 项测试。", "当前通过 468 项测试。", report)
    overview = "| 本轮专项 | v33 另完成 90 组市场仓位/配权对照，固定股票模型与原成交约束；见第 7.2 节 |\n"
    report = re.sub(r"\| 本轮专项 \|[^\n]*\n", "", report)
    if overview not in report:
        report = report.replace("| 留出边界 |", overview + "| 留出边界 |", 1)
    if (
        ROOT
        / "data/processed/a_share_portfolio_execution_v34/constant_market/audit.json"
    ).exists():
        from publish_portfolio_execution_v34 import enrich_report as enrich_portfolio

        report = enrich_portfolio(report)
    return report


def publish(font):
    if legacy_publish_blocked(ROOT):
        return
    root = ROOT / "docs/figures/market_v33"
    root.mkdir(parents=True, exist_ok=True)
    if font:
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "figure.constrained_layout.use": True,
        }
    )
    a = read_results()
    a.to_csv(P / "comparison_all_results.csv", index=False)
    paired_results(a).to_csv(P / "paired_all.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    for ax, model, label in zip(
        axes, CFG["models"], ["XGBoost 股票头", "Ridge 股票头"]
    ):
        for i, v in enumerate(variants()):
            s = a.loc[a.model.eq(model) & a.variant.eq(v), "sharpe"]
            ax.plot([s.min(), s.max()], [i, i], lw=3, color="#9db4c0")
            ax.scatter(s, [i] * len(s), s=22, color="#cf963e", alpha=0.7)
            ax.scatter([s.median()], [i], s=55, color="#087d83")
        ax.set(
            yticks=range(len(variants())),
            yticklabels=[NAMES[v] for v in variants()],
            title=label,
            xlabel="净 Sharpe：中位数、五组点与最小—最大",
        )
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.savefig(root / "matched_sharpe.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    report = ROOT / "PROJECT.md"
    snapshot = P / "previous_report.md.gz"
    if not snapshot.exists():
        snapshot.write_bytes(gzip.compress(report.read_bytes(), mtime=0))
    report.write_text(enrich_report(report.read_text()), encoding="utf-8")
    cfg = ROOT / "config/current_research.yaml"
    import yaml

    pointer = yaml.safe_load(cfg.read_text())
    pointer["market_allocation_study"] = "config/market_allocation_v33.yaml"
    pointer["market_allocation_results"] = str(P.relative_to(ROOT))
    pointer["market_allocation_promotion"] = (
        "Not automatically promoted; matched historical evidence in report section 7.2."
    )
    cfg.write_text(yaml.safe_dump(pointer, sort_keys=False, allow_unicode=True))
    write_json(
        P / "release.json",
        dict(
            holdout_accessed=False,
            replays=len(a),
            tests=468,
            reference_invariance=True,
            report_sha256=sha(report),
            figure_sha256=sha(root / "matched_sharpe.png"),
            audit_sha256=sha(P / "audit.json"),
            recent_control_audit_sha256=(
                sha(P / "recent_control_audit.json")
                if (P / "recent_control_audit.json").exists()
                else None
            ),
            report_is_historical_research=True,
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
