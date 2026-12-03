"""One concise, reproducible report from the fixed five-fold research protocol."""

import argparse
from collections import Counter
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
from fit_final_multifold import CFG, P
from fit_rich_factor_study import write_json
from evaluate_close5d_framework import run as benchmark_run

FIG = ROOT / "docs/figures/final_v32"
LABELS = {
    "direction_equal": "方向等权",
    "ic_weight": "IC 加权",
    "ols": "OLS",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "elasticnet": "ElasticNet",
    "rf": "RF",
    "extratrees": "ExtraTrees",
    "xgb_ref": "XGB λ20",
    "xgb_final": "XGB λ100（固定参考）",
    "xgb_zscore": "XGB Z-score",
    "xgb_1d": "XGB 1d",
}
VARIANTS = {
    "framework": "固定框架",
    "no_market": "风险排序/配权，无市场头",
    "constant_market": "风险排序/配权，固定市场仓位",
    "pure_equal": "纯预测排序，等权，无市场头",
    "positive_raw": "纯预测正值归一，无市场头",
    "softmax_raw": "纯预测 Softmax，无市场头",
    "pure_equal_market": "纯预测排序，等权，有市场头",
    "positive_raw_market": "纯预测正值归一，有市场头",
}


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def interval(series, percent=False):
    s = pd.Series(series)
    f = (lambda v: f"{100*v:.2f}%") if percent else (lambda v: f"{v:.3f}")
    return f"{f(s.median())} [{f(s.min())}, {f(s.max())}]"


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_flow():
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set(xlim=(-0.02, 1.02), ylim=(0, 1))
    ax.axis("off")
    positions = {
        "raw": (0.10, 0.85),
        "clean": (0.36, 0.85),
        "x": (0.62, 0.85),
        "stock": (0.88, 0.85),
        "y": (0.36, 0.53),
        "train": (0.62, 0.53),
        "market": (0.88, 0.53),
        "nav": (0.10, 0.13),
        "exec": (0.36, 0.13),
        "hold": (0.70, 0.13),
    }
    texts = {
        "raw": "① 免费公开行情\n日线 + 五分钟线",
        "clean": "② 证券键与质量检查\n同尺度除权除息",
        "x": "③ 当日因子\n填补 → RankX",
        "stock": "⑤ 股票头\n输出相对收益分数",
        "y": "未来成交窗口 → Y\n仅供监督/评价",
        "train": "④ 成熟标签 + purge\n只在训练期拟合",
        "market": "可选市场头\n训练期单独拟合",
        "hold": "⑥ 排序/配权/总仓位\n五袖 + 缓冲 + 风险控制",
        "exec": "⑦ 次日尾盘模拟成交\n状态/现金/数量/税费",
        "nav": "⑧ 实际股票 + 现金\n每日净值与风险评估",
    }
    for key, (x, y) in positions.items():
        w = 0.23 if key == "hold" else 0.195
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - 0.075),
                w,
                0.15,
                boxstyle="round,pad=.012",
                fc="#edf5f5" if key not in {"y", "train", "market"} else "#fff3e4",
                ec="#8ba2b2",
            )
        )
        ax.text(x, y, texts[key], ha="center", va="center", fontsize=10)
    for a, b in [
        ("raw", "clean"),
        ("clean", "x"),
        ("x", "stock"),
        ("clean", "y"),
        ("y", "train"),
        ("train", "stock"),
        ("x", "market"),
        ("x", "train"),
        ("market", "hold"),
        ("hold", "exec"),
        ("exec", "nav"),
    ]:
        x, y = positions[a]
        u, v = positions[b]
        dx, dy = u - x, v - y
        scale = 0.11 / max(abs(dx), abs(dy))
        ax.annotate(
            "",
            xy=(u - dx * scale, v - dy * scale),
            xytext=(x + dx * scale, y + dy * scale),
            arrowprops=dict(
                arrowstyle="->", lw=1.5, color="#526b80", connectionstyle="arc3,rad=0"
            ),
        )
    ax.plot([0.88, 0.99, 0.99, 0.83], [0.76, 0.76, 0.13, 0.13], color="#526b80", lw=1.5)
    ax.annotate(
        "",
        xy=(0.825, 0.13),
        xytext=(0.88, 0.13),
        arrowprops=dict(arrowstyle="->", lw=1.5, color="#526b80"),
    )
    ax.text(
        0.5,
        0.98,
        "训练使用历史已成熟 Y；预测与下单不读取未来 Y",
        ha="center",
        fontsize=13,
        color="#16465d",
    )
    save(fig, "protocol")


def plots(results):
    draw_flow()
    a = results.loc[results.variant.eq("framework")]
    fig, ax = plt.subplots(figsize=(10, 6))
    order = list(CFG["methods"])
    for j, m in enumerate(order):
        s = a.loc[a.model.eq(m), "sharpe"]
        ax.plot([s.min(), s.max()], [j, j], color="#7c9aab", lw=3)
        ax.scatter(s, [j] * len(s), s=22, color="#d29140", alpha=0.7)
        ax.scatter([s.median()], [j], s=60, color="#087d83", zorder=3)
    ax.set(
        yticks=range(len(order)),
        yticklabels=[LABELS[n] for n in order],
        xlabel="净 Sharpe；青色为中位数，橙色为各切分，线为最小—最大",
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    save(fig, "models")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    pivot = a.pivot(index="fold", columns="model", values="sharpe")
    for ax, control, title in zip(
        axes,
        ["xgb_zscore", "xgb_1d"],
        ["X：RankX 对比截面 Z-score（±3）", "Y：五日对比一日；持仓规则固定"],
    ):
        ax.plot(
            pivot.index,
            pivot.xgb_final,
            "o-",
            label="RankX / 5d 固定参考",
            color="#087d83",
        )
        ax.plot(
            pivot.index, pivot[control], "s--", label=LABELS[control], color="#c78431"
        )
        ax.set(
            title=title, xlabel="测试开始年份", ylabel="净 Sharpe", xticks=pivot.index
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    save(fig, "xy_controls")
    b = results.loc[results.model.eq("xgb_final")]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for j, v in enumerate(CFG["portfolio_variants"]):
        s = b.loc[b.variant.eq(v), "sharpe"]
        ax.plot([s.min(), s.max()], [j, j], lw=3, color="#9fb1be")
        ax.scatter(s, [j] * len(s), s=18, color="#c78431")
        ax.scatter([s.median()], [j], s=55, color="#087d83")
    ax.set(
        yticks=range(8),
        yticklabels=[VARIANTS[v] for v in CFG["portfolio_variants"]],
        xlabel="净 Sharpe：五组中位数与最小—最大",
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    save(fig, "market_weights")
    p = P / "factor_diagnostics"
    g = pd.read_csv(p / "ic_bucket_folds.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    for ax, kind, title in zip(
        axes,
        ["signed_ic", "abs_ic_aligned"],
        ["按训练期有符号 IC 分成十组", "固定训练方向，再按 |IC| 分十组"],
    ):
        d = (
            g.loc[g.kind.eq(kind)]
            .groupby("bucket")
            .top200_forward_excess.agg(["median", "min", "max"])
        )
        x = d.index.to_numpy()
        ax.plot(x, 10000 * d["median"], "o-", color="#087d83")
        ax.fill_between(
            x, 10000 * d["min"], 10000 * d["max"], alpha=0.15, color="#087d83"
        )
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(
            title=title,
            xlabel="训练期因子组：低 → 高",
            ylabel="组内平均分 Top200 的未来五日超额标签（bp）",
            xticks=x,
        )
        ax.grid(alpha=0.15)
    save(fig, "factor_ic_groups")
    dec = pd.read_csv(p / "stock_decile_folds.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, (name, g) in zip(axes.flat, dec.groupby("factor", sort=False)):
        d = g.groupby("decile").forward_excess.agg(["median", "min", "max"])
        ax.plot(d.index, 10000 * d["median"], "o-", color="#087d83")
        ax.fill_between(d.index, 10000 * d["min"], 10000 * d["max"], alpha=0.15)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set(
            title=name,
            xlabel="按训练方向排列的股票十分位",
            ylabel="未来五日超额标签（bp）",
            xticks=[1, 5, 10],
        )
        ax.grid(alpha=0.15)
    save(fig, "stock_factor_deciles")
    library = ROOT / "data/processed/a_share_factor_library_v29"
    c = np.load(library / "training_rankx_correlations.npz")
    names = json.loads((P / "inputs/manifest.json").read_text())["factor_columns"]
    catalog = json.loads((library / "catalog.json").read_text())
    fam = {r["name"]: r["family"] for r in catalog["computed"]}
    order = sorted(names, key=lambda n: (fam[n], n))
    indices = [list(c["names"]).index(n) for n in order]
    corr = c["correlation"][np.ix_(indices, indices)]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    centers = []
    labels = []
    last = 0
    for family, count in Counter(fam[n] for n in order).items():
        centers.append(last + (count - 1) / 2)
        labels.append(family)
        last += count
        ax.axhline(last - 0.5, color="white", lw=0.6)
        ax.axvline(last - 0.5, color="white", lw=0.6)
    ax.set(
        xticks=centers,
        xticklabels=labels,
        yticks=centers,
        yticklabels=labels,
        title="61 因子 RankX 相关性（仅 2010–2019 训练样本）",
    )
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
    fig.colorbar(im, ax=ax, shrink=0.7)
    save(fig, "factor_correlations")
    walk = pd.read_parquet(P / "walkforward/runs/nav_curves.parquet")
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    for name, g in walk.groupby("strategy", sort=False):
        v = g.nav / 1e8
        label = {
            "walk_framework": "完整框架",
            "walk_no_market": "去掉市场头",
            "walk_positive_raw": "预测正值直接配权",
        }[name]
        axes[0].plot(g.trade_date, v, label=label)
        axes[1].plot(g.trade_date, 100 * (v / v.cummax() - 1), label=label)
    axes[0].set(
        ylabel="净值（初始 1）", title="逐年重训、连续账户：不在年初重置现金和持仓"
    )
    axes[1].set(ylabel="回撤（%）", xlabel="研究期")
    axes[0].legend()
    [ax.grid(alpha=0.2) for ax in axes]
    save(fig, "walkforward")
    cov = pd.read_csv(p / "label_coverage.csv")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for h in [1, 5]:
        ax.plot(
            cov.year, 100 * cov[f"finite_{h}d"] / cov.eligible_rows, "o-", label=f"{h}d"
        )
    ax.set(
        ylabel="可计算标签占比（%）",
        xlabel="信号年份",
        title="标签覆盖率；末年包含封存边界导致的右端截尾",
    )
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, "label_coverage")


def publish(font=None):
    if legacy_publish_blocked(ROOT):
        return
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
    meta = json.loads((P / "inputs/manifest.json").read_text())
    audit = json.loads((P / "analysis.json").read_text())
    b = a.loc[a.variant.eq("framework")]
    main = b.loc[b.model.eq("xgb_final")].sort_values("fold")
    contrasts = pd.read_csv(P / "paired_contrasts.csv")
    ic = pd.read_csv(P / "factor_return_ic_folds.csv")
    benchmark_run(
        ROOT / "data/processed/a_share_framework_benchmarks_v1/daily.parquet",
        [P / f"fold_{y}/backtest/runs" for y in CFG["folds"]]
        + [P / "walkforward/runs"],
        P / "benchmark_comparison.csv",
    )
    plots(a)
    rows = []
    for n in CFG["methods"]:
        g = b.loc[b.model.eq(n)]
        r = ic.loc[ic.model.eq(n)]
        rows.append(
            [
                LABELS[n],
                interval(g.sharpe),
                interval(g.cagr, True),
                interval(g.calmar),
                f"{r.mean_ic.median():.4f}",
            ]
        )
    models = table(
        [
            "方法（同一持仓/成交规则）",
            "净 Sharpe 中位数 [最小, 最大]",
            "CAGR 中位数 [最小, 最大]",
            "Calmar 中位数 [最小, 最大]",
            "排序分数 RankIC 中位数",
        ],
        rows,
    )
    folds = table(
        [
            "训练截止年末",
            "测试区间",
            "训练行数",
            "净 Sharpe",
            "CAGR",
            "最大回撤",
            "Calmar",
        ],
        [
            [
                int(r.fold) - 1,
                f"{int(r.fold)}–2024",
                f"{meta['folds'][str(int(r.fold))]['training_rows']:,}",
                f"{r.sharpe:.3f}",
                f"{r.cagr:.2%}",
                f"{r.max_drawdown:.2%}",
                f"{r.calmar:.3f}",
            ]
            for r in main.itertuples()
        ],
    )
    variants = table(
        [
            "股票排序 / 配权 / 市场仓位",
            "净 Sharpe 中位数 [最小, 最大]",
            "CAGR 中位数",
            "回撤中位数",
            "年双边换手中位数",
        ],
        [
            [
                VARIANTS[v],
                interval(a.loc[a.model.eq("xgb_final") & a.variant.eq(v), "sharpe"]),
                f"{a.loc[a.model.eq('xgb_final')&a.variant.eq(v),'cagr'].median():.2%}",
                f"{a.loc[a.model.eq('xgb_final')&a.variant.eq(v),'max_drawdown'].median():.2%}",
                f"{a.loc[a.model.eq('xgb_final')&a.variant.eq(v),'annual_gross_turnover'].median():.2f} 倍",
            ]
            for v in CFG["portfolio_variants"]
        ],
    )
    w = pd.read_csv(P / "walkforward/runs/summary.csv")
    wy = pd.read_csv(P / "walkforward/calendar_year_results.csv").query(
        'strategy=="walk_framework"'
    )
    walk = table(
        ["连续账户方案", "净 Sharpe", "CAGR", "最大回撤", "Calmar", "年双边换手"],
        [
            [
                {
                    "walk_framework": "完整框架",
                    "walk_no_market": "去掉市场头",
                    "walk_positive_raw": "预测正值直接配权",
                }[r.strategy],
                f"{r.sharpe:.3f}",
                f"{r.cagr:.2%}",
                f"{r.max_drawdown:.2%}",
                f"{r.calmar:.3f}",
                f"{r.annual_gross_turnover:.2f} 倍",
            ]
            for r in w.itertuples()
        ],
    )
    annual = table(
        ["年份", "全年净收益", "年内 Sharpe", "年内最大回撤", "平均现金"],
        [
            [
                r.year,
                f"{r.total_return:.2%}",
                f"{r.sharpe:.3f}",
                f"{r.max_drawdown:.2%}",
                f"{r.mean_cash_weight:.2%}",
            ]
            for r in wy.itertuples()
        ],
    )
    prior = pd.read_csv(
        ROOT / "data/processed/a_share_rich_factor_study_v30/comparison.csv"
    )
    hist = []
    for pool, caption in [
        ("base", "61（原始池）"),
        ("full", "261（全量）"),
        ("pruned", "220（训练期 X 筛选）"),
    ]:
        hist.append(
            [
                caption,
                *[
                    f"{prior.loc[prior.model.eq(f'{pool}_{n}')&prior.variant.eq('reference'),'sharpe'].iloc[0]:.3f}"
                    for n in ["ridge", "rf", "xgboost"]
                ],
            ]
        )
    history = table(
        [
            "历史因子池对照；非本轮五组统计",
            "Ridge Sharpe",
            "RF Sharpe",
            "XGBoost Sharpe",
        ],
        hist,
    )
    xp = []
    for name in ["xgb_zscore", "xgb_1d", "xgb_ref"]:
        r = contrasts.query('model==@name and variant=="framework"').iloc[0]
        xp.append(
            [
                LABELS[name],
                f"{r.median_delta_sharpe:+.3f}",
                f"[{r.min_delta:+.3f}, {r.max_delta:+.3f}]",
                f"{r.better_folds}/5",
            ]
        )
    xy = table(
        ["对照减固定参考", "配对 ΔSharpe 中位数", "最小—最大", "优于参考的切分数"], xp
    )
    ben = pd.read_csv(P / "benchmark_comparison.csv")
    ben = ben.loc[
        ben.period.eq("all") & ben.strategy.str.match(r"v32_\d+_xgb_final__framework$")
    ]
    bm = table(
        [
            "全收益指数基准",
            "相对财富年化收益中位数 [最小, 最大]",
            "信息比率中位数 [最小, 最大]",
        ],
        [
            [n, interval(g.relative_return, True), interval(g.information_ratio)]
            for n, g in ben.groupby("benchmark")
        ],
    )
    factor = json.loads(
        (ROOT / "data/processed/a_share_factor_library_v29/catalog.json").read_text()
    )
    families = {r["name"]: r["family"] for r in factor["computed"]}
    counts = Counter(families[n] for n in meta["factor_columns"])
    selected = dict(
        protocol=CFG["protocol"],
        factor_count=len(meta["factor_columns"]),
        factor_columns=meta["factor_columns"],
        families=dict(counts),
        selection="fixed before five-fold evaluation, not reselected by fold test returns",
    )
    (ROOT / "config/factor_catalog_v32.json").write_text(
        json.dumps(factor, ensure_ascii=False, indent=2) + "\n"
    )
    (ROOT / "config/final_factor_columns_v32.yaml").write_text(
        yaml.safe_dump(selected, sort_keys=False, allow_unicode=True)
    )
    report = REPORT
    for key, value in dict(
        MODELS=models,
        FOLDS=folds,
        VARIANTS=variants,
        WALK=walk,
        ANNUAL=annual,
        HISTORY=history,
        XY=xy,
        BENCHMARK=bm,
        ORDERS=f"{audit['audited_orders']:,}",
        FILLS=f"{audit['audited_fills']:,}",
        MAIN_SHARPE=interval(main.sharpe),
        MAIN_CAGR=interval(main.cagr, True),
        MAIN_CALMAR=interval(main.calmar),
    ).items():
        report = report.replace("@@" + key + "@@", value)
    if (ROOT / "data/processed/a_share_market_allocation_v33/audit.json").exists():
        from publish_market_allocation import enrich_report

        report = enrich_report(report)
    if (
        ROOT
        / "data/processed/a_share_portfolio_execution_v34/constant_market/audit.json"
    ).exists():
        from publish_portfolio_execution_v34 import enrich_report as enrich_portfolio

        report = enrich_portfolio(report)
    assert "@@" not in report
    (ROOT / "PROJECT.md").write_text(report, encoding="utf-8")
    files = [
        ROOT / "PROJECT.md",
        ROOT / "config/final_factor_columns_v32.yaml",
        *FIG.glob("*.png"),
    ]
    write_json(
        P / "report_artifacts.json",
        dict(
            protocol=CFG["protocol"],
            holdout_accessed=False,
            artifacts={str(x.relative_to(ROOT)): sha(x) for x in files},
        ),
    )


REPORT = r"""# A 股截面选股：从公开行情到可交易组合

更新：2026-12-01。本文件是唯一研究报告；完整列名、逐笔账本和实验明细由代码与机器清单维护。

## 1. 总体概览

研究问题：用当日盘后可得的股票信息，预测次日起持有五个交易日的相对收益，在 1 亿元、只做多、有限成交量与历史交易成本下形成低换手组合。

**当前固定研究基准：61 个因子 → RankX → 五日相对收益 XGBoost → 风险排序与配权 → 五袖缓冲持仓 → 尾盘限量成交。** 另设可关闭的 Ridge 市场头控制总仓位。261 列是候选因子库，不是当前模型的输入列数。

| 本轮成果 | 核验结果 |
|---|---|
| 数据与因子 | 2010–2024 年底表 12,445,477 个证券日；当时可选截面 11,447,126 行；261 个候选、固定输入 61 个 |
| 时间切分 | 五组扩展训练、测试均结束于 2024；50 次参数模型拟合、5 次因子权重估计、95 组静态回放 |
| 固定基准净 Sharpe | @@MAIN_SHARPE@@；中位数 [最小, 最大] |
| 固定基准 CAGR / Calmar | @@MAIN_CAGR@@ / @@MAIN_CALMAR@@ |
| 连续逐年重训账户 | 净 Sharpe 1.507、CAGR 17.15%、最大回撤 9.66%；这是另一项明确标注的部署模拟 |
| 独立账本检查 | 95 组共 @@ORDERS@@ 笔订单、@@FILLS@@ 笔成交；另检查 3 组连续账户 |
| 留出边界 | 本轮未拟合、选型或评估 2025、2026 年收益 |

**结论：系统有可复核的历史效果，但不能宣称每个切分 Sharpe 都超过 1.5，也不能宣称 XGBoost 总是优于线性模型。** 多轮研究已反复使用 2010–2024；五组测试窗口重叠，以下中位数和极值是稳定性描述，不是五次独立验证。旧项目曾查看过部分历史留出结果，当前封存不能消除这一事实。

## 2. 整体流程与固定协议

![研究协议与交易时序](docs/figures/final_v32/protocol.png)

流程有两条信息流：训练使用历史已成熟标签；实盘只沿当日 X → 模型 → 目标持仓 → 次日成交推进。未来标签是否缺失，不得反向决定当日候选池。

| 固定项 | 最终采用的研究设置 |
|---|---|
| 研究范围 | 2010-01-04 至 2024-12-31；2006–2009 仅作预热/原档，不作本轮训练与回放 |
| 候选股票 | 历史时点的沪深北股票，含后来退出的证券；稳定 `security_id` 串联改码历史 |
| 状态筛选 | 按当时已知信息排除 ST/*ST、已知退市限制、停牌及上市不足 30 个自然日的买入候选 |
| 信号 | t 收盘后计算因子；可得日期为下一开市日；当日截面统计不使用未来样本 |
| 主标签 | t+1 的 14:50–14:55 成交 VWAP 买入，t+6 同窗口退出；保守记 t+7 可用于训练 |
| 训练 | 每个切分只用截止前已成熟标签；超参固定，不按各组测试结果搜索 |
| 资金 | 初始 1 亿元；不做空、不融资；允许现金与部分成交 |
| 执行 | t+1 不晚于 14:45 的参考价，14:49 提交，14:50–14:55 回放成交 |
| 指标 | 扣税费和模拟滑点后的日净 Sharpe、CAGR、Calmar；附回撤、换手、现金与成交率 |

### 2.1 五组切分与 purge

@@FOLDS@@

训练资格由“标签何时可知”决定，不按固定行数机械截断：

$$
\mathcal{T}_c=\{(i,t):t<c,\;a^{(1)}_{i,t}<c,\;a^{(5)}_{i,t}<c,\;y^{(1)}_{i,t},y^{(5)}_{i,t}\text{ 均有效}\}.
$$

其中 c 是测试起点，a 是标签可用日。本轮为匹配 1d/5d 对照使用两者共同成熟样本；没有沿用旧实验的 10d 交集。五组均无训练/测试键交叉，最后一个五日标签可用日严格早于起点，边界排除 7 个信号交易日。1d 单独部署可只按自身成熟日 purge；本轮 1d 对照也用共同样本，属于更保守设置。

**结论：lag 已经写入标签端点，不再把 Y 二次平移。** 五组均从 1 亿元现金独立开始，起点不同会带来建仓差异；第 8 节另用连续账户检查这一点。

## 3. 数据：来源、整理与质量

### 3.1 如何收集两份数据

| 数据 | 免费公开来源与处理 | 用途 |
|---|---|---|
| 日频 OHLC、昨收、量额、换手、状态与估值 | BaoStock 为主；保留原始字段、来源、可得日、稳定证券键 | 计算因子与日终估值 |
| 早年分钟原档 | OpenFinMind 五分钟档案；不足部分用公开一分钟档、StockChina-Minute、微盛公开试用导出补档 | 2006–2009 预热和质量复核 |
| 2010 至 2026 年 8 月历史分钟 | neigezhu 一分钟公开档案为主；yuanbosz、suncong、通达信等公开源按缺失证券日补档 | 聚合为统一五分钟柱 |
| 近期逐笔及补档 | ModelScope 公开逐笔、CryUshio 五分钟、通达信和少量 BaoStock 分钟数据 | 原档延伸到 2026-11-25；本轮不读取其留出收益 |
| 公司状态 | 历史上市信息、日线状态、公开退市公告与生效日期 | 时点筛选和持有期间风险处置 |

下载先固定文件清单、大小和校验码，再限速请求、断点续传；限流后退避。按证券日选通过字段检查的主源，缺失时使用备用源补整个证券日，保留来源和差异标记。交易量统一为股、金额为元；允许日线与分钟总量小幅不一致，不因这种差异直接删样本。

一分钟及逐笔统一为北京时间、以窗口结束时刻标记的五分钟 OHLC；开盘竞价合入 09:35，收盘竞价合入 15:00。价格有效但零成交的柱可以保留为报价，不能当作成交 VWAP。本轮主标签只用 14:55 结束的单根柱，即 14:50–14:55；没有混用旧版最后十分钟 VWAP。

### 3.2 当前底表是否可靠

| 检查对象 | 当前研究口径 |
|---|---|
| 时间与规模 | 2010–2024，3,642 个有候选样本的交易日；原始底表 12,445,477 行、可选截面 11,447,126 行 |
| 输入矩阵 | 同日填补后的 61 列 RankX 无 NaN/±inf；对照 Z-score 也通过有限值检查 |
| 未填补候选库 | 261 列原始因子含合理的窗口/字段缺失，实测 ±inf 为 0；不以填补后的完整率冒充原始覆盖率 |
| 五分钟端点标签 | 全研究截面 1d 有效 11,361,229 行，5d 有效 11,298,247 行；无标签不等于不能预测 |
| 已知日线坏值 | sz.000018 的 2013-06-21 收盘 9.92 修订为 10.03，OHLC、复权、因子及标签已接入主链重算 |
| 量额单位错误 | 北交所不足一手的股数不能强取整为 100；仅在金额/价格能唯一确定整股数时恢复 |
| 交易条件 | 零成交报价不生成可成交端点；回测按正成交量、状态、锁板、现金与交易单位处理 |
| 可追溯性 | 原档、修订、分区、模型、分数及成交账本都有清单和 SHA-256 |

![各年标签覆盖率](docs/figures/final_v32/label_coverage.png)

**结论：保留缺失的原因与质量标记，不制造完整数据。** 标签缺失可能来自端点无成交、停牌、源缺档、复权段不连续或研究右边界；2024 年末不跨入封存期取收益。早年覆盖较弱与 2015 年停牌较多会改变可评分样本，报告不能用一个全历史覆盖率掩盖这种差异。

估值 PE/PB/PS/PCF 的时点处理沿用已接受的研究假设：供应商按当时可得财报生成历史值，行情因子从下一交易日起使用。但原档缺少逐值公告日及历史修订版本，**这是假设，不是已证明无泄露**。北交所相关字段缺失、财务比率代理也不等于完整财报；27 个待接入财报指标不计入已计算因子库。

## 4. 预处理：价格、X 与 Y

### 4.1 除权除息如何对齐日线和分钟线

以原始前一有效收盘 C 和当日除权除息昨收参考 P 生成链接。对证券同一有效段，取锚点 a：

$$
q_d=\frac{P_d}{C_{d-1}},\qquad S_d=-\sum_{u\le d}\log q_u,\qquad A_d^{(a)}=\exp(S_d-S_a),\qquad \widetilde p_d=A_d^{(a)}p_d.
$$

当日所有日线及分钟 OHLC 乘同一比例；原始股数与金额保持原单位。窗口 VWAP 先由原始金额除以股数，再乘当日比例；两个收益端点必须属于同一证券和复权段。滚动因子只取信号日已知历史，窗口内的共同锚点会在比值中消去，不把未来事件当作输入。

实际例子：茅台 2024-06-19 每股税前派现 30.876 元。前收 1,521.50，除息昨收参考为 1,490.62；将之前价格乘 0.9797042392。除息日收盘 1,501.00，对复权参考的收益为 +0.6964%，保留真实涨跌，不保留分红造成的机械跳空。

![茅台现金分红：原价、供应商前复权、研究复权](docs/figures/moutai_cash_dividend.png)

![茅台全年两次除息的累计影响](docs/figures/moutai_yearly_adjustment.png)

**结论：供应商前复权与本项目重建线通常近乎重合，因为两者都已处理除权除息，不应人为做出三条明显不同的线。** 该方法是昨收参考驱动的收益连续化代理；并非逐笔现金分红、配股与税款账本。例中真实“一股加回税前股息”收益为 +0.6820%，与代理的 +0.6964% 有差别。回测也保留这一建模限制。

### 4.2 X 的缺失填补与尺度

缺失先用同日可选截面的有限值中位数填补；该列全空则补 0。原始 ±inf 保留，当前原始库实测没有此类值。新上市、停牌复牌或窗口断点会重新预热，所以从 2010 开始仍可能有长窗口缺失。

主方案使用并列取平均名次的 RankX，对照使用同日总体标准差的 Z-score，常数列置零后截到 ±3：

$$
R_{i,t}=2\frac{\operatorname{rank}_{t}(x_{i,t})-1}{n_t-1}-1,\qquad Z_{i,t}=\operatorname{clip}\!\left(\frac{x_{i,t}-\mu_t}{\sigma_t},-3,3\right).
$$

截面只有一只时 RankX 为零。标准化参数均来自当前截面，不跨日、也不从测试期拟合总体统计。

### 4.3 标签与可执行时序

令 V 为正成交股数、M 为成交额，主标签的成交窗口价格与五日收益为：

$$
W_{i,d}=A_{i,d}\frac{M_{i,d}^{14:50\text{–}14:55}}{V_{i,d}^{14:50\text{–}14:55}},\qquad y^{(h)}_{i,t}=\frac{W_{i,t+1+h}}{W_{i,t+1}}-1,\qquad h\in\{1,5\}.
$$

例：周一盘后得到 X，周二尾盘买；1d 周三尾盘卖、周四保守记可用；5d 下周二尾盘卖、下周三可用。标签是成交成本前的预测目标，手续费和滑点在回测账本另扣，不在 Y 和账本重复扣除。

保留官方收盘、近似收盘、open1d/open5d、全天 VWAP 等标签以供后续研究；本轮统一以单根五分钟成交 VWAP 重建 1d/5d。`close1d` 近似收盘与 `official_close1d` 官方收盘是不同列，不能混称主标签。

### 4.4 RankX、Z-score 与预测期限的配对证据

![输入尺度及标签期限对照](docs/figures/final_v32/xy_controls.png)

@@XY@@

**结论：本轮 RankX/5d 在全部五组优于 Z-score/5d，也优于使用相同持仓规则的 RankX/1d。** 这是当前 61 因子 XGBoost 与固定组合规则下的结论，不能外推为所有模型或持仓期限的定律；1d 对照没有同时改成日频全量换仓。

## 5. 因子池：覆盖、冗余与排序能力

### 5.1 最终用了哪些信息

| 类别 | 固定输入数量 | 代表定义；C 为同尺度复权收盘、r 为单日收益 |
|---|---:|---|
| 动量 | 12 | 20/60/120 日收益；跳过近 21 日的中期动量；对数价格趋势斜率 |
| 风险 | 10 | 20/60 日样本波动、下行波动、历史最大回撤、OHLC 波动 |
| 流动性 | 10 | 量额均值、换手波动、量额突增、Amihud |
| 技术 | 8 | 均线偏离、RSI、MACD、布林位置 |
| 反转 | 6 | 单日、多日、隔夜及日内收益取负 |
| 市值规模 | 4 | 流通市值估算、流通股数及其对数、市值变化 |
| 价值 | 4 | 盈利、净资产、营收、现金净增加额相对市值 |
| 质量代理 | 4 | PB/PE、PS/PE、PS/PCF、PE/PCF；按各自分母条件计算 |
| 市场关系 | 3 | 超额动量、滚动市场 beta、回归残差波动 |

几个有代表性的公式如下；完整 61 列见机器配置，261 列逐项定义见 `config/factor_catalog_v32.json` 与构建代码（目录以实际机器清单为准）。

$$
\operatorname{Mom}_{20}=\frac{C_t}{C_{t-20}}-1,\quad \operatorname{Rev}_{5}=-\operatorname{Mom}_{5},\quad \operatorname{Vol}_{60}=\operatorname{Std}_{60}(r),\quad \operatorname{MAgap}_{20}=\frac{C_t}{\operatorname{Mean}_{20}(C)}-1.
$$

$$
\operatorname{Amihud}_{20}=10^8\operatorname{Mean}_{20}\!\left(\frac{|r|}{\text{成交额}}\right),\quad \operatorname{EP}=\frac1{PE},\quad \widehat{\operatorname{ROE}}=\frac{PB}{PE},\quad \widehat{\operatorname{FloatCap}}=C_{\rm raw}\frac{\text{成交股数}}{\text{换手比例}}.
$$

滚动窗口的连续性、正分母、换手有效域及基准对齐按因子定义检查；市值用原价，成交量额不复权。质量代理没有公告版本信息，不能包装成已独立重建的真实财报因子。

### 5.2 因子越多是否越好

@@HISTORY@@

这张表来自此前固定的 2020–2024 匹配研究，仅作因子池选择依据，不混入本轮五组统计。220 列只按训练期覆盖率和相关性筛选，未用测试 IC。全量 261 列仅让 3/9 种方法改善，220 列为 4/9；增加维度没有产生普遍收益。

![训练期因子相关性](docs/figures/final_v32/factor_correlations.png)

**结论：当前保持 61 列作为可复现基准，261 列作为按模型筛选的候选库。** 动量与反转、多个波动窗口及比率代理有明显冗余；去相关不保证提高收益。不能把 261 列库存量写成最终模型输入量，也没有声称本轮重新对所有因子池做了五组拟合。

### 5.3 训练期 IC 分组能否延续到测试收益

先逐日计算训练期因子与五日收益的 Spearman 相关，再对日期取平均。按该值把 61 个因子分为十组；各组在测试期对同日 RankX 等权打分，观察 Top200 的未来五日收益减当日可评分市场均值。另做按绝对 IC 分组、用训练期正负号对齐方向的版本。

![训练 IC 分组与测试期收益关系](docs/figures/final_v32/factor_ic_groups.png)

再将代表因子的股票按训练期固定方向分十分位，检查低分到高分的收益变化；并列因子值放在同组，不强拆同值股票。

![代表因子的股票十分位诊断](docs/figures/final_v32/stock_factor_deciles.png)

**结论：有符号 IC 从低到高大体对应更好的测试排序；方向对齐后，弱组到中强组改善，但最强组不严格优于所有中间组。** 高 IC 因子之间的冗余、方向稳定性和风险暴露仍需同时考虑。图示为五组中位数及极值带，是成本前、相互重叠的五日标签均值，不是可交易净值，不能逐日复利。

## 6. 模型与 loss

### 6.1 用什么目标拟合

股票头预测同日相对收益，减去该训练截面已成熟收益的中位数；不使用全研究期收益中位数。每天总样本权重相同，避免后期上市股票多而自动占更大权重：

$$
\widetilde y_{i,t}=y_{i,t}-\operatorname{median}_{j\in\mathcal T_t}(y_{j,t}),\qquad \omega_{i,t}=\frac{N}{D n_t},\qquad L=\frac1N\sum_{t,i}\omega_{i,t}\big(f(X_{i,t})-\widetilde y_{i,t}\big)^2.
$$

树与线性基线均采用相同训练键、目标和日期权重。它们优化相对收益拟合误差，尚未直接优化组合 Sharpe；本轮未把辅助 loss 或排名 loss 混入现有基准。

### 6.2 无参数基线与模型超参数

无参数方法也需要训练期估计方向/IC，但不拟合预测器。以下 IC 与正负号只来自各自训练期：

$$
\overline{IC}_j=\frac1{D_j}\sum_{t\in\mathcal T}\operatorname{Spearman}(R_{j,t},y_t),\quad s^{\rm equal}_{i,t}=\frac1p\sum_j\operatorname{sign}(\overline{IC}_j)R_{i,j,t},\quad s^{\rm IC}_{i,t}=\sum_j\frac{\overline{IC}_j}{\sum_k|\overline{IC}_k|}R_{i,j,t}.
$$

| 模型 | 固定经验参数 |
|---|---|
| OLS | 截距开启，日权重加权最小二乘 |
| Ridge | L2 系数为 0.01 × 训练样本权重总和；含截距 |
| Lasso | alpha=0.00002；max_iter=3000、tol=0.000001 |
| ElasticNet | alpha=0.00004、l1_ratio=0.5；迭代设置同上 |
| RF | 100 树、深度 8、叶最少 512、sqrt 特征采样、bootstrap 样本比例 0.25 |
| ExtraTrees | 同等树数/深度/叶限制；本轮也 bootstrap=开启、max_samples=0.25，使用随机切分 |
| XGBoost 固定参考 | 300 树、深度 5、学习率 0.035、min_child_weight=256、subsample=0.75、colsample_bytree=0.8、lambda=100 |
| XGBoost 正则对照 | 仅将 lambda 改为 20；hist、max_bin=128；随机种子均为 42 |

树深不是唯一容量指标：叶样本下限、特征采样和正则同样影响泛化。之前扩大因子池后单纯加深 XGBoost 反而变差；不能根据 RF 可随机采样就推断因子越多一定越好。

### 6.3 五组结果：模型是否胜过因子组合

![统一框架下的模型对比](docs/figures/final_v32/models.png)

@@MODELS@@

表中 RankIC 是进入组合前的最终排序分数与未来五日标签的相关性，含统一风险倾斜；不是纯模型原始输出 IC。各模型共用同一风险、持仓、市场头和成交规则；不能把正 IC 直接等同于高净 Sharpe。

**结论：有参数模型整体具有优势，但不是每个模型、每个切分都胜过全部无参数方法。** OLS、Ridge 的 Sharpe 中位数略高于固定 XGBoost；XGBoost lambda=100 对 lambda=20 的配对差异很小，不是稳定的大幅突破。固定参考在看本轮结果前已确定，报告不按每个测试段换赢家，也不称它为所有设置的全局最优。

## 7. 从分数到持仓与真实成交

### 7.1 股票头、输出后处理与市场头有何区别

股票头的收益预测不是概率，可能全正、全负或发生尺度漂移，不能直接除以总和当作合法多头权重。单调的 RankY 不改变 TopK 候选，但用于配权时会改变权重间距。

固定参考先对模型输出做同日排名，再加入低风险倾斜。令 R 使用与 RankX 相同的名次尺度：

$$
s_{i,t}=R_t(\widehat y_{i,t})-0.65\frac{R_t(\operatorname{Vol}_{60})+R_t(\operatorname{DownVol}_{60})+R_t(\operatorname{ResidualVol}_{60})}{3}.
$$

市场头是另一种任务：用当日市场广度、动量、波动、回撤、换手与成交环境等 10 项聚合特征，预测未来五日截面平均收益。Ridge 的缺失填补、缩放和仓位校准全部在每个训练窗口重新估计。设训练预测的四分位点为 Q25、Q75：

$$
e_t=0.2+0.8\operatorname{clip}\!\left(\frac{\widehat m_t-Q_{25}^{\rm train}}{Q_{75}^{\rm train}-Q_{25}^{\rm train}},0,1\right).
$$

这给出目标风险仓位区间 20%–100%，不是保证实际达到的仓位。窗口成交限制、现金和未调仓袖会影响实际仓位。

### 7.2 是否需要市场头，直接按预测配权是否更好

对照均共用状态筛选、五袖、缓冲和真实成交限制。直接配权只改变股票选择/权重所用的分数与风险分配；“正值归一”采用非负预测归一，全部不大于零时退回等权；Softmax 用入选股预测的标准分数、截到 ±5 后取指数归一。候选没选满时，空槽现金保留。

![市场头与直接预测配权的匹配比较](docs/figures/final_v32/market_weights.png)

@@VARIANTS@@

“去掉市场头”仍保持风险排序/逆波动配权；“纯预测等权”同时去掉这两项。因此不能把两者之间的全部差值归因于市场头。固定市场仓位使用各训练期平均目标仓位，不是事后匹配测试仓位。

**结论：本轮完整框架在五组均优于去掉市场头和固定市场仓位；正值归一、Softmax 没有提供更好的净 Sharpe。** 市场头值得保留为独立可关闭的总仓位模块，但这一结论来自重复研究的历史区间，不是未来收益保证；其收益贡献不能统称为选股 alpha。

### 7.3 五袖与低换手怎样实现

| 环节 | 实际算法 |
|---|---|
| 五袖 | 初始各 2,000 万；每天只刷新一袖，按各袖自身盈亏管理资金；不会每天将五袖重新均分 |
| 数量 | 单袖 40–200 只、步长 20；根据截至信号日的过去 20 个窗口成交额中位数，选择可达目标价值较合理的数量 |
| 排名缓冲 | 旧持仓在候选前 1,300 名内可保留；其他袖已有股票获得 120 名排序优势，减少不必要的新名字 |
| 金额缓冲 | 实际持仓落在目标附近 ±40% 时不做细小交易；保留到下次刷新或强制退出 |
| 风险配权 | 过去 60 日波动倒数；波动下限 1%，单股权重限制为同袖等权的 0.5–2 倍 |
| 总仓位 | 将市场头目标作用于刷新袖；普通日不强行同步重置所有袖 |
| 异常退出 | 持仓期间新知 ST/退市等按规则处置，不能因筛选过买入池就假设永不发生 |

**结论：五日预测不等于每只股票恰好持有五日。** 缓冲允许继续持有，五袖会重叠。固定参考五组平均持股约 186–232 只，年双边换手 6.36–8.68 倍；实际数量不由“5×200”推算。

五组平均现金占比为 48.61%–63.20%，请求股数成交率为 31.87%–49.02%。这些是市场仓位、五袖刷新、现金预算与部分成交共同作用后的真实账本结果，不是满仓策略；不能把较低回撤全部归因于选股。成交率的分母包括后来撤销的未完成委托。

### 7.4 回测成交、费用与未完成订单

| 项目 | 当前合同与边界 |
|---|---|
| 成交窗口 | 14:50–14:55 的真实五分钟成交量/额；报价存在而无成交，不虚构流动性 |
| 数量限制 | 账户同一证券当日累计成交不超过窗口股数 5%；按板块交易单位、T+1、可用持仓和资金限制 |
| 涨跌停与状态 | 锁涨停不买、锁跌停不卖；依据提交时已知状态限制买入，未知公告覆盖不声称完美 |
| 现金 | 买单仅用窗口开始前现金，不提前花费同窗卖出所得；成交不足会真实影响持仓 |
| 价格 | 窗口 VWAP 加不利价差；价差取 2bp 与半个最小价位对应 bp 的较大值；不逐股均价硬取整到分 |
| 冲击 | 保留参与率冲击模块；5% 硬上限下旧溢出冲击为零，不冒称精确估计市场冲击；额外连续冲击仅作压力情景 |
| 委托 | 14:55 取消未成交余量；普通买入按后续袖刷新重新规划，强制退出每日重试；不假设残单已成交 |
| ST/退市价值 | ST 可交易退出另加 50bp 不利折价；已知直接终止上市按研究规则写减为零，非真实清算回收估计 |
| 公司行动 | 用除权昨收参考调整持股数量与现金余数保持前日价值；属于代理，不等于真实分红到账/税款账本 |

税费按日期、市场、方向与子单计算：卖方印花税在 2023-08-28 从 10bp 降至 5bp；过户费在 2022-04-29 后为 0.1bp，此前分市场；北交所经手费也分历史阶段。券商净佣金采用 2.313bp 情景，加当时经手费/证管费，子单最低 5 元；不把这一假设说成所有历史账户的真实佣金。

**结论：这是一套有成交量约束的分钟窗口代理回测，不是盘口排队仿真。** 五分钟数据不能识别主动买卖、报价深度或自己的订单对未来价格的反事实影响；参与率、价差和冲击参数仍需实盘校准。

## 8. 最终结果与研究边界

### 8.1 五种静态切分应如何汇报

第 2 节保留五组完整结果，第 6 节报告所有方法中位数和极值；不对重叠窗口做“独立五次实验”的显著性推断。固定 XGBoost 净 Sharpe 从 1.507 到 1.051，近年区间更弱，不能只展示最好的一段。

对中证 500/1000 **全收益指数**另计算相对财富年化和日主动收益信息比率，防止把组合自身的正收益混称超额收益：

@@BENCHMARK@@

该比较是组合对全额投资指数的结果；组合含现金且有市场择时，未做行业、市值和 beta 中性归因，因此不是纯选股 alpha 的证明。

### 8.2 连续账户：逐年重训且不重置持仓

每年只用当年开始前已成熟数据重训；按**信号日年份**衔接分数与市场头，年末的旧信号仍使用旧模型。2020–2024 共用一套连续的实际资金和五袖账本，年初不清仓、不重置 1 亿元。

@@WALK@@

![连续账户净值与回撤](docs/figures/final_v32/walkforward.png)

@@ANNUAL@@

**结论：连续模拟仍显示风险与市场仓位模块的作用，2024 年相对较弱；年度 Sharpe 也不能保证稳定在 1.5 以上。** 连续模拟与五组从现金起步的静态实验是两个协议，不将前者 1.507 冒充后者的中位数。

### 8.3 验收与尚未解决的限制

本轮通过 461 项测试。账本另独立验证：现金非负、订单数量守恒、成交不超参与率、股票价值与净值对账、历史子单费用到分复算、窗口前现金预算、参考价时点、委托撤销和滑点分解。新测试覆盖直接配权不吞掉空槽现金、较晚测试段的历史流动性预热，以及逐年模型段不使用未来训练标签。

仍需保留的限制：供应商估值财报版本不可追溯；公司行动账本为代理；历史状态公告可能不全；分钟线无法精确还原冲击与队列；多轮历史选型存在过拟合风险。本轮没有打开 2025/2026，也不称其为从未看过的独立样本。

复现入口：[固定协议](config/final_multifold_v32.yaml) · [61 列输入](config/final_factor_columns_v32.yaml) · [顺序运行脚本](scripts/research_final_multifold.py) · [时序与配权测试](tests/test_final_multifold_replay.py)。机器结果位于 `data/processed/a_share_final_multifold_v32/`，本地数据与训练模型不上传仓库；历史长报告保存在该目录压缩快照中，不另维护多份报告。
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--font",
        type=Path,
        default=(
            Path("/tmp/quant-report-font.otf")
            if Path("/tmp/quant-report-font.otf").exists()
            else None
        ),
    )
    publish(parser.parse_args().font)
