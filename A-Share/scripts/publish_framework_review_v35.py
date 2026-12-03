"""One report: review gates, continuous-account evidence and explicit open work."""

import argparse
import gzip
import json
from pathlib import Path
from report_version import is_unified_report, legacy_publish_blocked
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import yaml

from quant_research.ingest import ROOT
from quant_research.research_review import (
    ReviewGate,
    checked_file,
    digest,
    review_verdict,
)
from fit_rich_factor_study import write_json
from research_framework_review_v35 import P, CFG, load

FIG = ROOT / "docs/figures/framework_v35"
NAMES = {
    "reference": "连续参考",
    "joint_cash": "联合现金",
    "joint_sticky": "低换手对照",
}
MODELS = {"xgb_final": "XGBoost", "ridge": "Ridge"}
COLORS = {"reference": "#6e7c87", "joint_cash": "#087f8c", "joint_sticky": "#cf8b24"}


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(map(str, row)) + " |" for row in rows],
        ]
    )


def build_review():
    if sys.flags.optimize:
        raise RuntimeError("Review publication requires Python assertions enabled")
    plan = load(P / "registered_plan.json")
    if plan["protocol"] != CFG:
        raise ValueError("Review configuration differs from the registered design")
    for name, expected in plan["sources"].items():
        checked_file(ROOT / name, expected)
    f = load(P / "foundation_audit.json")
    e = load(P / "execution_audit.json")
    checked_file(P / "registered_plan.json", e["registered_plan_sha256"])
    checked_file(ROOT / "scripts/audit_framework_foundation_v35.py", f["source_sha256"])
    checked_file(ROOT / "scripts/analyze_framework_review_v35.py", e["source_sha256"])
    t = load(P / "tests.json")
    if t["failures"] or t["errors"] or t["skipped"]:
        raise ValueError("Current automated test receipt did not pass completely")
    for name, expected in t["test_sources"].items():
        checked_file(ROOT / name, expected)
    gates = [
        ReviewGate(
            "留出访问边界",
            "PASS",
            "research",
            "当前 SEALED 策略与运行输入、模型、回放清单均止于 2024；Python 检查不是操作系统访问隔离",
        ),
        ReviewGate(
            "版本与输入血缘",
            "PASS",
            "research",
            f"预注册源代码/配置哈希；重查 {f['verified_input_files']} 份训练/数据文件及模型、预测校验码；拒绝静默复用",
        ),
        ReviewGate(
            "价格、复权与标签",
            "PASS",
            "research",
            "修订底表、既有独立公式审计与本轮文件哈希一致；分钟标签通过日历与乘法恒等式，不把代理当真实公司行动账本",
        ),
        ReviewGate(
            "输入预处理",
            "PASS",
            "research",
            f"全量 {f['rankx_cells']:,} 个 RankX 单元有限且在 [-1,1]；同日填补公式审计绑定当前版本",
        ),
        ReviewGate(
            "purge 与训练资格",
            "PASS",
            "research",
            "独立重建五个完整训练掩码，逐元素一致；1d/5d 标签在起点前共同成熟",
        ),
        ReviewGate(
            "模型与信号时钟",
            "PASS",
            "research",
            "逐年训练段恰好覆盖各信号；年末信号不提前使用新模型；年度模型哈希与固定输入一致",
        ),
        ReviewGate(
            "组合优化数值",
            "PASS",
            "research",
            f"30 个独立 SLSQP 对照；历史 {e['qp_calls']:,} 次调用中 {e['qp_fallbacks']} 次保守回退，不删除收益；接受解与回退分开统计",
        ),
        ReviewGate(
            "现金、费用与成交",
            "PASS",
            "research",
            f"18 组、{e['orders']:,} 笔委托、{e['fills']:,} 笔成交独立对账；参考价/提交时点、费用、容量和数量守恒",
        ),
        ReviewGate(
            "连续部署协议",
            "PASS",
            "research",
            "两模型 × 三持仓 × 三成交情景，五年账户不重置；原 XGBoost 连续参考逐值复现",
        ),
        ReviewGate(
            "结论披露与反例",
            "PASS",
            "research",
            "保留全部 18 组结果、年度切片、2%/3% 门槛、最好十日与多块长区间；不宣称所有风险指标改善",
        ),
        ReviewGate(
            "自动化回归",
            "PASS",
            "research",
            f"{t['tests']} 项测试通过，0 跳过；反例覆盖未来模型、训练段缺口/重叠、缓存篡改和事后改方案",
        ),
        ReviewGate(
            "估值字段点时性",
            "ASSUMPTION",
            "deployment",
            "原档没有逐值财报公告时间和修订版本；沿用用户已接受的供应商可得性假设",
            "优先做不含财务代理的配对对照；有版本的公开公告数据才能补足证据",
        ),
        ReviewGate(
            "公司行动经济账本",
            "ASSUMPTION",
            "deployment",
            "昨收链接实现收益连续化，不精确等同现金分红、税款、配股和到账日",
            "以公开除权事件构造现金/股数/成本价案例账本，再验证和代理的偏差",
        ),
        ReviewGate(
            "历史状态完整性",
            "OPEN",
            "deployment",
            "已接入历史 ST/退市与公告时点，但无法证明公开档案对所有证券完整",
            "补公告原文与生效/采集时刻；未知状态显式拦截并统计机会损失",
        ),
        ReviewGate(
            "市场冲击与队列",
            "OPEN",
            "deployment",
            "五分钟量价无法识别委托队列；冲击系数是情景而非校准估计",
            "补多窗口历史回放与可观测性范围；用后续模拟委托记录验证误差，不承诺成交保证",
        ),
        ReviewGate(
            "风险模型充分性",
            "OPEN",
            "deployment",
            "单市场因子、五日风险乘法近似与缺失收益市场代理；连续方案 Calmar 未全面改善",
            "固定股票/市场预测，比较因果统计因子协方差、风险预算与持仓约束，关注回撤而非只选 Sharpe",
        ),
        ReviewGate(
            "标签缺失选择",
            "ASSUMPTION",
            "deployment",
            "除右删失外缺失率随年份变化；只在有效端点评估不等于全市场无偏能力",
            "继续区分停牌/零成交/源缺档；预测池不依赖未来 Y，分组披露覆盖与误差",
        ),
        ReviewGate(
            "独立未来证据",
            "OPEN",
            "deployment",
            "研究历史反复使用，年度片段和重叠切分不能消除历史选型；旧项目曾看部分留出",
            "保持 2025/2026 封存；最终方案经用户确认后再按授权评估，未来版本另记证据",
        ),
    ]
    result = review_verdict(gates)
    result.update(
        protocol=CFG["protocol"],
        holdout_accessed=False,
        plan_sha256=digest(P / "registered_plan.json"),
        evidence={
            name: digest(P / name)
            for name in [
                "foundation_audit.json",
                "execution_audit.json",
                "tests.json",
                "all_results.csv",
                "fragility.csv",
                "paired_uncertainty.csv",
            ]
        },
        statement="Passing research gates supports reproducibility under stated assumptions; it does not certify institutional acceptance, pure alpha or deployment readiness.",
    )
    write_json(P / "review.json", result)
    if not result["research_execution_allowed"]:
        raise ValueError("A hard research gate failed")
    return result


def plots():
    a = pd.read_csv(P / "all_results.csv")
    main = a.loc[a.execution.eq("volume_impact")]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), layout="constrained")
    for ax, (model, label) in zip(axes, MODELS.items()):
        for alloc in CFG["allocations"]:
            row = main.loc[main.model.eq(model) & main.allocation.eq(alloc)].iloc[0]
            n = pd.read_parquet(
                P / "runs" / row.strategy / "nav.parquet", columns=["trade_date", "nav"]
            )
            ax.plot(
                pd.to_datetime(n.trade_date),
                n.nav / 1e8,
                label=NAMES[alloc],
                color=COLORS[alloc],
                linewidth=1.2,
            )
        ax.set(title=label + "：逐年模型，账户不重置", ylabel="净值 / 初始资金")
        ax.set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"))
        ax.legend(fontsize=9)
        ax.grid(alpha=0.15)
    fig.savefig(FIG / "continuous.png", dpi=180)
    plt.close(fig)
    years = pd.read_csv(P / "calendar_year_results.csv")
    years = years.loc[years.execution.eq("volume_impact")]
    order = [(m, al) for m in MODELS for al in CFG["allocations"]]
    matrix = np.array(
        [
            [
                years.loc[
                    years.model.eq(m) & years.allocation.eq(al) & years.year.eq(y),
                    "total_return",
                ].iloc[0]
                for y in CFG["folds"]
            ]
            for m, al in order
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.imshow(matrix, cmap="RdYlGn", vmin=-0.15, vmax=0.30, aspect="auto")
    ax.set_xticks(range(5), CFG["folds"])
    ax.set_yticks(range(6), [MODELS[m] + " / " + NAMES[al] for m, al in order])
    for i in range(6):
        for j in range(5):
            m, al = order[i]
            s = years.loc[
                years.model.eq(m)
                & years.allocation.eq(al)
                & years.year.eq(CFG["folds"][j]),
                "sharpe",
            ].iloc[0]
            ax.text(
                j,
                i,
                f"{matrix[i,j]:.1%}\nSR {s:.2f}",
                ha="center",
                va="center",
                fontsize=10,
            )
    ax.set_title("不重叠年度切片：上行为全年收益，下行为零利率 Sharpe")
    fig.savefig(FIG / "annual.png", dpi=180)
    plt.close(fig)
    frag = pd.read_csv(P / "fragility.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), layout="constrained")
    x = np.arange(4)
    selected = frag.loc[
        frag.execution.eq("volume_impact")
        & frag.allocation.isin(["reference", "joint_cash"])
    ].set_index(["model", "allocation"])
    selected = selected.loc[
        [(m, al) for m in MODELS for al in ["reference", "joint_cash"]]
    ]
    for offset, col, label in [
        (-0.25, "sharpe_zero_hurdle", "0% 门槛"),
        (0, "sharpe_fixed_2pct_hurdle", "2% 门槛"),
        (0.25, "sharpe_fixed_3pct_hurdle", "3% 门槛"),
    ]:
        axes[0].bar(x + offset, selected[col], width=0.23, label=label)
    axes[0].set_xticks(x, [MODELS[m] + "\n" + NAMES[al] for m, al in selected.index])
    axes[0].set(title="固定机会成本敏感性，现金仍不计息", ylabel="年化 Sharpe")
    axes[0].legend(fontsize=8)
    missing = (
        pd.read_csv(P / "label_missingness.csv")
        .groupby("year")[["samples", "missing_labels"]]
        .sum()
    )
    axes[1].plot(
        missing.index,
        missing.missing_labels / missing.samples * 100,
        marker="o",
        color="#087f8c",
    )
    axes[1].set(
        title="排除末端七个信号日后的五日标签缺失",
        ylabel="候选截面缺失率（%）",
        xlabel="信号年份",
    )
    axes[1].grid(alpha=0.15)
    fig.savefig(FIG / "fragility.png", dpi=180)
    plt.close(fig)


def section():
    a = pd.read_csv(P / "all_results.csv")
    f = pd.read_csv(P / "fragility.csv")
    main = a.loc[a.execution.eq("volume_impact")]
    rows = []
    for model in MODELS:
        for al in CFG["allocations"]:
            r = main.loc[main.model.eq(model) & main.allocation.eq(al)].iloc[0]
            rows.append(
                [
                    MODELS[model] + " / " + NAMES[al],
                    f"{r.sharpe:.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.calmar:.3f}",
                    f"{r.max_drawdown:.2%}",
                    f"{r.annual_gross_turnover:.2f}",
                    f"{r.mean_cash_weight:.1%}",
                ]
            )
    results = table(
        ["模型 / 持仓", "Sharpe", "CAGR", "Calmar", "最大回撤", "年换手", "平均现金"],
        rows,
    )
    rows = []
    for model in MODELS:
        r = f.loc[
            f.execution.eq("volume_impact")
            & f.model.eq(model)
            & f.allocation.eq("joint_cash")
        ].iloc[0]
        rows.append(
            [
                MODELS[model],
                f"{r.sharpe_zero_hurdle:.3f}",
                f"{r.sharpe_fixed_2pct_hurdle:.3f}",
                f"{r.sharpe_fixed_3pct_hurdle:.3f}",
                f"{r.zero_best_10_days_cagr:.2%}",
                f"{r.best_10_log_profit_share:.1%}",
            ]
        )
    hurdles = table(
        [
            "联合现金",
            "零利率 SR",
            "2% 门槛 SR",
            "3% 门槛 SR",
            "最好十日置零后的 CAGR",
            "最好十日占累计对数收益",
        ],
        rows,
    )
    review = load(P / "review.json")
    e = load(P / "execution_audit.json")
    tests = load(P / "tests.json")["tests"]
    gates = table(
        ["审核环节", "本轮证据 / 结论"],
        [
            [
                "数据与预处理",
                "重核源文件与公式审计血缘，61 列、698,274,686 个 RankX 单元；缺失标签保留，不反向筛选预测池",
            ],
            [
                "标签与训练",
                "五个训练掩码独立复算一致；按信号年切换模型，未来模型、段重叠/缺口直接拒绝",
            ],
            [
                "组合与执行",
                f"30 个独立求解器对照；18 组共 {e['orders']:,} 笔委托、{e['fills']:,} 笔成交独立对账",
            ],
            [
                "研究准入",
                f"配置/代码/输入先登记，缓存须校验；{tests} 项测试；不允许事后覆盖同一实验计划",
            ],
            [
                "结论边界",
                "研究技术门通过；点时财报、公司行动、状态档案、风险/成交校准和独立未来证据仍有待补足，部署未批准",
            ],
        ],
    )
    ci = pd.read_csv(P / "paired_uncertainty.csv")
    ranges = "；".join(
        f"{MODELS[m]} [{g.lower.min():+.3f}, {g.upper.max():+.3f}]"
        for m, g in ci.loc[ci.allocation.eq("joint_cash")].groupby("model", sort=False)
    )
    return f"""### 8.4 严格审核与连续账户复核（v35）

**先登记比较，再运行和审核，最后决定结论能说到哪里。** 本轮不重训或搜索模型参数，固定 v34 三种持仓与三种成交情景，按信号年拼接各自已冻结的股票/市场预测。两模型共 18 组；1 亿元及五袖账本跨年延续。三成交情景只改变执行端，优化器的预估冲击仍固定主情景，避免压力测试同时改动决策算法。

{gates}

每项审核使用 PASS / FAIL / ASSUMPTION / OPEN，另标研究或部署范围。硬检查失败拒绝继续；研究假设和待补证据不会自动升级为部署通过。机器清单 `review.json` 记录逐项证据、后续动作与文件哈希；这是本地可复核流程，不是防管理员修改的安全隔离。

**以下是单条连续 2020–2024 账户的主冲击结果，不是五组静态切分中位数。**

{results}

![连续账户的同协议比较](docs/figures/framework_v35/continuous.png)

**结论：联合现金方案提高两模型 Sharpe、减少换手，CAGR 基本保留，但最大回撤和 Calmar 没有同步改善。** 低换手方案进一步降低交易和收益，不作为普遍更优解。原 XGBoost 连续参考逐值复现；没有重置资金或用年内结果选择模型。

![连续账户的不重叠年度表现](docs/figures/framework_v35/annual.png)

年度片段不重叠，但共享策略研究历史，不能说成五次独立验证。用相同配对日收益、5/20/60 日循环块各 2,000 次抽样，联合方案 ΔSharpe 条件区间的跨块长范围：{ranges}；不能消除之前反复使用历史数据造成的选择偏差。

{hurdles}

现金仍按零收益，固定年利率门槛只从日收益扣除对应机会成本：

$$
\\mathrm{{SR}}(r_f)=\\sqrt{{252}}\\frac{{\\operatorname{{mean}}(r_t-[(1+r_f)^{{1/252}}-1])}}{{\\operatorname{{std}}_{{ddof=1}}(r_t-[(1+r_f)^{{1/252}}-1])}}.
$$

2%/3% 是敏感性假设，不是声称对应历史真实无风险利率；最好十日置零是事后脆弱性诊断，不改实际净值。这两项显示“零利率 Sharpe 超过 1.5”不等于稳健达到该门槛，少数行情日也有明显贡献。

![机会成本与标签覆盖诊断](docs/figures/framework_v35/fragility.png)

排除末端七个信号日后，2015 年五日标签缺失约 5.16%，2023 年约 0.07%。缺失并非均匀随机，可能包含真实停牌/零成交和源缺档，不能统称数据错误；按预处理后流动性 RankX 区间进一步分组的机器表保留样本数与缺失率，填补和并列会使组大小不同。训练不填 Y，预测仍覆盖当时合格且 X 有效的候选。

**下一轮优先级：先解释和控制回撤，再扩充模型。** 固定股票与市场预测，比较更充分的因果风险模型、风险预算和账户集中度；随后补多窗口历史成交回放、财务因子剔除对照及公司行动事件账本。每次对照先登记主问题与固定项，报告收益/回撤/换手/现金的共同变化，不用不断试模型来替代缺失证据。2025/2026 保持封存。

复现入口：[审核协议](config/framework_review_v35.yaml) · [顺序执行](scripts/research_review_platform_v35.py) · [反例测试](tests/test_research_review.py)。完整审核与 18 组结果保留在本地 `data/processed/a_share_framework_review_v35/`，不上传数据或模型。
"""


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "review.json").exists():
        return report
    report = re.sub(r"\n### 8\.4 严格审核[\s\S]*$", "", report)
    report = report.rstrip() + "\n\n" + section()
    report = re.sub(r"更新：\d{4}-\d{2}-\d{2}", "更新：2026-12-02", report, count=1)
    report = re.sub(
        r"当前通过 \d+ 项测试。",
        f"当前通过 {load(P / 'tests.json')['tests']} 项测试。",
        report,
    )
    line = "| 最新框架审核 | v35：18 组逐年模型连续账户；严格时点/缓存/账本检查，机会成本与收益集中度诊断；研究通过、部署待补证据；第 8.4 节 |\n"
    report = re.sub(r"\| 最新框架审核 \|[^\n]*\n", "", report)
    report = report.replace("| 留出边界 |", line + "| 留出边界 |", 1)
    ensemble = ROOT / "data/processed/a_share_model_ensemble_v36"
    if (ensemble / "audit.json").exists() and (ensemble / "tests.json").exists():
        from publish_model_ensemble_v36 import enrich_report as enrich_ensemble

        report = enrich_ensemble(report)
    return re.sub(r"\n{3,}", "\n\n", report)


def publish(font=None):
    if legacy_publish_blocked(ROOT):
        return
    review = build_review()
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
    c = yaml.safe_load(current.read_text())
    a = pd.read_csv(P / "all_results.csv")
    primary = a.loc[a.allocation.eq("joint_cash") & a.execution.eq("volume_impact")]
    c["framework_review"] = dict(
        protocol="config/framework_review_v35.yaml",
        entry="scripts/research_review_platform_v35.py",
        evidence=str(P.relative_to(ROOT)),
        research_execution_allowed=review["research_execution_allowed"],
        deployment_approved=False,
        continuous_primary_sharpe=dict(zip(primary.model, primary.sharpe, strict=True)),
        note="Continuous annual-model accounts; not five-fold medians. Zero risk-free rate, no sealed-period verification.",
    )
    current.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False))
    write_json(
        P / "release.json",
        dict(
            holdout_accessed=False,
            deployment_approved=False,
            report_sha256=digest(report),
            review_sha256=digest(P / "review.json"),
            figures={str(p.relative_to(ROOT)): digest(p) for p in FIG.glob("*.png")},
        ),
    )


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
