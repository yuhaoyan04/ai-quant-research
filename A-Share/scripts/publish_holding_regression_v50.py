"""Correct the strategy comparison in the single report, without changing data."""

import json
import re
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from publish_report_review_v46 import Document
import publish_audited_research_v49 as base

P = ROOT / "data/processed/a_share_holding_regression_v50"
FIG = ROOT / "docs/figures/holding_regression_v50"


def verify(name):
    obj = json.loads((P / name).read_text())
    assert obj["all_accounts_passed"] and not obj["holdout_accessed"]
    assert obj["source_release_sha256"] == digest(base.P / "release.json")
    for path, sha in obj["files"].items():
        assert digest(P / path) == sha, path
        if path.endswith("receipt.json"):
            r = json.loads((P / path).read_text())
            for leaf, expected in r["files"].items():
                assert digest((P / path).parent / leaf) == expected, leaf


def publish():
    verify("acceptance.json")
    verify("replication_acceptance.json")
    base.publish()
    report = ROOT / "PROJECT.md"
    text = report.read_text()
    if not (P / "pressure_report.md").exists():
        (P / "pressure_report.md").write_text(text)
    results = pd.read_csv(P / "replication_audited.csv")
    pairs = pd.read_csv(P / "audited_results.csv")
    stress = pd.read_csv(base.P / "backtests/results.csv")
    current = results.loc[results.fold.eq("continuous")].set_index("model")
    ic = pd.read_csv(P / "forecast_ic.csv", index_col=0).mean_rank_ic
    d = Document()
    d.add(
        "## 1. 当前结论与一次必要的更正\n\n用当日收盘后因子预测下一日起的五日相对收益，通过五个目标袖与总账户净额交易形成只多组合。数据版本v49已封板；本次只恢复既有组合执行协议，未重训、未调参，2025–2026不新增评价。\n\n**原策略没有从Sharpe约0.9跌到0.3。** 上轮重跑同时换成‘独立现金袖、仅一次入场窗、五日到期全部卖出’的压力协议，却将其作为原策略复现展示，比较不成立。现在按相同新数据、新预测恢复原协议，结果回到原水平。"
    )
    d.table(
        "修订数据上的原策略复现，2020–2024连续账户；1亿元、只多、真实现金、5%窗口容量、涨跌停、费用和冲击。",
        ["模型", "Sharpe", "CAGR", "最大回撤", "Calmar", "实际仓位"],
        [
            [
                model.upper(),
                f"{r.sharpe:.3f}",
                f"{r.cagr:.2%}",
                f"{r.max_drawdown:.2%}",
                f"{r.calmar:.3f}",
                f"{r.mean_gross:.2%}",
            ]
            for model, r in current.iterrows()
        ],
    )
    rows = []
    for variant, label in [
        ("old_forecast_buffer400", "旧预测 + 新行情 + 原净额缓冲协议"),
        ("new_forecast_buffer400", "新预测 + 新行情 + 原净额缓冲协议"),
        ("new_forecast_top200", "新预测 + 新行情 + 净额持续目标，去排名缓冲"),
    ]:
        g = pairs.loc[pairs.variant.eq(variant)].set_index("model")
        rows.append(
            [label, f"{g.loc['ridge','sharpe']:.3f}", f"{g.loc['xgb','sharpe']:.3f}"]
        )
    g = stress.loc[stress.fold.eq("continuous")].set_index("model")
    rows.append(
        [
            "新预测 + 新行情 + 单窗强制到期压力协议",
            f"{g.loc['ridge','sharpe']:.3f}",
            f"{g.loc['xgb','sharpe']:.3f}",
        ]
    )
    d.table(
        "配对归因，数值为Sharpe。前三行使用同一净额账户；最后一行是整个组合执行协议更换，不能把差额全部归给一个开关。",
        ["对照", "Ridge", "XGBoost"],
        rows,
    )
    d.add(
        f"同一修订后标签、同一连续样本上的Rank IC也基本不变：Ridge旧/新预测为{ic['old_ridge']:.5f}/{ic['new_ridge']:.5f}，XGBoost为{ic['old_xgb']:.5f}/{ic['new_xgb']:.5f}。主要损失发生在预测转持仓的环节，而非因子预测力突然消失。"
    )
    d.add(
        "现金多本身不是Sharpe下降的充分解释：若收益和风险只等比例缩小，Sharpe不会因此改变。这里改变了能买到哪些股票、何时买到，以及单位实际持仓承担的换手与成本。恢复后仓位约87%，回撤也回到30%–34%；这不是无风险改善。"
    )
    start = text.index("## 1.")
    flow = text.index("![图 1")
    text = text[:start] + "\n\n".join(d.parts) + "\n\n" + text[flow:]
    text = text.replace(
        "五日持有的退出是t+6，不是t+5。",
        "五日标签的名义退出端点是t+6，不是t+5；它不要求整个物理库存每五日机械清仓。",
    )
    a = text.index("## 7.")
    b = text.index("**表 11", a)
    portfolio = """## 7. 持仓、成交和每日收益

主参考恢复原有低换手规则：1亿元放在一个实际资金账户，五个目标袖每天轮流更新一个；每袖选五日预测靠前的200只，已有持股仍在前400时优先保留；目标股数变化不超过10%则保持。按14:45已知报价和实际总账户资金规划，99%目标预算不等于保证成交。

先汇总五袖目标，再与实际总持股做差，只将净差额发到市场。同一股票续持时不为‘旧批次到期、新批次入场’额外制造一买一卖。未完成目标在有效期内继续维护，每日子单作废后按最新规则重发；下一次目标袖刷新替换旧目标。原协议另保留相对14:45已知参考价±1%的订单价格保护。

股票池、ST/*ST、退市、新股、T+1、涨跌停、全账户5%实际窗口量、历史费用与冲击仍然约束成交。确认退市按终值归零；缺报价不冒充退市。实际库存和NAV按总账户逐股核对，五袖用于组织目标；本次不混称已实现每个虚拟袖的精确收益归因。

单窗入场、五日强制到期、袖间不净额的v49账户保留为压力对照。它是额外的策略假设，不代表比净额续持更真实，也不应代替原策略结果。

"""
    text = text[:a] + portfolio + text[b:]
    text = text.replace(
        "入场只在计划窗口有效，余单取消；到期退出失败保留并继续卖，不能重设到期日",
        "净额主策略维护有效目标余量；单窗取消和硬到期属于压力对照；异常或被限制的退出不凭空完成",
    )
    text = text.replace(r"\sum_{s,i}q_{s,i,d}C_{i,d}", r"\sum_i q_{i,d}C_{i,d}")
    a = text.index("**表 12")
    b = text.index("![图 4", a)
    s = Document()
    s.table(
        "原策略协议的五组切分复现：中位数（最小～最大）；区间重叠，不是五次独立验证。",
        ["模型", "Sharpe", "CAGR", "最大回撤", "Calmar"],
        [
            [
                m.upper(),
                base.summary(g.sharpe),
                base.summary(g.cagr, True),
                base.summary(g.max_drawdown, True),
                base.summary(g.calmar),
            ]
            for m, g in results.loc[results.fold.ne("continuous")].groupby("model")
        ],
    )
    text = text[:a] + "\n\n".join(s.parts) + "\n\n" + text[b:]
    text = text.replace(
        "**表 13　成交容量诊断：",
        "**表 13　强制到期压力协议的成交容量诊断（非净额主策略）：",
    )
    text = text.replace(
        "所有模型、预测和账本从新日频数据重建；原候选v48未作为最终封板。",
        "模型和预测使用封板v49；既有净额策略完成两模型×五切分及连续账户复现，另有6个配对账户，未重训或搜参。原12个强制到期账户保留为压力对照。",
    )
    text = text.replace("12账户 | 逐股/袖/总NAV", "原12压力账户 | 逐股/袖/总NAV")
    text = text.replace(
        "**本轮完成的是数据修复后的可复算研究基线。**",
        "新增18个配对/复现账户已独立核对逐股数量变化、现金流、NAV、5%容量与公司行动证据，全部通过。2024单年Sharpe仍较低：Ridge约0.139、XGBoost约0.198；恢复原有历史结果不等于策略已经稳定或达到Sharpe 1.5。\n\n**数据修复与策略协议现在分开比较。**",
    )
    text = text.replace(
        "<!-- audited-data: v49 -->",
        "<!-- audited-data: v49 -->\n<!-- holding-attribution: v50 -->",
    )
    # Show exposure and economics of both protocols on exactly the same dates.
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True, layout="constrained")
    for model, color in [("ridge", "#39799a"), ("xgb", "#b9783e")]:
        for restored in [True, False]:
            path = (
                P / f"replication/continuous/{model}__buffer_reference/nav.parquet"
                if restored
                else base.P / f"backtests/continuous/{model}/nav.parquet"
            )
            n = pd.read_parquet(path)
            v = n.nav / 1e8
            style = "-" if restored else "--"
            axes[0].plot(
                n.trade_date,
                v,
                color=color,
                ls=style,
                lw=1.1,
                label=model.upper() + (" 净额目标" if restored else " 强制到期压力"),
            )
            axes[1].plot(
                n.trade_date, (v / v.cummax() - 1) * 100, color=color, ls=style, lw=1
            )
            exposure = n.long_weight if restored else 1 - n.cash / n.nav
            axes[2].plot(n.trade_date, exposure * 100, color=color, ls=style, lw=1)
    axes[0].legend(fontsize=9)
    axes[0].set_title("相同新数据与预测 · 组合执行协议配对对照")
    for ax, label in zip(axes, ["净值", "回撤（%）", "实际仓位（%）"]):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[2].axhline(99, ls=":", lw=0.7, color="#888888")
    axes[2].set_ylim(0, 102)
    axes[2].set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"))
    fig.savefig(FIG / "nav_protocols.png", dpi=170)
    plt.close(fig)
    text = re.sub(
        r"!\[图 4[^\n]+\]\([^\n]+\)\n\n\*图 4[^\n]+\*",
        "![图 4 同一新数据和预测的两种组合执行协议。实线为净额持续目标，虚线为强制到期压力账户；仓位与回撤同时展示。](docs/figures/holding_regression_v50/nav_protocols.png)\n\n*图 4　同一新数据和预测的两种组合执行协议。实线为净额持续目标，虚线为强制到期压力账户；仓位与回撤同时展示。*",
        text,
    )
    counter = [0]

    def caption(match):
        counter[0] += 1
        return f"**表 {counter[0]}　{match.group(1)}**"

    text = re.sub(r"\*\*表 \d+　(.*?)\*\*", caption, text)
    text += "\n净额组合的配对、五切分复现及验收在本地`data/processed/a_share_holding_regression_v50/`；封板数据和模型仍是v49。复现命令见README。\n"
    report.write_text(text)
    write_json(
        P / "report_receipt.json",
        dict(
            report_sha256=digest(report),
            parent_release_sha256=digest(base.P / "release.json"),
            acceptance_sha256=digest(P / "acceptance.json"),
            replication_acceptance_sha256=digest(P / "replication_acceptance.json"),
            figure_sha256=digest(FIG / "nav_protocols.png"),
            holdout_accessed=False,
            source_sha256=digest(Path(__file__)),
        ),
    )
    print(
        "Corrected report with controlled strategy replication",
        counter[0],
        "tables",
        flush=True,
    )


if __name__ == "__main__":
    publish()
