"""Publish conditional long/short evidence, keeping borrow feasibility explicit."""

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
from research_long_short_v43 import ROOT, P, CFG
from publish_invested_budget_v40 import table

FIG = ROOT / "docs/figures/long_short_v43"
LABELS = {
    "long_rank_fee": "同构单多/仅税费",
    "ls_free": "多空/零借券费",
    "ls_borrow8": "多空/借券8%",
    "ls_borrow12": "多空/借券12%",
    "ls_liquid8": "流动性券池代理/8%",
    "ls_liquid_execution8": "券池代理+成交+120%保证金/8%",
}


def load(path):
    import json

    return json.loads(Path(path).read_text())


def section():
    c = pd.read_csv(P / "continuous_results.csv")
    s = pd.read_csv(P / "static_results.csv")
    rows = []
    risks = []
    attribution = []
    for model in CFG["models"]:
        for variant, label in LABELS.items():
            r = c.loc[c.model.eq(model) & c.variant.eq(variant)].iloc[0]
            f = s.loc[s.model.eq(model) & s.variant.eq(variant)].sharpe
            rows.append(
                [
                    model.upper(),
                    label,
                    f"{r.sharpe:.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.calmar:.3f}",
                    f"{r.max_drawdown:.2%}",
                    f"{r.mean_long:.1%}/{r.mean_short:.1%}",
                    f"{f.median():.3f} [{f.min():.3f}, {f.max():.3f}]",
                ]
            )
            risks.append(
                [
                    model.upper(),
                    label,
                    f"{r.annual_turnover:.2f}",
                    f"{r.mean_free_cash_weight:.1%}",
                    int(r.margin_deficit_days),
                    f"{r.max_margin_deficit/1e6:.2f}",
                    int(r.unresolved_closed_shorts),
                    f"{max(0.,r.terminal_unresolved_short_value)/1e4:.2f}",
                ]
            )
            if variant in ["ls_free", "ls_borrow8", "ls_liquid_execution8"]:
                attribution.append(
                    [
                        model.upper(),
                        label,
                        f"{r.annual_long_contribution:.2%}",
                        f"{r.annual_short_contribution:.2%}",
                        f"{r.annual_fee_drag:.2%}",
                        f"{r.annual_borrow_drag:.2%}",
                    ]
                )
    results = table(
        [
            "模型",
            "方案",
            "连续 Sharpe",
            "CAGR",
            "Calmar",
            "最大回撤",
            "实际多头/空头占比",
            "五组 Sharpe 中位数 [最小,最大]",
        ],
        rows,
    )
    risk = table(
        [
            "模型",
            "方案",
            "年双边换手",
            "平均自由现金占比",
            "收盘保证金不足天数",
            "最大不足(百万元)",
            "期末未解决退市空头数",
            "未清算负债(万元)",
        ],
        risks,
    )
    contrib = table(
        ["模型", "方案", "多头收益贡献", "空头收益贡献", "税费拖累", "借券费拖累"],
        attribution,
    )
    tests = load(P / "tests.json")
    audit = load(P / "audit.json")
    return (
        r"""### 8.9 允许做空后的同构排名策略（v43）

**研究问题：当前预测的低分端是否具有可用于对冲的收益差。** 沿用冻结的 XGB/Ridge、61 列 RankX、五日相对收益标签与原始预测排序，没有再拟合或搜索参数。原 QP 不支持负持仓，本轮另建有符号股数与借券负债账本，并提供相同持仓规则的单多对照；不能把与第 8.7 节 QP 的差异全部归因于做空。

| 环节 | 固定选型 |
|---|---|
| 股票排名 | 既有风险调整分数，高分做多、低分做空；缺失标签不参与选股条件 |
| 持仓 | 每腿每袖 100 只；原成员仍在该腿前 200 名可保留；五袖每日刷新一袖；股数调整在原目标 10% 内不动，未成交目标持续保留 |
| 同总敞口对照 | 单多 99%；多空 49.5% 多头 + 49.5% 空头，总敞口均 99%；不是多100%加空100%的双倍杠杆 |
| 中性口径 | 刷新袖的目标金额对称，不保证每天全账户精确零净敞口；不声称 beta、行业或风格中性；同一股票的长短意图先合并为净目标 |
| 初始资金 | 1 亿元；账户不注入额外现金，不复用锁定的卖空所得购买股票；自由现金与保证金分账 |
| 借券成本 | 0%、8%、12% 年化均为预先固定的敏感性假设，不是历史券商报价；按上一收盘负债市值乘自然日数/365计提，包含周末 |
| 券池代理 | 仅在信号日历史日均成交额最高的 1000 只沪深候选中选空头；这不证明实际有券可借，也没有可借库存、召回或展期合同台账 |
| 保守组合压力档 | 券池代理 + 真实窗口5%量限、涨跌停、原价差/冲击、限价保护；现金保证金120%时目标降至45%多+45%空，保留1%资本余量；多条件同时变化，不作单因果归因 |
| 卖空价格代理 | 压力档新融券卖出使用已知14:45参考价作为卖出限价下界；5分钟数据无法严格复原逐笔最近成交价规则，此项是代理，不是合规成交证明 |
| 状态与公司行动 | 延续可得ST、新股和已知退市约束；严格档拒绝停牌成交，理想档存在报价回退；除权参考价代理同时调整正负股数与未成交目标，残差进现金，空头不能白赚除息跳空 |
| 退市负债 | 多头按既定规则减值；空头未完成归还/清算时保留最后非零负债，不因行情消失自动获得100%利润 |

净资产、锁定款与追加现金保证金分开记账：

$$
NAV_t=C_t+V^L_t-V^S_t,\qquad
C^{\rm free}_t=C_t-C^{\rm locked}_t-m_tV^S_t,\qquad
\operatorname{BorrowFee}_t=V^S_{t-1}\,b\,\frac{\Delta\text{calendar days}}{365}.
$$

多空时账面现金可能接近净资产100%，其中包括锁定卖空所得与保证金，不能解释为空仓或可用于再买股票。新风险必须有足够自由现金；收盘后价格变动导致保证金不足时标记并在下一执行窗口优先减仓，不能假装随时可以补钱或即时平仓。

@@RESULTS@@

![多空条件对照：净值与回撤](docs/figures/long_short_v43/comparison.png)

上表是2020–2024连续账户与五组原时间切分；五组测试窗口重叠，不是独立验证。本轮不读取2025–2026，不重训模型。前20个交易日之后统计实际多/空占比；Sharpe与CAGR使用完整账户日收益，沿用既有实验的零无风险利率。每个方案同一规则贯穿所有年份，不按测试年挑选赢家。

以下将账户每日盈亏分为多头腿、空头腿及费用。腿收益已包含实际执行价影响；数值为按上一日净资产归一的日贡献均值乘252，属于算术贡献，不能与复利CAGR直接相加。

@@CONTRIB@@

@@RISK@@

Ridge条件压力档期末仍有 `sh.600297` 的28.87万股空头未清算，按最后非零价格0.78元保留22.52万元负债，约占期末净资产0.083%；没有因退市直接删除负债并计入盈利。归还、现金补偿与最终清算价格尚无真实合同资料，因此该档不能称已完成真实清算验收。

该排名多空基线年双边换手约18–41倍，仍明显高于原五袖QP，尚未完成低换手目标的验收。

**结果有条件。** 零借券费版本检验理想收益差；8%/12%版本检验成本敏感性；券池与成交档检验假设收紧后的表现。任何一个版本的高Sharpe都不证明历史券源真实存在。现金保证金只是固定100%/120%研究假设，不是逐时点券商合同重建；缺少真实可借数量、费用期限/展期、召回、逐笔卖空限价及强平资料。表中保证金不足天数不能忽略，即使日终净资产仍为正，也不等于完成了可部署性验收。当前主策略仍保持只做多，多空结果不自动升级默认配置。

**价格核对。** 连续12账户的基础成交价与对应日线高低价范围核验，超过一分钱容差的记录为@@PRICE_FLAGS@@笔；这是价格口径检查，不等同于已经验证每笔可成交。严格档无参考价回退、无无成交日成交；理想档参考价回退金额占比为@@FALLBACK@@，属于报价假设。未使用价格检查结果事后筛选股票或删除亏损。

**审核。** 完成72个新账户，@@ORDERS@@笔计划交易、@@FILLS@@笔成交；独立逐日复算正负库存、T+1、受限卖空所得、现金、借券费、历史税费和净值，并核对多空腿盈亏桥。当前通过@@TESTS@@项测试。预检问题与修复已归档，正式72账户以冻结计划为准，没有据收益挑选账户。六组预测和行情输入逐项匹配做空研究前已冻结的v41记录。

复现：[设置](config/long_short_v43.yaml) · [账户算法](scripts/long_short_account_v43.py) · [运行入口](scripts/research_long_short_v43.py) · [独立审计](scripts/analyze_long_short_v43.py)。完整券源边界与规则来源在设置文件中；本地证据目录为 `a_share_long_short_v43_final`，不上传逐笔数据。
""".replace("@@RESULTS@@", results)
        .replace("@@CONTRIB@@", contrib)
        .replace("@@RISK@@", risk)
        .replace("@@ORDERS@@", f"{audit['orders']:,}")
        .replace("@@FILLS@@", f"{audit['fills']:,}")
        .replace("@@TESTS@@", str(tests["tests"]))
        .replace(
            "@@PRICE_FLAGS@@",
            str(
                int(
                    pd.read_csv(P / "price_quality.csv").outside_daily_range_count.sum()
                )
            ),
        )
        .replace(
            "@@FALLBACK@@",
            f"{pd.read_csv(P/'price_quality.csv').loc[lambda x:~x.variant.eq('ls_liquid_execution8'),'fallback_notional_fraction'].min():.2%}–{pd.read_csv(P/'price_quality.csv').fallback_notional_fraction.max():.2%}",
        )
    )


def enrich_report(report):
    if is_unified_report(report):
        return report
    if not (P / "audit.json").exists() or not (P / "tests.json").exists():
        return report
    report = re.sub(r"\n### 8\.9 允许做空[\s\S]*$", "\n", report, count=1)
    report = re.sub(r"\| 最新多空对照 \|[^\n]*\n", "", report)
    report = report.replace(
        "| 留出边界 |",
        "| 最新多空对照 | v43：同构排名单多/多空、借券费用、券池与成交压力，72个历史账户；券源未验证，不自动替换单多主策略；第8.9节 |\n| 留出边界 |",
        1,
    )
    report = re.sub(
        r"当前通过\s*\d+\s*项测试。",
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
        a["accounts"] != 72
        or a["holdout_accessed"]
        or any(t[k] for k in ["failures", "errors", "skipped"])
    ):
        raise ValueError("Incomplete signed-account review")
    lineage = load(P / "lineage_audit.json")
    if (
        lineage["holdout_accessed"]
        or not lineage["all_six_batches_match_pre_short_frozen_inputs"]
    ):
        raise ValueError("Changed pre-short model inputs")
    checked_file(
        ROOT / "scripts/audit_long_short_lineage_v43.py", lineage["source_sha256"]
    )
    quality = load(P / "price_quality_receipt.json")
    if quality["holdout_accessed"] or quality["strategy_filtering_changed"]:
        raise ValueError("Unsafe quote audit")
    for name, sha in quality["files"].items():
        checked_file(P / name, sha)
    checked_file(
        ROOT / "scripts/audit_long_short_prices_v43.py", quality["source_sha256"]
    )
    for name, sha in a["files"].items():
        checked_file(P / name, sha)
    checked_file(P / "registered_plan.json", a["plan_sha256"])
    checked_file(
        ROOT / "scripts/analyze_long_short_v43.py", a["analysis_source_sha256"]
    )
    for name, sha in t["test_sources"].items():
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
    for j, model in enumerate(CFG["models"]):
        for variant, color in [
            ("long_rank_fee", "#9a9fa2"),
            ("ls_free", "#23948c"),
            ("ls_borrow8", "#397bb2"),
            ("ls_liquid8", "#c79533"),
            ("ls_liquid_execution8", "#c45762"),
        ]:
            n = pd.read_parquet(P / f"continuous/{model}__{variant}/nav.parquet")
            dates = pd.to_datetime(n.trade_date)
            axes[0, j].plot(
                dates, n.nav / 1e8, label=LABELS[variant], color=color, linewidth=1
            )
            axes[1, j].plot(
                dates, 100 * (n.nav / n.nav.cummax() - 1), color=color, linewidth=1
            )
        axes[0, j].set(title=model.upper(), ylabel="连续净值 / 初始资金")
        axes[0, j].legend(fontsize=6.8)
        axes[1, j].set(ylabel="回撤（%）")
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "comparison.png", dpi=180)
    plt.close(fig)
    from publish_execution_counterfactual_v42 import enrich_report as parent_enrich

    report = ROOT / "PROJECT.md"
    report.write_text(enrich_report(parent_enrich(report.read_text())))
    cfg = ROOT / "config/current_research.yaml"
    m = yaml.safe_load(cfg.read_text())
    m["long_short_study"] = dict(
        protocol="config/long_short_v43.yaml",
        entry="scripts/research_long_short_v43.py",
        evidence=str(P.relative_to(ROOT)),
        accounts=72,
        holdout_accessed=False,
        borrow_inventory_verified=False,
        primary_long_only_strategy_changed=False,
        production_approved=False,
    )
    cfg.write_text(yaml.safe_dump(m, sort_keys=False, allow_unicode=True))
    write_json(
        P / "release.json",
        dict(
            report_sha256=digest(report),
            audit_sha256=digest(P / "audit.json"),
            tests=t["tests"],
            holdout_accessed=False,
            accounts=72,
            actual_borrow_inventory_verified=False,
            figures={str(p.relative_to(ROOT)): digest(p) for p in FIG.glob("*.png")},
        ),
    )


if __name__ == "__main__":
    publish()
