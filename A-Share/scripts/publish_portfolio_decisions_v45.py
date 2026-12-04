"""Integrate the portfolio study into the one report without a version appendix."""

from pathlib import Path
import json
import gzip
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.research_review import digest, checked_file
from fit_rich_factor_study import write_json
from research_portfolio_decisions_v45 import P, ROOT, CFG

MARK = "<!-- portfolio-study: v45 -->"
FIG = ROOT / "docs/figures/portfolio_decisions_v45"
TIES = ROOT / "data/processed/a_share_portfolio_rank_tie_control_v45"
LABELS = {
    "buffer_reference": "原五袖缓冲",
    "economic_rank_ties": "经济价值换股/修订",
    "return_qp": "收益风险成本优化",
    "capacity_qp": "历史容量约束",
    "mpc_flat": "多期/均匀兑现",
    "mpc_decay": "多期/持续性衰减",
}


def table(headers, rows):
    assert all(len(row) == len(headers) for row in rows), "Misaligned report table"
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def figures(c, s):
    FIG.mkdir(parents=True, exist_ok=True)
    font = Path("/tmp/quant-report-font.otf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    colors = plt.get_cmap("tab10")
    for j, model in enumerate(CFG["models"]):
        for k, (v, label) in enumerate(LABELS.items()):
            if v == "buffer_reference":
                folder = ROOT / CFG["reference"] / f"continuous/{model}__strict_long"
            elif v == "economic_rank_ties":
                folder = TIES / f"continuous/{model}__{v}"
            else:
                folder = P / f"continuous/{model}__{v}"
            nav = pd.read_parquet(folder / "nav.parquet")
            wealth = nav.nav / 1e8
            axes[0, j].plot(
                nav.trade_date, wealth, label=label, color=colors(k), lw=1.1
            )
            axes[1, j].plot(
                nav.trade_date,
                (wealth / wealth.cummax() - 1) * 100,
                color=colors(k),
                lw=1,
            )
        axes[0, j].set_title(model.upper() + " · 严格成交净值")
        axes[0, j].legend(fontsize=8, ncol=2)
        axes[1, j].set_title("每日收盘回撤（%）")
        for a in axes[:, j]:
            a.grid(alpha=0.2)
    fig.savefig(FIG / "nav_drawdown.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    x = np.arange(len(LABELS))
    width = 0.36
    for j, model in enumerate(CFG["models"]):
        data = c.loc[c.model.eq(model)].set_index("variant").loc[list(LABELS)]
        offset = (j - 0.5) * width
        for col, values in enumerate([data.annual_turnover, data.mean_gross * 100]):
            bars = axes[col].bar(
                x + offset,
                values,
                width,
                label=model.upper(),
                color=["#3e7ca8", "#d68b47"][j],
            )
            axes[col].bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    for ax in axes:
        ax.set_xticks(x, list(LABELS.values()), rotation=30, ha="right", fontsize=8)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_title("实际年双边换手")
    axes[0].set_ylabel("买卖总金额 / NAV，年化")
    axes[1].set_title("预热后实际股票敞口")
    axes[1].set_ylabel("股票市值 / NAV（%）")
    axes[1].set_ylim(0, 108)
    axes[1].axhline(99, color="gray", ls="--", lw=0.8)
    fig.savefig(FIG / "turnover_exposure.png", dpi=160)
    plt.close(fig)

    bridge = pd.read_csv(P / "cost_bridge.csv")
    bridge = pd.concat(
        [
            bridge.loc[~bridge.variant.eq("economic_swap")],
            pd.read_csv(TIES / "cost_bridge.csv"),
        ],
        ignore_index=True,
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for j, model in enumerate(CFG["models"]):
        data = bridge.loc[bridge.model.eq(model)].set_index("variant").loc[list(LABELS)]
        ids = np.arange(len(data))
        axes[j].bar(
            ids,
            data.annual_gross_accounting_contribution * 100,
            color="#7aa6c2",
            label="成本前账务贡献",
        )
        axes[j].bar(ids, -data.annual_fee_drag * 100, color="#bf5b52", label="税费")
        axes[j].bar(
            ids,
            -data.annual_slippage_drag * 100,
            bottom=-data.annual_fee_drag * 100,
            color="#e4ae58",
            label="滑点/冲击",
        )
        axes[j].plot(
            ids, data.annual_arithmetic_net_return * 100, "ko-", label="净算术年化收益"
        )
        axes[j].set_xticks(
            ids, list(LABELS.values()), rotation=30, ha="right", fontsize=8
        )
        axes[j].set_title(model.upper() + " · 实际持仓路径的损益拆分")
        axes[j].set_ylabel("年化贡献（%），非CAGR")
        axes[j].grid(axis="y", alpha=0.2)
        axes[j].legend(fontsize=8)
    fig.savefig(FIG / "cost_bridge.png", dpi=160)
    plt.close(fig)


def followup():
    folder = ROOT / "data/processed/a_share_portfolio_frequency_control_v45"
    receipt = json.loads((folder / "audit.json").read_text())
    assert receipt["accounts"] == 12 and not receipt["holdout_accessed"]
    checked_file(
        ROOT / "scripts/analyze_frequency_control_v45.py", receipt["source_sha256"]
    )
    checked_file(
        ROOT / "scripts/analyze_portfolio_decisions_v45.py",
        receipt["shared_auditor_sha256"],
    )
    for name, sha in receipt["files"].items():
        checked_file(folder / name, sha)
    d = pd.read_csv(folder / "continuous_results.csv")
    rows = [
        [
            r.model.upper(),
            f"{r.sharpe:.3f}",
            f"{r.cagr:.2%}",
            f"{r.mean_gross:.1%}",
            f"{r.annual_turnover:.2f}",
        ]
        for r in d.itertuples(index=False)
    ]
    diagnostics = pd.read_csv(P / "calibration_resolution.csv")
    curve = [
        [
            r.model.upper(),
            f"{r.median_top200_max_tie_fraction:.0%}",
            f"{r.median_top400_curve_spread_bps:.2f}",
            f"{r.median_top400_curve_iqr_bps:.2f}",
        ]
        for r in diagnostics.itertuples(index=False)
    ]
    c = pd.read_csv(P / "continuous_results.csv")
    cap = []
    for model in CFG["models"]:
        r = c.loc[c.model.eq(model)].set_index("variant")
        cap.append(
            [
                model.upper(),
                *[
                    f"{r.loc[v,'forecast_net_capacity_exceedance_fraction']:.1%}"
                    for v in ["capacity_qp", "mpc_flat", "mpc_decay"]
                ],
            ]
        )
    fixed = pd.read_csv(TIES / "continuous_results.csv")
    old = pd.read_csv(P / "continuous_results.csv")
    tie_rows = []
    for model in CFG["models"]:
        before = old.loc[old.model.eq(model) & old.variant.eq("economic_swap")].iloc[0]
        after = fixed.loc[fixed.model.eq(model)].iloc[0]
        tie_rows.append(
            [
                model.upper(),
                f"{before.sharpe:.3f}",
                f"{after.sharpe:.3f}",
                f"{after.mean_gross:.1%}",
                f"{after.annual_turnover:.2f}",
            ]
        )
    tie_section = (
        """### 9.5 实现修订：收益并列时沿用模型排名

源码复核发现，旧经济换股在补空位时按校准收益、证券代码排序；校准收益并列时会丢弃已有模型排名。修订仅把并列择序改为原模型顺序，所有收益、风险、成本公式不变，另跑12个账户，旧结果不覆盖。上方主比较已使用修订版本。

"""
        + table(
            ["模型", "旧择序Sharpe/诊断", "修订Sharpe", "实际敞口", "年双边换手"],
            tie_rows,
        )
        + """

该修订的正确性来自保留既定排序规则，不以收益是否提高判断。它不改变QP或多期优化，也不能把全部退化归因于这一处实现问题。

"""
    )
    uncertainty = pd.read_csv(P / "paired_uncertainty.csv")
    ci = uncertainty.loc[uncertainty.variant.eq("daily_equal")]
    uncertainty_table = table(
        ["模型", "每日等权相对原参照的Sharpe变化", "描述性95%重采样区间"],
        [
            [
                r.model.upper(),
                f"{r.observed_delta_sharpe:+.4f}",
                f"[{r.lower95:+.4f},{r.upper95:+.4f}]",
            ]
            for r in ci.itertuples(index=False)
        ],
    )
    return (
        (
            """### 9.4 补充诊断：维护目标、校准平台与账户净额

![实际持仓路径的成本与净收益拆分](docs/figures/portfolio_decisions_v45/cost_bridge.png)

上图是现有持仓路径的账务拆分，不是免成本重新运行的策略；可以看到节省的交易成本没有补足持仓收益贡献的下降。

发现优化组敞口接近98%、旧参照约87%后，追加12个每日等权缓冲账户，保持原排名与名额，只改变目标维护频率。这是结果驱动的后续诊断，不是独立预注册验证；持股退出规则与QP仍有差异，不能解释为纯配权因果效应。

"""
            + table(["模型", "每日等权 Sharpe", "CAGR", "实际敞口", "年双边换手"], rows)
            + """

"""
            + uncertainty_table
            + """

采用20日循环分块、1000次配对重采样、seed42；区间只描述固定路径的不确定性，未纠正多重比较和历史反复选型，不构成独立显著性证明。

现有收益校准也存在可观察的信息压缩：前200候选中最大校准收益的并列比例、前400候选的收益极差及四分位差如下，均为逐日统计的中位数。

"""
            + table(
                ["模型", "前200最大值并列比例", "前400收益极差/bp", "前400四分位差/bp"],
                curve,
            )
            + """

分箱与单调校准在高分端形成平台，排序差异未完全进入优化目标，风险和成本可能主导候选间的权重。它不是数据泄露或必然的实现错误，也不能据此断言线性外推一定更好；需要后续训练期连续校准的配对消融。

此外，各袖分别规划时，虚拟买卖成本未在优化内完全净额化。在可比较的候选股票日，分袖规划合并后的净变动（资金缩放与整数取整前）超过单股共享预测容量的比例为：

"""
            + table(["模型", "单期容量组", "多期均匀组", "多期衰减组"], cap)
            + """

这是预测规划层的局部约束局限，不是实际成交越量：物理账户逐笔共享真实窗口5%上限，独立复算通过。进入主策略前，应联合优化账户净订单，或先分配共享容量；不能把分袖可行写成账户可同时成交。

五项主要优化降低换手、增加投资预算达成率，但没有系统超过原缓冲的净Sharpe；每日等权维护仅有约0.008的小幅一致改善。原只多缓冲保留为历史参照，新增求解器作为研究平台。原参照约87%的实际敞口也没有达到近满仓目标；当前没有同时满足预算、低换手和系统性Sharpe改善的正式升级方案。优先待检验的是高分端收益校准、相对参考组合的风险约束，以及五袖净额化，不继续凭更复杂的公式声称策略已升级。

"""
        )
        + tie_section
    )


def section(c, s):
    rows = []
    risks = []
    conclusions = []
    for model in CFG["models"]:
        base = c.loc[c.model.eq(model) & c.variant.eq("buffer_reference")].iloc[0]
        for v, label in LABELS.items():
            r = c.loc[c.model.eq(model) & c.variant.eq(v)].iloc[0]
            folds = s.loc[s.model.eq(model) & s.variant.eq(v)].sharpe
            rows.append(
                [
                    model.upper(),
                    label,
                    f"{r.sharpe:.3f}",
                    f"{r.cagr:.2%}",
                    f"{r.calmar:.3f}",
                    f"{r.max_drawdown:.2%}",
                    f"{folds.median():.3f} [{folds.min():.3f},{folds.max():.3f}]",
                ]
            )
            if v != "buffer_reference":
                risks.append(
                    [
                        model.upper(),
                        label,
                        f"{r.mean_gross:.1%}",
                        f"{r.annual_turnover:.2f}",
                        f"{r.mean_names:.0f} / {r.mean_effective_names:.0f}",
                        f"{int(r.solver_retries)} / {int(r.solver_fallbacks)}",
                    ]
                )
        basefold = s.loc[
            s.model.eq(model) & s.variant.eq("buffer_reference")
        ].set_index("fold")
        robust = []
        for variant in LABELS:
            if variant == "buffer_reference":
                continue
            arm = s.loc[s.model.eq(model) & s.variant.eq(variant)].set_index("fold")
            if (arm.sharpe - basefold.sharpe).gt(0).all() and (
                arm.mean_gross - basefold.mean_gross
            ).median() >= -0.02:
                robust.append(variant)
        conclusions.append(
            model.upper()
            + "："
            + (
                "没有新方案同时达到五组 Sharpe 全改善、实际敞口中位数下降不超过2个百分点。"
                if not robust
                else "达到“五组 Sharpe 全改善、敞口中位数下降不超过2个百分点”的方案："
                + "、".join(LABELS[v] for v in robust)
                + "。"
            )
        )
    result = table(
        [
            "模型",
            "持仓方案",
            "连续 Sharpe",
            "CAGR",
            "Calmar",
            "最大回撤",
            "五组 Sharpe 中位数 [最小,最大]",
        ],
        rows,
    )
    risk = table(
        [
            "模型",
            "持仓方案",
            "实际敞口",
            "年双边换手",
            "账面库存数/有效持股数",
            "数值重试 / 回退",
        ],
        risks,
    )
    rho = json.loads((P / "inputs/persistence.json").read_text())["models"]
    return rf"""## 9. 持仓研究：从排名缓冲到经济价值与多期规划

{MARK}

### 9.1 问题与固定对照

上一节已经区分持仓方向与撮合条件。这一轮只多、严格成交，检验组合改进是否在 XGB 和 Ridge 上共同成立；**不通过借券假设、不通过主动空仓提高指标**。首轮登记60个账户，随后针对经济换股的并列择序另跑12个修订账户，并追加12个维护频率诊断；复用12个已审计参照。下表与图使用修订经济版本，旧择序仅保留用于问题定位。2025–2026未新增查看，也未重训股票模型或搜索超参数。

| 方案 | 变动与比较含义 |
|---|---|
| 原五袖缓冲 | 每次200名额、前400保留；复用上一节严格单多账户 |
| 经济价值换股 | 旧仓只有在收益差覆盖双边成本及账户风险增量时才替换；保持等预算名额 |
| 收益风险成本优化 | 使用原有训练期 OOF 收益曲线，将排名转为收益单位，再优化权重；不设预测容量上限 |
| 历史容量约束 | 同上，增加过去20个证券日尾盘成交量20%分位数的5%容量约束 |
| 多期/均匀兑现 | 同一容量、风险和成本，规划剩余1–5日，收益在剩余期限均匀分配 |
| 多期/持续性衰减 | 仅改变未来增量收益的形状，其他与上一行相同 |

QP各组每天新增一个信号袖，并对其余未过期袖用原预测、最新可见风险和持仓重规划，只执行当日一步。原缓冲和换股组每个袖五日刷新；因此它们与QP的比较是策略包对照，不能把变化全部归因于求解器。新方案使用前400候选加原持仓，权重上限为等预算的2倍，账户单股上限2%；持股数不强制等于200。

### 9.2 算法与时序

换股的局部决策使用

$$
\Delta U=\gamma(\widehat\mu_b-\widehat\mu_a-c_b^{{buy}}-c_a^{{sell}})
-\frac{{\lambda}}{{2}}\Delta\mathrm{{Var}}_{{5d}},\qquad \lambda=4.
$$

仅接受正增益替换；换股费用按名义等额槽位近似，尚未逐股校正未成交意图的增量成本，不等于物理持仓的精确交易价值。QP在收益、风险和成本的共同单位下求解

$$
\max_{{w_0,\ldots,w_{{H-1}}}}\sum_{{k=0}}^{{H-1}}
\left[\mu_k^\top w_k-\frac{{\lambda}}{{2}}\mathrm{{Var}}(w_k+w^{{passive}})
-c^{{buy\top}}b_k-c^{{sell\top}}s_k-\sum_i\kappa_i(b_{{i,k}}^2+s_{{i,k}}^2)\right],
\quad w_k=w_{{k-1}}+b_k-s_k.
$$

使用已知市场beta加个股残差的风险近似，收益为原训练OOF校准的五日相对收益。单期目标使用剩余持有天数的风险；多期目标逐日累积，交易成本只随买卖变化计提。规划的线性费用和二次冲击是近似；实际撮合仍逐笔收取历史税费、最低佣金和原有滑点。

先确定容量允许的最大袖预算，再固定为等式优化；全为负的相对收益不能让优化器自由选择现金。卖不掉的旧仓允许暂时超过名义上限，必须保留实际风险。共享实际股票按各袖旧目标比例归属为优化初始状态，只有物理账户拥有股数；这是一种顺序分袖近似，并非五袖全局联合最优。同股的分袖交易成本没有在优化内完全净额化，分袖预测容量也不自动等于账户净单容量；真实成交仍统一受账户5%窗口量约束。规划内各期共用首日可行预算，次日重新估计；被动仓暂按当前权重保持，也没有为未知的后续新信号设置完整终端价值。

流动性估计只用交易日前的尾盘记录，至少5条，否则以滞后ADV的1%估算窗口金额并单独计数。**当天真实尾盘股数、金额、收盘价均不传入规划器**；只交给事后撮合。窗口量采用保守分位数，属于情景容量约束，并不是已证明成交概率为80%。

持续性参数仅取2016–2019已有OOF分数的日期等权AR(1)：XGB $\rho={rho['xgb']['rho']:.4f}$，Ridge $\rho={rho['ridge']['rho']:.4f}$。它是预测持续性的规划代理，不是未来收益衰减的实证证明。信号年龄为 $a$ 时，剩余收益及每日增量为

$$
\mu^{{rem}}=\widehat\mu_5\frac{{\sum_{{j=a}}^4\rho^j}}{{\sum_{{j=0}}^4\rho^j}},\qquad
\mu_k=\mu^{{rem}}\frac{{\rho^k}}{{\sum_{{j=0}}^{{H-1}}\rho^j}},\quad H=5-a.
$$

均匀对照取 $\rho=1$，所有增量相加恰好等于剩余收益，不把重叠五日标签重复相加。新年份沿用相应冻结模型和训练期校准，校准的最后标签可用日必须严格早于切分点；未用测试收益重新估计曲线。

### 9.3 全部结果与机制检查

{result}

![只多组合方案净值与回撤](docs/figures/portfolio_decisions_v45/nav_drawdown.png)

{risk}

“账面库存数”包含尚未清除的归零股份；“有效持股数”为股票仓内归一化权重平方和的倒数，零市值不贡献集中度。早期预检查发现数值收敛不足，保留原尝试后只增加求解重试，并按相同经济参数重跑整轮。规划先固定可达到的预算，实际敞口还受整数股、涨跌停和真实现金影响；两者不能混为一谈。求解回退采用确定性的可行配置，不等于成功求得最优解，出现较多回退的方案不能直接晋级。

![换手与敞口配对检查](docs/figures/portfolio_decisions_v45/turnover_exposure.png)

{chr(10).join(conclusions)}

{followup()}
这里的两百分点敞口筛查只是描述性诊断，不是预注册显著性检验或自动选型规则。晋级不能只看最高Sharpe，还需共同模型改善、相近实际敞口、费用/换手和回撤解释一致。五组测试重叠，不能当独立重复；以上全部为历史研究。公司行动仍沿用参考价再投资代理，并未补成真实分红税和配股经济账本；本轮选择只多隔离了借券和保证金强平缺口。未满足这些要求的方案保留为研究结果，不自动成为生产策略。

"""


def publish():
    if "<!-- report-review: v46 -->" in (ROOT / "PROJECT.md").read_text():
        print("The evidence-led report is maintained by publish_report_review_v46.py")
        return
    audit = json.loads((P / "audit.json").read_text())
    assert audit["new_accounts"] == 60 and not audit["holdout_accessed"]
    checked_file(
        ROOT / "scripts/analyze_portfolio_decisions_v45.py", audit["source_sha256"]
    )
    for folder in [P, ROOT / "data/processed/a_share_portfolio_frequency_control_v45"]:
        quality = pd.read_csv(folder / "price_quality.csv")
        assert quality.outside_daily_range_count.sum() == 0
        assert quality.nontrading_day_fill_count.sum() == 0
        assert json.loads((folder / "lineage_audit.json").read_text())[
            "all_six_batches_match_pre_short_frozen_inputs"
        ]
    for name, sha in audit["files"].items():
        checked_file(P / name, sha)
    price_audit = json.loads((P / "all_case_price_audit.json").read_text())
    assert (
        price_audit["accounts"] == 96
        and price_audit["outside_daily_range_count"] == 0
        and price_audit["nontrading_fills"] == 0
    )
    checked_file(
        ROOT / "scripts/audit_all_portfolio_prices_v45.py", price_audit["source_sha256"]
    )
    c = pd.read_csv(P / "continuous_results.csv")
    s = pd.read_csv(P / "static_results.csv")
    assert len(c) == 12 and len(s) == 60
    tie_audit = json.loads((TIES / "audit.json").read_text())
    for name, sha in tie_audit["files"].items():
        checked_file(TIES / name, sha)
    checked_file(
        ROOT / "scripts/analyze_rank_tie_control_v45.py", tie_audit["source_sha256"]
    )
    c = pd.concat(
        [
            c.loc[~c.variant.eq("economic_swap")],
            pd.read_csv(TIES / "continuous_results.csv"),
        ],
        ignore_index=True,
    )
    s = pd.concat(
        [
            s.loc[~s.variant.eq("economic_swap")],
            pd.read_csv(TIES / "static_results.csv"),
        ],
        ignore_index=True,
    )
    figures(c, s)
    document = ROOT / "PROJECT.md"
    text = document.read_text()
    if MARK not in text:
        backup = P / "previous_report.md.gz"
        if not backup.exists():
            backup.write_bytes(gzip.compress(document.read_bytes(), mtime=0))
        text = text.replace(
            "## 10. 审核、复现与尚未解决的问题", "## 11. 审核、复现与尚未解决的问题"
        )
        text = text.replace(
            "## 9. 从研究问题到当前协议", section(c, s) + "## 10. 从研究问题到当前协议"
        )
    else:
        start = text.index("## 9. 持仓研究：")
        end = text.index("## 10. 从研究问题到当前协议", start)
        text = text[:start] + section(c, s) + text[end:]
    text = text.replace(
        "当前主结果为 **2020–2024 历史研究段的 108 个同口径账户**。",
        "当前结果包含 **2020–2024 的108个方向/撮合账户、60个新增只多组合账户及12个后续诊断账户**。",
    )
    text = text.replace(
        "下一轮若要推进实盘，应先补这些约束，再讨论继续优化历史 Sharpe。",
        "新增组合研究见第9节；进入实盘前仍需补齐这些约束。",
    )
    text = text.replace(
        "当前证据以 [固定协议](config/direction_execution_v44.yaml)、",
        "方向实验以 [方向协议](config/direction_execution_v44.yaml)、新增组合实验以 [组合协议](config/portfolio_decisions_v45.yaml)、",
    )
    if "只多组合更新：" not in text:
        text = text.replace(
            "**这些结果来自哪里？**",
            "**只多组合更新：** 经济换股、容量配仓与多期规划降低了换手，但净Sharpe低于原缓冲；每日等权维护有约0.008的小幅改善；原只多缓冲保留为研究参照，近满仓与净Sharpe改善尚未同时达标。校准平台与分袖净额问题见第9节。\n\n**这些结果来自哪里？**",
        )
    text = text.replace(
        "本轮是**固定信号的交易与方向归因**，不是再次搜索最高 Sharpe。",
        "本阶段分别研究**方向/撮合对照与只多持仓优化**，均冻结股票信号，不以最高回测Sharpe自动选型。",
    )
    text = text.replace(
        "和本地 `data/processed/a_share_direction_execution_v44_final/` 为准。",
        "为准。本地机器归档分别为 `data/processed/a_share_direction_execution_v44_final/`、`data/processed/a_share_portfolio_decisions_v45_final/` 和 `data/processed/a_share_portfolio_frequency_control_v45/`。",
    )
    text = text.replace(
        "60个新增只多组合账户及12个后续诊断账户", "84个新增只多账户（含实现修订与诊断）"
    )
    if "17,201,896" not in text:
        text = text.replace(
            "审核覆盖：",
            "审核覆盖：96个新旧静态/连续账户共17,201,896笔成交的基础价按1分容差通过独立日线区间检查，无零成交日成交和报价回退；",
        )
    document.write_text(text)
    write_json(
        P / "report_receipt.json",
        dict(
            report_sha256=digest(document),
            publisher_sha256=digest(Path(__file__)),
            holdout_accessed=False,
            new_accounts=60,
            references=12,
            figures={p.name: digest(p) for p in FIG.glob("*.png")},
            corrected_economic_accounts=12,
            all_case_price_audit_sha256=digest(P / "all_case_price_audit.json"),
            frequency_diagnostic_accounts=12,
            evidence_sha256={
                str(path.relative_to(ROOT)): digest(path)
                for path in [
                    P / "audit.json",
                    ROOT
                    / "data/processed/a_share_portfolio_frequency_control_v45/audit.json",
                    TIES / "audit.json",
                    P / "calibration_resolution.json",
                    P / "paired_uncertainty.json",
                ]
            },
        ),
    )
    print("Updated one report:", len(text.splitlines()), "lines", flush=True)


if __name__ == "__main__":
    publish()
