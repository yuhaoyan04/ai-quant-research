"""Update the one report while the physical ledger is being reconciled.

No provisional or superseded portfolio performance is published as a result.
"""

import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from quant_research.ingest import ROOT
from quant_research.research_review import digest
from collect_entitlement_calendar_v56 import P
from publish_report_review_v46 import Document

DATA = ROOT / "data/processed/a_share_audited_research_v54"
FITS = ROOT / "data/processed/a_share_end_to_end_v55"
FIG = ROOT / "docs/figures/physical_v56"
NAMES = dict(
    ols="OLS",
    ridge="Ridge",
    lasso="Lasso",
    elasticnet="ElasticNet",
    xgb="XGBoost",
    gbdt="HistGBDT",
    catboost="CatBoost",
    rf="RF",
    extratrees="ExtraTrees",
    rank_equal_direction="方向等权·Rank",
    z_equal_direction="方向等权·Z",
    rank_ic="IC加权·Rank",
    z_ic="IC加权·Z",
)


def figures(core):
    FIG.mkdir(parents=True, exist_ok=True)
    font = Path("/tmp/quant-report-font.otf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    m = pd.read_parquet(
        DATA / "history.parquet", filters=[("instrument_id", "=", "sh.600519")]
    )
    m = m.loc[m.observed_trade].sort_values("trade_date")
    assert m.trade_date.min().year == 2006 and m.trade_date.max().year == 2024
    ev = pd.read_parquet(
        ROOT / "data/a_share_full/adjustment_events.parquet",
        columns=["instrument_id", "effective_date", "backward_adjustment_factor"],
        filters=[
            ("instrument_id", "=", "sh.600519"),
            ("effective_date", "<", "2025-01-01"),
        ],
    )
    ev.effective_date = pd.to_datetime(ev.effective_date).astype("datetime64[ns]")
    vendor = pd.merge_asof(
        m[["trade_date", "close"]],
        ev.sort_values("effective_date"),
        left_on="trade_date",
        right_on="effective_date",
        direction="backward",
    )
    vendor_price = (
        vendor.close
        * vendor.backward_adjustment_factor
        / vendor.backward_adjustment_factor.iloc[-1]
    )
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for ax in axes:
        ax.plot(m.trade_date, m.close, color="#ac8a72", lw=0.85, label="未复权原价")
        ax.plot(
            m.trade_date,
            vendor_price,
            color="#e3ad4e",
            lw=1.2,
            label="供应商因子直接比例复权",
        )
        for i, (_, g) in enumerate(m.groupby("qfq_segment_start_session", sort=False)):
            ax.plot(
                g.trade_date,
                g.close * g.qfq_multiplier,
                color="#256b91",
                lw=1,
                label="公司行动核验后的复权" if i == 0 else None,
            )
        ax.grid(alpha=0.2)
        ax.set_ylabel("元 / 股")
    axes[0].set_title("贵州茅台 2006–2024：原价与两种复权展示")
    axes[0].legend(fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_title("对数轴展示早期尺度；复权曲线不代表实际权益账本净值")
    fig.savefig(FIG / "moutai.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True, layout="constrained")
    names = list(NAMES)
    for ax, label in zip(axes, ["close5d", "open5d"]):
        med, lo, hi = [], [], []
        for name in names:
            v = core.loc[
                core.model.eq(name) & core.label.eq(label), "rank_ic"
            ].to_numpy()
            assert len(v) == 5
            med.append(np.median(v))
            lo.append(v.min())
            hi.append(v.max())
        med, lo, hi = map(np.array, (med, lo, hi))
        ax.errorbar(
            med,
            range(len(names)),
            xerr=[med - lo, hi - med],
            fmt="o",
            capsize=3,
            color="#256b91",
        )
        ax.set_yticks(range(len(names)), [NAMES[n] for n in names])
        ax.set_title(label)
        ax.set_xlabel("日均Rank IC：五切分中位数与最小—最大值")
        ax.grid(axis="x", alpha=0.2)
        ax.axvline(0, color="#909090", lw=0.7)
    axes[0].invert_yaxis()
    fig.savefig(FIG / "model_ic.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    nodes = {
        "raw": (0.23, 0.88, "日线、五分钟、历史状态\n保留历史证券与原始价格"),
        "events": (0.75, 0.88, "公司行动核验\n区分参考价条款与实际股东权益"),
        "xy": (0.23, 0.63, "复权因子与标签\n当日填缺、X/Y处理、成熟日检查"),
        "ledger": (0.75, 0.63, "原价与实际权益事件\n登记、除权、缴款、到账、上市"),
        "model": (0.23, 0.38, "训练与预测\nt日收盘后生成截面得分"),
        "execution": (0.75, 0.38, "目标持仓与t+1成交\n五袖共享现金、费用、容量、滑点"),
        "comparison": (0.23, 0.13, "五切分配对比较\n预测IC与扣费后净值分别评估"),
        "nav": (0.75, 0.13, "逐股、逐袖每日收盘盯市\n核对现金、持股、应收与损益"),
    }
    boxes = {}
    for name, (x, y, label) in nodes.items():
        boxes[name] = ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=11,
            bbox=dict(
                boxstyle="round,pad=.8", facecolor="#edf4f9", edgecolor="#8bb1c9"
            ),
        )
    fig.canvas.draw()
    for a, b in (
        ("raw", "events"),
        ("raw", "xy"),
        ("events", "xy"),
        ("events", "ledger"),
        ("xy", "model"),
        ("model", "execution"),
        ("ledger", "execution"),
        ("execution", "nav"),
        ("nav", "comparison"),
    ):
        x, y, _ = nodes[a]
        u, v, _ = nodes[b]
        ax.annotate(
            "",
            xy=(u, v),
            xytext=(x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#526775",
                lw=1.4,
                patchA=boxes[a].get_bbox_patch(),
                patchB=boxes[b].get_bbox_patch(),
                shrinkA=7,
                shrinkB=7,
            ),
        )
    fig.savefig(FIG / "workflow.png", dpi=170)
    plt.close(fig)


def conditional_results(doc, snapshot):
    """Show the entire checked comparison, without selecting a strategy."""
    if snapshot is None or not (snapshot / "analysis/receipt.json").exists():
        return
    folder = snapshot / "analysis"
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["accounts"] == 638 and not receipt["winner_selected"]
    assert (
        not receipt["holdout_accessed"] and not receipt["primary_performance_accepted"]
    )
    assert receipt["journal_sha256"] == digest(snapshot / "all_matrix_status.json")
    assert receipt["integrity_sha256"] == digest(snapshot / "all_matrix_integrity.json")
    for name, sha in receipt["files"].items():
        assert digest(folder / name) == sha
    core = pd.read_csv(folder / "core_summary.csv")
    pairs = pd.read_csv(folder / "paired_accounts.csv")
    assert len(core) == 26 and core.folds.eq(5).all()
    doc.add(
        "## 7. 已对账的只多条件回测\n\n"
        "以下结果来自2020–2024反复研究区间，使用原价权益账本、交易费与模型执行偏差，尚未作为最终策略封板。红利为投资者特定税项之前的口径；开盘容量仍依赖前述代理假设。Sharpe的无风险利率取0、按252交易日年化，CAGR按实际日历跨度年化，Calmar为CAGR除以最大回撤。五切分有重叠，范围不是独立样本的置信区间。"
    )
    models = list(NAMES)
    fig, axes = plt.subplots(1, 3, figsize=(14, 7), sharey=True, layout="constrained")
    for ax, metric, label, scale in zip(
        axes,
        ("sharpe", "cagr", "calmar"),
        ("Sharpe", "CAGR（%）", "Calmar"),
        (1, 100, 1),
    ):
        for target, offset, color in (
            ("close5d", -0.13, "#b76328"),
            ("open5d", 0.13, "#24738a"),
        ):
            g = core.loc[core.label.eq(target)].set_index("model").loc[models]
            mid = g[metric + "_median"].to_numpy() * scale
            low = g[metric + "_min"].to_numpy() * scale
            high = g[metric + "_max"].to_numpy() * scale
            ax.errorbar(
                mid,
                np.arange(len(models)) + offset,
                xerr=[mid - low, high - mid],
                fmt="o",
                markersize=4,
                capsize=2,
                color=color,
                label=target,
            )
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=0.2)
        ax.axvline(0, color="#8c969e", lw=0.8)
    axes[0].set_yticks(np.arange(len(models)), [NAMES[m] for m in models])
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=9)
    fig.savefig(FIG / "conditional_core_performance.png", dpi=170)
    plt.close(fig)
    doc.figures += 1
    doc.add(
        f"![图 {doc.figures} 条件回测指标](docs/figures/physical_v56/conditional_core_performance.png)\n\n"
        f"*图 {doc.figures}　只多核心对照：点为五切分中位数，横线为最小—最大值。两个标签分别训练和回放；图示不代表未见留出期或实盘收益。*"
    )
    rows = []
    for model in models:
        data = core.loc[core.model.eq(model)].set_index("label")
        cells = [NAMES[model]]
        for target in ("close5d", "open5d"):
            g = data.loc[target]
            cells.append(
                f"{g.sharpe_median:.3f} / {g.cagr_median:.2%} / {g.calmar_median:.3f}"
            )
        cells.append(
            " / ".join(
                f"{data.loc[t].mean_gross_median:.1%}" for t in ("close5d", "open5d")
            )
        )
        rows.append(cells)
    doc.table(
        "核心条件回测：各指标分别取五切分中位数，范围见图。仓位为建仓20个交易日之后的平均已投比例的中位数；收益计算仍包含完整建仓过程。",
        [
            "方法",
            "close5d：Sharpe / CAGR / Calmar",
            "open5d：Sharpe / CAGR / Calmar",
            "已投比例：close / open",
        ],
        rows,
    )
    doc.add(
        "核心对照的Sharpe中位数均低于1，尚未达到此前1.5或2的研究目标。IC更高也未必对应更好的扣费后净值，不能把排序指标当成策略收益；这里没有据单个最高值自动选定模型。"
    )
    display = {
        "x": ("X处理", {"raw": "原值", "z": "截面Z"}),
        "y": ("Y处理", {"raw": "原收益", "z": "截面Z", "rank": "截面排名"}),
        "training": (
            "训练窗口",
            {
                f"{r}_{m}m": f"{label}·{m}月"
                for r, label in (
                    ("expanding", "扩展"),
                    ("rolling5", "滚动5年"),
                    ("rolling8", "滚动8年"),
                )
                for m in (1, 3, 6)
            },
        ),
        "portfolio": (
            "权重",
            {
                f"{w}_risk{r:g}": f"{label}" + ("+风险扣分" if r else "")
                for w, label in (
                    ("equal", "等权"),
                    ("rank_tilt", "排名倾斜"),
                    ("z_softmax", "Z-softmax"),
                    ("inverse_vol", "排名/波动率"),
                )
                for r in (0, 0.65)
            },
        ),
        "liquidity": (
            "流动性",
            {f"adv_{v:g}": f"成交额门槛{v / 1e4:g}万元" for v in (2e7, 5e7, 1e8)},
        ),
    }
    table = []
    for group, (title, variants) in display.items():
        for name, label in variants.items():
            g = pairs.loc[pairs.group.eq(group) & pairs.variant.eq(name)]
            assert len(g) == 20
            cells = [title, label]
            for model in ("ridge", "xgb"):
                a = g.loc[g.model.eq(model), "delta_sharpe"]
                assert len(a) == 10
                cells.append(f"{a.median():+.3f} [{a.min():+.3f}, {a.max():+.3f}]")
            cells += [
                f"{g.delta_annual_turnover.median():+.2f}",
                f"{g.delta_sharpe.gt(1e-9).sum()}/20",
            ]
            table.append(cells)
    doc.table(
        "逐项替换后的配对变化。每个模型列合并两个标签×五切分，共10个匹配场景，显示ΔSharpe中位数[最小,最大]；换手列为20场景的年换手变化中位数。正值表示高于相同标签、模型、切分的静态RankX/Y减中位数/等权对照。场景并非相互独立，等权重复控制只验证实现一致。",
        ["模块", "替换项", "Ridge ΔSharpe", "XGB ΔSharpe", "Δ年换手", "Sharpe改善数"],
        table,
    )
    doc.add(
        "本轮可以支持的结论：\n\n"
        "- **X/Y：** 更高的预测IC没有稳定转化为净Sharpe；不能仅凭IC把Y改成排名。\n"
        "- **训练：** 扩展1月/3月与5年滚动窗口，在20个配对场景中均未超过静态对照；本轮没有观察到频繁重训的优势。\n"
        "- **持仓：** 风险扣分降低了换手，但Sharpe改善有时段差异。单独排名倾斜在20场景中均降低Sharpe，不能预设提高高分股票权重就更赚钱。\n"
        "- **流动性：** 一亿元成交额门槛在20场景中均降低Sharpe，并提高换手。此处只改持仓候选层、没有为新股票池重训模型，不能据此断言流动性过滤无效。\n\n"
        "完整逐标签、逐模型和逐切分表保存在当前快照的analysis目录。8个树深案例只有2020单截点，不混入五切分结论。以上是条件研究现象，下一阶段仍须验证更贴合成本与成交约束的持仓设计；不据这批反复研究数据宣称稳定独立alpha。"
    )


def main(*, replay_root=None, terminal_correction=False):
    replay_root = (
        replay_root or ROOT / "data/processed/a_share_physical_replays_v57_working"
    )
    active = replay_root / "active_snapshot.json"
    snapshot_root = (
        Path(json.loads(active.read_text())["path"]) if active.exists() else None
    )
    accepted = json.loads((P / "fit_acceptance.json").read_text())
    assert accepted["fits_checked"] == 958 and not accepted["holdout_outcomes_accessed"]
    all_fits = pd.read_csv(FITS / "core_model_results.csv")
    core = all_fits.loc[all_fits.group.eq("core")]
    assert len(core) == 130
    figures(core)
    doc = Document()
    doc.add(r"""# A股截面选股：从因子预测到实际权益账本

<!-- end-to-end-study: v56 -->

> 更新：2026-12-05。以原价实际权益账户为准；完成范围与条件结果见正文。最终策略尚未封板，2025–2026不新增查看收益。

## 1. 研究什么，目前确认了什么

用每日收盘后可得的因子预测下一交易日起的五日收益，再把截面分数转成1亿元组合。分别研究close5d与open5d，比较输入、标签、模型、训练窗口、权重与执行约束。

当前完成958组拟合，全部通过训练成熟日、purge、保存预测复算和训练期因子权重检查。**正IC只说明排序能力，不等于扣费后策略收益。** 主回测使用未复权价格与实际股东权益；回放核对及条件结果见后文，尚未选定最终策略。
""")
    doc.figures += 1
    doc.add(
        f"![图 {doc.figures} 研究与账户流程](docs/figures/physical_v56/workflow.png)\n\n*图 {doc.figures}　从数据到收益的两条线：复权价格用于因子与标签，实际成交和权益按原价记账，最后汇总为同一账户净值。t日信号只能用于下一交易日下单。*"
    )
    doc.add(r"""## 2. 数据：来源、范围与质量

日线OHLC、股数、金额、换手、估值和历史状态来自BaoStock及公开归档；分钟线来自OpenFinMind、StockChina-Minute、neigezhu及免费补档。保留退市股，按历史证券标识连接，不拿今天的股票名单筛过去。分钟与逐笔按北京时间合成五分钟柱，时间戳表示柱终点。
""")
    doc.table(
        "当前研究数据。2006–2009用于预热，不计入策略评估；更晚原始归档保持隔离。",
        ["内容", "范围 / 数量", "用途"],
        [
            ["历史日线", "2006–2024 / 13,913,692行", "原价、状态、公司行动、长窗预热"],
            [
                "日频研究表",
                "2010–2024 / 12,445,477行",
                "61个核验因子、六个收益标签、隔夜/日内分量",
            ],
            ["模型候选", "11,447,127行", "按当时状态筛选，不按未来标签是否缺失筛选"],
            ["五分钟", "原始柱 + 不可变日级调整映射", "近收盘端点、VWAP和成交容量"],
        ],
    )
    doc.add(
        r"""已修正000018在2013-06-21的日线错价，并贯穿复权、因子与标签。北交所股数保持真实整数，80股/368元的VWAP是4.60元；北交所因历史ST状态不足，当前不进入模型候选。日分钟成交量的小偏差允许保留，零量延续报价不当成可成交VWAP。

**财务时点假设：** 历史PE/PB/PS等按约定信任供应商已处理available date。原文件没有逐值公告日和修订版本，这部分尚不是独立PIT证明。

### 2.1 复权用于X与Y，实际权益用于回测

只有真实实施日期与条款能解释参考价变化时，才连接复权序列；普通开盘跳空保留。价格连接使用除权除息日，现金到账使用派息日，不能把两个日期混为一谈。当前确认41,919个非单位连接，其中包括477个补充公告修订。未确认变化保留标记并断段，不能从价差反推分红或送股。

设前次真实收盘为C，现金条款为D，送转为b，配股为r、认购价为K，先核对参考价：

$$
P^{\mathrm{ref}}=\frac{C-D+rK}{1+b+r},\qquad q=\frac{P^{\mathrm{ref}}}{C}.
$$

注意：此处参考价条款可能是总股本摊薄口径。它适合核验交易所参考价，**不能直接作为实际到账股数**。日线和同日分钟四价使用同一已核验倍率；成交股数、成交金额不缩放。
"""
    )
    doc.figures += 1
    doc.add(
        f"![图 {doc.figures} 茅台完整研究期价格](docs/figures/physical_v56/moutai.png)\n\n*图 {doc.figures}　茅台2006–2024全研究期。原价与复权尺度差异明显；两条复权曲线接近时无需人为制造差别。它们是因子与标签的价格尺度，不是含现金的账户净值。*"
    )
    doc.add(r"""### 2.2 主回测：按实际权益记账一次

登记日收盘的实际持股确定权益；除权日确认应收股息和送转股请求权；现金在披露派息日收盘后变为可用资金，送转股满足披露的上市和到账条件后才可卖。卖掉原股不抹去已获得的应收。重整转增须区分原股东和债权人，不能都当成免费送股。

配股按已选规则：在最后缴款交易日、开盘订单前，用当时可用现金按权益比例认购；资金不足时各笔按比例分配，未认购部分如实保留摊薄损失。付款先形成认购款资产，除权后按原价计新增锁定股，上市后才可卖；不能未付款就免费加股，也不再额外扣一遍“放弃配股损失”。

未复权价格下，每日收盘净值为：

$$
V_d=\mathrm{Cash}_d+\sum_i Q_{i,d}C_{i,d}+\mathrm{CashClaim}_d+\sum_i B_{i,d}C_{i,d}+\mathrm{SubscriptionDeposit}_d.
$$

Q为实际持股、B为尚未可卖的送转/已认购新股，空头义务以负数计；SubscriptionDeposit为除权前按成本计的认购款资产。股息到账只在应收和现金之间转移，红股上市只在锁定股和可卖股之间转移，这两步本身不产生收益。
""")
    offer_pairs = P / "rights_offer_review/paired_announcements.json"
    if offer_pairs.exists():
        offers = json.loads(offer_pairs.read_text())
        assert offers["issues"] == 37 and offers["successful_pdf_downloads"] == 74
        assert offers["issuer_zero_subscription_fee_statements"] == 37
        assert offers["unconditional_success_statements"] == 37
        assert not offers["holdout_accessed"]
        for pair in offers["records"]:
            for name in ("initial_offer", "result_announcement"):
                row = pair[name]
                assert row["notice_date"] < "2025-01-01"
                receipt = json.loads(
                    (
                        offer_pairs.parent / "pdf" / f"{row['article_id']}.json"
                    ).read_text()
                )
                assert digest(ROOT / receipt["pdf_path"]) == receipt["sha256"]
                assert digest(ROOT / receipt["text_path"]) == receipt["text_sha256"]
        doc.add(
            "研究期37次配股已补齐74份发行前后公告：均有实际发行成功和免收认购佣金、过户费、印花税等发行费用的明确条款，当前这些事件的零认购费用有公告依据。发行前公告用于认购决定，事后成功公告仅用于核对结果。检索未出现额外未匹配的发行公告，但不据此声称全市场绝无遗漏；失败退款和借券配股义务仍未完成建模。零碎配股权无法还原逐户循环进位，按不足一股向下取整近似。"
        )
    withdrawal_file = P / "withdrawn_distribution_schedules.json"
    if withdrawal_file.exists():
        withdrawal = json.loads(withdrawal_file.read_text())
        assert not withdrawal["holdout_accessed"]
        doc.add(
            "已核验的撤销案例：永泰能源原定2024年8月23日登记、26日派息，在登记日前已公告推迟，最终改为11月14日登记、15日实际派息。8月不调整价格、不确认股息，11月按实际持股计一次；已有日频数据对此处理正确，修订仅清除权益队列中的旧日程。配股比例改为对原始每十股条款作精确十进制除法，避免2.8÷10的浮点误差使1000股的额度从280股误算成279股。"
        )
    examples = json.loads((P / "real_distribution_examples.json").read_text())[
        "examples"
    ]
    e = next(x for x in examples if x["code"] == "sh.600000")
    doc.table(
        "真实样本：浦发银行2010年，登记日持有1000股，原价18.50元，初始18500元；每股现金0.15元、送股0.3股。数据来自BaoStock实施记录，净值按原价独立复算。",
        [
            "日期",
            "原价收盘",
            "可卖股数",
            "锁定股市值",
            "应收现金",
            "已到现金",
            "总净值",
        ],
        [
            [
                r["trade_date"],
                f'{r["raw_close"]:.2f}',
                r["tradeable_shares"],
                f'{r["locked_stock_value"]:.0f}',
                f'{r["cash_receivable"]:.0f}',
                f'{r["cash"]:.0f}',
                f'{r["nav"]:.0f}',
            ]
            for r in e["path"]
        ],
    )
    doc.add(
        r"""6月10日除权后，1000股原股之外有300股锁定权益和150元应收；6月11日1300股均可卖；6月18日150元才进入现金。另一个已核对样本为茅台2024-06-19：1000股不变，现金增加30,876元。

配股例子为天齐锂业2019年：登记日持1000股，可按每股8.75元认购300股，付2625元。缴款截至12月24日，12月26日除权，2020年1月3日新股上市。股东额度是每10股配3股；参考价采用的每10股实际发行2.934456股，不能拿来减少股东认购额度。

一条已通过独立复核的实际策略账本也触发了资金不足：2020-03-27的002884配股，额度3540股、价格7.71元，缴款前可用现金777.46元。实际认购100股，扣771元、剩现金6.46元，3440股未认购；771元先记为认购款资产，不能从次日交易回款倒借资金把额度补满。

权益日期从BaoStock逐证券年记录、巨潮历史分红表、新浪红股上市表补采并对照。查询范围覆盖全部历史沪深证券，不能仅沿用某个供应商的分红名单：接口返回空记录，不等于公司没有历史分红；遗漏案例须回到公司实施公告补齐。股份到账日不冒充上市日，两者均披露时须都满足才可卖。缺日期或来源冲突的记录进入补证据队列，不假设除权日就能到账。税项暂按投资者特定红利税前口径，不宣称免税；公开资料不能还原逐户零碎股分配，整数股向零取整并记录不足一股的差额。

实施公告还确认了两类供应商差异：华能水电2020年参考价每股扣0.15元，公众股东实际收到0.18元；兖矿能源2021年每股年度分红0.60元加特别分红0.40元，合计1.00元，不能只记年度部分。重复记录的空字段也不能当成数值0覆盖完整记录。修订保留原供应商值与公告证据，价格参考条款不替代到账条款。
"""
    )
    inventory = json.loads((P / "entitlement_inventory.json").read_text())
    registry = json.loads((P / "registry_status.json").read_text())
    doc.table(
        "实际权益资料的核对范围。连接覆盖通过不等于所有重整、换股或借券合同已完成验收。",
        ["检查", "当前状态"],
        [
            ["历史沪深证券查询", "巨潮和新浪各5372只，查询范围包含历史退出证券"],
            [
                "2020–2024已确认参考价连接",
                f"{inventory['recent_reference_connections']:,}条；缺实际权益记录{inventory['recent_status'].get('missing_actual_entitlement', 0)}条",
            ],
            [
                "实施公告逐项覆盖修订",
                f"{registry['primary_actual_distribution_reviews']}个现金/送转条款案例",
            ],
            [
                "回测终验",
                "完成范围见第6节；账本核对不替代特殊事件与可成交条件验收",
            ],
        ],
    )
    doc.add(r"""

## 3. 因子、X处理与Y时间线

当前61个因子涵盖价值、市值、动量、反转、波动、流动性、技术和质量代理。原始值先在信号日候选截面用有限值中位数填缺，全缺补0；保留原始无穷值的排序信息。Y、OHLC和无法确认的公司行动不填补。当前候选源表没有无穷值，模型接口NaN/Inf均为0。
""")
    doc.table(
        "61列活动因子的代表定义。价格动量使用已核验复权价，市值估计使用原价；换手为小数比例，成交额单位为元。所有滚动窗仅向过去取数。",
        ["类别", "代表因子", "公式"],
        [
            [
                "市值",
                "流通市值估计",
                r"$\widehat M_t=C_t^{\mathrm{raw}}\,\mathrm{Volume}_t/\mathrm{Turnover}_t$",
            ],
            [
                "价值",
                "盈利收益率、账面市值比",
                r"$1/\mathrm{PE}_{\mathrm{TTM}},\quad 1/\mathrm{PB}_{\mathrm{MRQ}}$",
            ],
            [
                "质量代理",
                "ROE、净利率代理",
                r"$\mathrm{PB}/\mathrm{PE},\quad \mathrm{PS}/\mathrm{PE}$",
            ],
            ["动量", "20日动量", r"$\widetilde C_t/\widetilde C_{t-20}-1$"],
            ["反转", "5日反转", r"$-(\widetilde C_t/\widetilde C_{t-5}-1)$"],
            ["波动", "20日波动率", r"$\operatorname{std}_{20}(r_t;\mathrm{ddof}=1)$"],
            [
                "技术",
                "20日均线偏离",
                r"$\widetilde C_t/\operatorname{mean}_{20}(\widetilde C)-1$",
            ],
            [
                "流动性",
                "Amihud",
                r"$10^8\operatorname{mean}_{20}(\lvert r_t\rvert/\mathrm{Amount}_t)$",
            ],
        ],
    )
    doc.add(
        r"""上述公式在各自有效定义域内计算：零分母无效，PB/PS须为正。缺失处理仍遵循当日截面规则；质量指标是估值比构造的代理，不冒充逐份财报直接计算的真实ROE。"""
    )
    group_diagnostics = json.loads((P / "factor_ic_group_diagnostics.json").read_text())
    assert (
        group_diagnostics["training_only_groups"]
        and not group_diagnostics["holdout_accessed"]
    )
    doc.figures += 1
    doc.add(
        f"![图 {doc.figures} 训练IC分组诊断](docs/figures/physical_v56/factor_ic_groups.png)\n\n*图 {doc.figures}　每个切分只用训练期绝对IC把61因子分为10组，并按训练IC方向等权打分。图中为各组评分最高10%股票的五日相对收益：五切分中位数及最小—最大范围。先对完整当日池排名，再在有标签的样本上计算均值；这是未扣费、重叠五日标签的诊断，不是可交易净值。*"
    )
    correlations = {
        r["label"]: r["group_monotonic_rank_correlation"]
        for r in group_diagnostics["summary"]
    }
    doc.add(
        f"组号与收益中位数的秩相关分别为close5d {correlations['close5d']:.2f}、open5d {correlations['open5d']:.2f}，未形成稳定单调关系。训练IC更强不能直接保证扣费后的收益更高，因子筛选还需做模型与完整持仓的配对比较。"
    )
    doc.add(r"""

X分别比较原值、RankX、截面Z；Y比较原收益、减截面中位数、截面Z和截面排名。原值的模型缩放只在训练期拟合。Rank采用平均并列秩，Z使用当日候选截面统计量。

$$
\operatorname{RankX}_{i,t}=2\frac{\operatorname{rank}(x_{i,t})-1}{N_t-1}-1,\qquad
Z_{i,t}=\operatorname{clip}\!\left(\frac{x_{i,t}-\bar x_t}{s_t},-3,3\right).
$$

模型预测的是未来收益标签，不是绝对价格。t日收盘后因子对应t+1入场、t+6退出：

$$
y_t^{\mathrm{close5d}}=\frac{\widetilde P_{t+6,14:55}}{\widetilde P_{t+1,14:55}}-1,\qquad
y_t^{\mathrm{open5d}}=\frac{\widetilde O_{t+6}}{\widetilde O_{t+1}}-1.
$$

收盘标签使用五分钟14:55柱收价；尾盘VWAP另保留1d/5d列。开盘标签用官方开盘价。两类标签分别训练，并均保守到t+7才视为成熟；拟合仅使用known_date严格早于训练截止日的样本。

open5d按开盘调仓，但每天仍在正式收盘盯市：昨仓承担昨收到今开的收益，今仓承担今开到今收的收益，另外计入成交偏差、公司行动和费用。首次建仓前的隔夜收益属于零持仓，不能记给新信号。

## 4. 模型实验：已完成的预测结果

五个静态截止年为2020、2021、2022、2023、2024，均向后评估到2024结束；区间有重叠，不能把五组当成五份独立证据。另比较扩展、5/8年滚动训练及1/3/6月更新，参数预先固定，不做大规模搜索。全部2020–2024均为反复使用的研究数据。

四个无参数统计基线用训练期日均Spearman IC确定方向或权重，绝不使用测试期IC：

$$
\bar I_j=\frac{1}{T_j}\sum_{t\in\mathcal T_j}\operatorname{Spearman}(x_{j,t},y_t),\qquad
w_j^{\mathrm{equal}}=\frac{\operatorname{sign}(\bar I_j)}{\sum_k\lvert\operatorname{sign}(\bar I_k)\rvert},\qquad
w_j^{\mathrm{IC}}=\frac{\bar I_j}{\sum_k\lvert\bar I_k\rvert}.
$$

分别对RankX和Z因子加权。日截面样本等权、不同日期也等权；线性模型截距不惩罚。下表使用主对照RankX、Y减中位数，均按同一成熟边界切分。
""")

    def fmt(values):
        v = np.asarray(values)
        return f"{np.median(v):.4f} [{v.min():.4f}, {v.max():.4f}]"

    doc.table(
        "预测结果：五切分的日均Rank IC中位数 [最小, 最大]。这是因子排序能力，不是扣费后回测收益。",
        ["模型", "close5d", "open5d"],
        [
            [
                NAMES[name],
                *[
                    fmt(core.loc[core.model.eq(name) & core.label.eq(label), "rank_ic"])
                    for label in ("close5d", "open5d")
                ],
            ]
            for name in NAMES
        ],
    )
    doc.figures += 1
    doc.add(
        f"![图 {doc.figures} 五切分模型IC比较](docs/figures/physical_v56/model_ic.png)\n\n*图 {doc.figures}　点为五切分IC中位数，横线为最小至最大值。区间宽说明时段依赖更强；不能仅凭IC高就选定最终持仓方案。*"
    )
    recipes = [
        ("主对照：RankX / Y减中位数", "rank", "median"),
        ("仅换X：原值（线性训练期缩放）", "raw", "median"),
        ("仅换X：截面Z", "z", "median"),
        ("仅换Y：原收益", "rank", "raw"),
        ("仅换Y：截面Z", "rank", "z"),
        ("仅换Y：截面排名", "rank", "rank"),
    ]
    xy_rows = []
    for title, x, y in recipes:
        row = [title]
        for model in ("ridge", "xgb"):
            for label in ("close5d", "open5d"):
                v = all_fits.loc[
                    all_fits.model.eq(model)
                    & all_fits.label.eq(label)
                    & all_fits.x.eq(x)
                    & all_fits.y.eq(y),
                    "rank_ic",
                ]
                assert len(v) == 5
                row.append(fmt(v))
        xy_rows.append(row)
    doc.table(
        "X/Y配对对照：每行只替换一项，其余拟合设置相同；仍为五切分Rank IC中位数 [最小, 最大]。",
        ["替换设置", "Ridge·close5d", "Ridge·open5d", "XGB·close5d", "XGB·open5d"],
        xy_rows,
    )
    doc.add(
        "预处理会改变不同模型的排序能力，不能预设对所有模型都有效。该表只支持预测层面的比较；最终X/Y选型还要在同一实际权益账本中比较扣费后的收益和换手。"
    )
    doc.table(
        "固定模型参数。树深对照只预设少数档位，未按结果反复搜索。",
        ["模型", "主要设置"],
        [
            ["OLS / Ridge", "MSE；Ridge归一化惩罚0.01"],
            ["Lasso / ElasticNet", "α=2e−5 / 4e−5；ElasticNet L1比例0.5；KKT误差<1e−8"],
            [
                "XGBoost",
                "300树，深5，学习率0.035，min_child_weight=256，subsample=0.75，colsample=0.8，L2=100",
            ],
            [
                "HistGBDT",
                "240轮，深6，31叶，学习率0.04，叶最少256，L2=1，无内部随机验证/早停",
            ],
            [
                "CatBoost",
                "240轮，深6，学习率0.04，L2=100，Bernoulli采样0.75，RMSE，无验证集早停",
            ],
            [
                "RF / ExtraTrees",
                "128树，深12，叶最少256，特征比例0.5，bootstrap样本比例0.10",
            ],
        ],
    )
    accounting_status = (
        "摘牌日期、登记日前撤销的分红日程和配股比例精度修订已接入；当前实际权益账户正在重新回放审核。"
        if terminal_correction
        else "13类方法×close5d/open5d×五切分的130个核心账户，均通过现金、持股、应收、实际配股、每日损益和五袖合计的独立复核。"
    )
    if terminal_correction and snapshot_root is not None:
        core_journal = snapshot_root / "core_matrix_status.json"
        if core_journal.exists():
            progress = json.loads(core_journal.read_text())
            if (
                progress["finished"] == 130
                and progress["status_counts"].get(
                    "ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE"
                )
                == 130
            ):
                accounting_status = (
                    "当前130个核心账户已全部回放并通过现金、持股、权益及终值复核。"
                )
                stale_path = snapshot_root / "stale_inventory_review.json"
                if stale_path.exists():
                    stale = json.loads(stale_path.read_text())
                    if stale["candidates"] == 0:
                        accounting_status += f"另外核查的{stale['audited_accounts_inspected']}个账户，期末陈旧报价持仓没有留下候选异常。"
    doc.add(
        rf"""X/Y、训练窗口和持仓设置的实际权益配对结果见第7节；单截点树深探索不作为五切分证据。最终模型与组合尚未选定。

## 5. 持仓与成交：固定协议及对照设置

基础方案为五个目标袖、共享真实资金和净库存，每天刷新一袖；每袖选前200名、原成员留至400名，股数变化10%内不调。200名不是整个账户的持股上限，五袖合并后的数量可以更多。五日是预测与刷新周期，缓冲和未成交余量可能使个股持有超过五日，不强制先卖再买制造换手。权重比较等权、排名倾斜、Z-softmax和逆波动，另比较风险扣分与历史成交额门槛。

对只多组合，在每袖已选股票集合$S$内计算$u_i=(\operatorname{{rank}}(s_i)-1)/\max(1,N-1)$，$N=|S|$。$z_i$也在该集合内用总体标准差计算，标准差为0时取0。四种目标权重为：

$$
w_i=\frac{{a_i}}{{\sum_{{j\in S}} a_j}},\qquad
a_i=\begin{{cases}}
1 & \text{{等权}},\\
0.5+u_i & \text{{排名倾斜}},\\
\exp\!\left(\operatorname{{clip}}(z_i,-3,3)\right) & \text{{Z-softmax}},\\
\dfrac{{0.5+u_i}}{{\max(0.005,\sigma_i)}} & \text{{逆波动}}.
\end{{cases}}
$$

$\sigma_i$为当时已知的历史波动率。刷新时先分配$0.99V/5$的目标预算，再校核全账户资金；目标权重不等于每次都能全额成交的实际权重。

先按已知状态剔除ST、退市、停牌、新股和不满足资格者，再形成目标。成交失败不事后换成另一只好成交的股票；未完成目标继续维护。只多为主，只空和多空须另披露借券假设，不与可直接落地的只多结果混称。

尾盘按14:45已知参考下单，在14:50–14:55真实VWAP上加入不利半价差和平方根冲击，受真实窗口量与涨跌停约束。开盘以官方价为基准叠加不利执行成本，属于条件成交模型；使用首五分钟成交量的5%作为竞价容量代理，不能证明真实竞价量，另列首柱VWAP敏感性。开盘订单先预留已知上限价格与费用，不用同一竞价中卖出的回款或事后节省的资金追加买单。

印花税、过户费及交易所费用按历史日期维护，净经纪佣金使用固定合同假设；费用按实际成交子单计，买入T+1限制、部分成交与剩余仓位均入账。空头暂按条件借券、年费8%、卖出款冻结及额外100%现金保证金，不代表历史真实可借券量。

## 6. 验收状态与下一步

已通过：Data54公司行动和六标签复算；958组模型成熟边界与预测复算；新权益账本的单元边界案例；浦发、茅台和天齐配股真实原价例子。{accounting_status}已有公告档案和Data54哈希也重新核验一致。

638组只多模块对照包含前述130组核心账户，另外比较X/Y处理、训练窗口、权重、风险扣分和流动性门槛；特殊重整、换股、失败配股及空头合同条件继续补证。账户算术通过不代表全部公司行动和可实施条件均已终验。**下文若展示只多对照，均为明确执行假设下的研究结果；尚未验收的情景不混称实盘结果，最终策略仍未封板。**

本项目曾查看部分历史留出结果，不能称为从未看过的独立验证；当前仍严格隔离2025–2026，不因研究结果不理想而提前打开。
"""
    )
    if terminal_correction:
        doc.add(
            "**终值修订：** 300090、300156、300362原先已有禁止新增买入日期，但摘牌日为空。现按公司公告补齐；日期精度仍按下一交易日可用，不将供应商入库时间当作已证明的公告公开时间。财务退市多头按事先固定的保守情景归零，不代表法律权益或退市板块残值必为零；换股合并不能照搬归零。已知归零的持股也不能再以旧价格抬高调仓资金基数。"
        )
    if active.exists():
        assert snapshot_root.resolve().is_relative_to(ROOT / "data/processed")
        paired_file = snapshot_root / "terminal_correction_paired_core.csv"
        if terminal_correction and paired_file.exists():
            paired = pd.read_csv(paired_file)
            assert len(paired) == 130
            doc.table(
                "终值修订影响：相同模型、信号和执行参数下，修订后减修订前的指标差值；65个账户/标签的中位数及最小—最大值。此表仅检查修补影响，不用来选择策略。",
                ["标签", "Sharpe变化", "CAGR变化（百分点）"],
                [
                    [
                        label,
                        fmt(paired.loc[paired.label.eq(label), "delta_sharpe"]),
                        fmt(paired.loc[paired.label.eq(label), "delta_cagr"] * 100),
                    ]
                    for label in ("close5d", "open5d")
                ],
            )
            doc.add(
                "这次修订的指标变化很小；它修复了业务完整性，不能据此解释此前较大的回撤或宣称获得了高Sharpe。完整策略仍须完成同口径的模块对照。"
            )
        status_file = snapshot_root / "all_matrix_status.json"
        if status_file.exists():
            status = json.loads(status_file.read_text())
            assert (
                not status["holdout_accessed"]
                and not status["primary_performance_accepted"]
            )
            passed = status["status_counts"].get(
                "ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE", 0
            )
            remaining = (
                "剩余账户继续运行。"
                if status["finished"] < status["planned"]
                else "本轮账户尝试已结束，需复核项仍保留在队列。"
            )
            doc.add(
                f"**模块对照进度：** 已完成{status['finished']}/{status['planned']}个账户尝试，其中{passed}个通过账户算术审核、{status['finished'] - passed}个需要补证或排查。{remaining}此处不据通过数量宣布最终绩效封板。"
            )
            integrity_path = snapshot_root / "all_matrix_integrity.json"
            stale_path = snapshot_root / "stale_inventory_review.json"
            if integrity_path.exists() and stale_path.exists():
                integrity = json.loads(integrity_path.read_text())
                stale = json.loads(stale_path.read_text())
                assert integrity["journal_sha256"] == digest(status_file)
                assert integrity["accounts_checked"] == status["planned"]
                assert stale["audited_accounts_inspected"] == status["planned"]
                assert not integrity["primary_performance_accepted"]
                doc.add(
                    f"整批完整性复核：{integrity['accounts_checked']}个账户与固定方案、输入快照及独立审核记录逐一对应，共核对{integrity['parquet_hashes_checked']}个账本文件哈希；期末陈旧报价持仓检查留下{stale['candidates']}条待核查记录。该检查不替代公司行动与可成交条件的业务验收。"
                )
    conditional_results(doc, snapshot_root)
    archive = P / "provenance/PROJECT_before_physical_ledger.md"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        shutil.copy2(ROOT / "PROJECT.md", archive)
    (ROOT / "PROJECT.md").write_text("\n\n".join(doc.parts) + "\n")
    print(
        "Single report updated",
        doc.tables,
        "tables",
        doc.figures,
        "figures",
        flush=True,
    )


if __name__ == "__main__":
    main()
