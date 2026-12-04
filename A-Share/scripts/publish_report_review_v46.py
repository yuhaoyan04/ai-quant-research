"""Build the one readable report from evidence, with captions and display LaTeX."""

import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

P = ROOT / "data/processed/a_share_report_review_v46"
FIG = ROOT / "docs/figures/report_review_v46"
V44 = ROOT / "data/processed/a_share_direction_execution_v44_final"
V45 = ROOT / "data/processed/a_share_portfolio_decisions_v45_final"
TIES = ROOT / "data/processed/a_share_portfolio_rank_tie_control_v45"
LABELS = dict(
    reference="RankX / Y减中位数",
    x_raw_train_scale="X原值+训练期缩放",
    x_zscore="X截面Z / ±3",
    y_raw="Y原始收益",
    y_rank="Y截面排名",
    y_zscore="Y截面Z / ±3",
)
PORT = dict(
    buffer_reference="五袖排名缓冲",
    economic_rank_ties="经济换股",
    return_qp="收益风险成本QP",
    capacity_qp="加入历史容量",
    mpc_flat="多期/均匀",
    mpc_decay="多期/衰减",
)


def verify_receipt(path, filename):
    obj = json.loads((path / filename).read_text())
    assert not obj["holdout_accessed"]
    for name, sha in obj.get("files", {}).items():
        assert digest(path / name) == sha
    return obj


class Document:
    def __init__(self):
        self.parts, self.tables, self.figures = [], 0, 0

    def add(self, text):
        self.parts.append(text.strip())

    def table(self, caption, headers, rows):
        self.tables += 1
        assert all(len(r) == len(headers) for r in rows)
        self.add(
            f"**表 {self.tables}　{caption}**\n\n"
            + "\n".join(
                [
                    "| " + " | ".join(headers) + " |",
                    "| " + " | ".join(["---"] * len(headers)) + " |",
                    *["| " + " | ".join(map(str, r)) + " |" for r in rows],
                ]
            )
        )

    def figure(self, filename, caption):
        self.figures += 1
        self.add(
            f"![图 {self.figures} {caption}](docs/figures/report_review_v46/{filename})\n\n"
            f"*图 {self.figures}　{caption}*"
        )


def figures(pre, continuous, portfolio):
    FIG.mkdir(parents=True, exist_ok=True)
    font = Path("/tmp/quant-report-font.otf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    # Explicit stages keep the decision-time arrow separate from retrospective fills.
    fig, ax = plt.subplots(figsize=(13, 4.6), layout="constrained")
    ax.axis("off")
    boxes = [
        (0.02, 0.66, "公开原始行情\n日线 + 分钟 + 状态"),
        (0.28, 0.66, "数据审核与复权\n公司行动证据 / 异常隔离"),
        (0.55, 0.66, "t日收盘后\n资格筛选 → 因子 → X处理"),
        (0.8, 0.66, "冻结模型打分\n预测未来5日相对收益"),
        (0.8, 0.18, "t+1交易前\n五袖目标 → 净订单"),
        (0.55, 0.18, "开盘/尾盘事后撮合\n价格 / 成交量 / 税费 / 限制"),
        (0.28, 0.18, "每日官方收盘\n现金、持仓与NAV盯市"),
        (0.02, 0.18, "标签成熟后才可训练\n五切分 + 逐条purge"),
    ]
    for x, y, label in boxes:
        ax.text(
            x + 0.09,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=.65", fc="#edf4fa", ec="#4c7596"),
            transform=ax.transAxes,
        )
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]:
        x, y, _ = boxes[a]
        xx, yy, _ = boxes[b]
        if y == yy:
            direction = 1 if xx > x else -1
            start = (x + 0.09 + 0.105 * direction, y)
            end = (xx + 0.09 - 0.105 * direction, yy)
        else:
            start = (x + 0.09, y - 0.12)
            end = (xx + 0.09, yy + 0.12)
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color="#416581", lw=1.5),
        )
    fig.savefig(FIG / "flow.png", dpi=170)
    plt.close(fig)
    m = pd.read_parquet(P / "moutai_full_research_history.parquet").sort_values(
        "trade_date"
    )
    assert str(m.trade_date.min())[
        :10
    ] == "2006-01-04" and m.trade_date.max() < pd.Timestamp("2025-01-01")
    scale = np.exp(m.qfq_log_scale - m.qfq_log_scale.iloc[-1])
    vendor = (
        m.close * m.backward_adjustment_factor / m.backward_adjustment_factor.iloc[-1]
    )
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.7), layout="constrained", sharex=True)
    for ax in axes:
        ax.plot(m.trade_date, m.close, label="原始收盘价", color="#aaa097", lw=0.9)
        ax.plot(
            m.trade_date,
            m.close * scale,
            label="参考价连续化前复权（含除权息）",
            color="#286a9b",
            lw=1,
        )
        ax.plot(
            m.trade_date,
            vendor,
            label="供应商因子复权（本地记录2010年起）",
            color="#c07829",
            ls="--",
            lw=0.8,
            alpha=0.8,
        )
        ax.grid(alpha=0.2)
        ax.set_ylabel("元 / 股（统一2024-12-31尺度）")
    axes[0].set_title("贵州茅台 · 2006–2024全研究期：原价与复权价")
    axes[0].legend(fontsize=9, loc="upper left")
    axes[1].set_yscale("log")
    axes[1].set_title("对数纵轴：看清早期历史的尺度差异；虚线与蓝线基本重合")
    fig.savefig(FIG / "moutai_full_history.png", dpi=180)
    plt.close(fig)
    write_json(
        P / "moutai_figure_receipt.json",
        dict(
            start=str(m.trade_date.min())[:10],
            end=str(m.trade_date.max())[:10],
            rows=len(m),
            first_raw=float(m.close.iloc[0]),
            first_adjusted=float((m.close * scale).iloc[0]),
            anchor="2024-12-31",
            holdout_accessed=False,
            source_sha256=digest(P / "moutai_full_research_history.parquet"),
        ),
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout="constrained", sharey=True)
    for ax, model in zip(axes, ["ridge", "xgb"]):
        for j, r in enumerate(LABELS):
            a = pre.loc[(pre.model == model) & (pre.recipe == r), "mean_rank_ic"]
            ax.plot([a.min(), a.max()], [j, j], color="#8ca8bf", lw=2)
            ax.scatter(a.median(), j, color="#235f8c", s=35)
        ax.set_yticks(range(len(LABELS)), list(LABELS.values()), fontsize=9)
        ax.set_title(model.upper() + "：五组Rank IC")
        ax.set_xlabel("点为中位数，线为最小–最大")
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.savefig(FIG / "preprocessing.png", dpi=175)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained", sharex=True)
    for j, model in enumerate(["xgb", "ridge"]):
        for variant, label, color in [
            ("strict_long", "只多", "#be783b"),
            ("strict_long_short", "多空 / 假设可借券", "#28739e"),
        ]:
            f = pd.read_parquet(V44 / f"continuous/{model}__{variant}/nav.parquet")
            assert pd.to_datetime(f.trade_date).max() < pd.Timestamp("2025-01-01")
            nav = f.nav / 1e8
            axes[0, j].plot(f.trade_date, nav, label=label, color=color, lw=1.1)
            axes[1, j].plot(
                f.trade_date, (nav / nav.cummax() - 1) * 100, color=color, lw=1
            )
        axes[0, j].set_title(model.upper() + " · 冻结旧链的条件结果")
        axes[0, j].legend(fontsize=9)
        axes[0, j].set_ylabel("净值")
        axes[1, j].set_ylabel("回撤（%）")
        for ax in axes[:, j]:
            ax.grid(alpha=0.2)
    fig.savefig(FIG / "nav.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained", sharey=True)
    for ax, model in zip(axes, ["xgb", "ridge"]):
        a = (
            portfolio.loc[portfolio.model.eq(model)]
            .set_index("variant")
            .loc[list(PORT)]
        )
        bars = ax.barh(np.arange(len(PORT)), a.sharpe, color="#4a829f", height=0.65)
        ax.set_yticks(np.arange(len(PORT)), list(PORT.values()), fontsize=9)
        for bar, r in zip(bars, a.itertuples()):
            ax.text(
                bar.get_width() + 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{r.sharpe:.3f} / 换手{r.annual_turnover:.1f}",
                va="center",
                fontsize=8,
            )
        ax.set_title(model.upper() + " · 降换手与净收益的取舍")
        ax.set_xlabel("连续Sharpe；标注年双边换手（倍）")
        ax.set_xlim(0, 1.3)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    fig.savefig(FIG / "portfolio.png", dpi=175)
    plt.close(fig)


def publish():
    audit = verify_receipt(P, "adjustment_audit.json")
    status = verify_receipt(P, "trade_status_audit.json")
    assert status["promotion_passed"] is False
    pre = pd.read_csv(P / "preprocessing/fold_results.csv")
    assert len(pre) == 60 and pre.groupby(["model", "recipe"]).size().eq(5).all()
    timing = ROOT / "data/processed/a_share_execution_timeline_v47"
    tm = json.loads((timing / "manifest.json").read_text())
    daily_manifest = json.loads((timing / "daily_manifest.json").read_text())
    assert tm["verified_vwap5d_all_signal_trade_rows"] and not tm["production_approved"]
    assert (
        daily_manifest["rows"] == tm["rows"]
        and not daily_manifest["feature_values_changed"]
    )
    coverage = pd.read_csv(timing / "coverage.csv").sum(numeric_only=True)
    continuous = pd.read_csv(V44 / "continuous_results.csv")
    static = pd.read_csv(V44 / "static_results.csv")
    portfolio = pd.read_csv(V45 / "continuous_results.csv")
    portfolio = pd.concat(
        [
            portfolio.loc[~portfolio.variant.eq("economic_swap")],
            pd.read_csv(TIES / "continuous_results.csv"),
        ],
        ignore_index=True,
    )
    figures(pre, continuous, portfolio)
    d = Document()
    d.add("""# A股截面选股：从数据到交易的研究

<!-- report: unified_v44 -->
<!-- portfolio-study: v45 -->
<!-- report-review: v46 -->

> 更新：2026-12-04。研究正文只维护这一份；图表、公式与实验回执对应。茅台图止于2024，2025–2026不新增策略评估。

## 1. 先看结论

每天收盘后用当时可知的因子给股票排序，下一交易日尾盘交易。研究重点是：预测能力能否经过组合、费用和成交约束，变成稳定的净收益。

目前建成了日线/分钟数据链、261列候选因子、61列参考输入、五组时序切分和逐笔账户。冻结旧链下，只多Sharpe约0.9，多空约2.2–2.4；多空依赖“全部目标股票可借券”的强假设，不能称为已可部署的收益。

**本次审核没有通过最终数据准入。** 发现交易状态错标会跳过真实成交日，进而造成假复权。旧净值与新增预处理诊断均保留作条件研究，不能当作数据已全部修复后的最终业绩。
""")
    d.figure(
        "flow.png",
        "处理顺序与决策时间。模型先打分、随后提交订单；真实窗口量只用于事后撮合，标签成熟后才能回流训练。",
    )
    d.add(
        """## 2. 数据：两张表各做什么

### 2.1 来源、规模与缺档

只使用免费公开源，按证券日保留来源、哈希和修复记录。证券身份保持稳定，包含退市历史，不能拿今天的上市名单回填过去。"""
    )
    d.table(
        "两层数据与研究边界；行数分母不同，不互相解释为覆盖率。",
        ["层级", "范围 / 规模", "用途"],
        [
            [
                "原始日线归档",
                "2006-01-04至2026-11-25；16,428,911行（既有元数据）",
                "OHLC、昨收、股数、金额、换手、状态、估值",
            ],
            [
                "修订研究日线",
                "2010-01-04至2024-12-31；12,445,477行",
                "因子、对齐标签、研究输入",
            ],
            [
                "合资格模型输入",
                "11,447,126行；1d/5d有效标签11,361,229 / 11,298,247行",
                "不按未来标签是否缺失筛预测股票池",
            ],
            [
                "五分钟表",
                "与日线按证券、交易日、调整段关联",
                "尾盘标签、成交量与滑点模拟",
            ],
        ],
    )
    d.table(
        "公开行情拼接顺序；下载限频、退避重试、断点续传，失败改用替代源。",
        ["信息", "主要来源", "统一处理"],
        [
            [
                "日线 / 估值 / 状态 / 复权因子",
                "BaoStock及其公开归档",
                "原始价格保留，估值不伪造公告日期",
            ],
            [
                "早期分钟",
                "OpenFinMind、StockChina-Minute/微盛公开档",
                "2006–2009覆盖不足，仅日线预热，不进主研究",
            ],
            [
                "2010年后分钟",
                "neigezhu；yuanbosz、suncong、通达信等补档",
                "一分钟或逐笔聚合到五分钟",
            ],
            [
                "后续归档续传",
                "ModelScope公开逐笔、CryUshio等",
                "不代表本轮查看其2025–2026收益",
            ],
        ],
    )
    d.add(
        """北京时间，柱时间记窗口终点：开盘集合竞价并入09:35，收盘竞价并入15:00。股数统一为股、金额为元；检查唯一键、正价格、OHLC顺序、窗口成交、调整段。日分钟总量的小偏差允许保留，零成交延续报价不能冒充成交VWAP。

**已经修过的错误：** 北交所80股/368元不能取整成100股；`sz.000018`在2013-06-21的收盘9.92修为10.03，并重建主训练链。下面的新状态缺陷说明，修过一个错价不等于其他记录全部正确。

**财务可用日：** 按此前约定，假设供应商历史估值已处理available date后直接使用。文件没有逐值公告日和修订版本，所以PE/PB/PS的点时正确性仍是假设，不能写成独立验证通过。

### 2.2 新发现：状态与成交记录矛盾
"""
    )
    d.table(
        "2010–2024状态复核。五个证券日有源分钟成交佐证；其中四条后续旧复权链接需要改正。",
        ["证券 / 日期", "问题", "当前处置"],
        [
            [
                "光一退 / 2023-06-20",
                "有成交，却标无交易；次日把4.56→0.88当调整",
                "分钟确认当日收盘0.88；应保留当日−80.70%跌幅",
            ],
            [
                "sh.600647、sh.600766、sz.002087 / 2024-06-13",
                "真实成交被跳过，后续昨收与旧收盘不一致",
                "分钟佐证；对应次日倍率恢复1",
            ],
            [
                "sh.603133 / 2024-06-13",
                "有成交，却标无交易",
                "分钟佐证；恢复成交日仍需传导到资格和因子",
            ],
            [
                "凯赛 / 2023-06-15",
                "日线55.53，源分钟末价约55.58",
                "源间冲突未解，隔离，不擅自选一边",
            ],
        ],
    )
    d.add(
        f"本轮扫描得到 **{status['conflict_days']}个状态矛盾证券日、{status['minute_corroborated_days']}个获分钟佐证、{status['changed_old_adjustment_links']}条后续假调整链接**。修正建议与来源哈希单独归档，未覆盖冻结数据。新版本仍须重建资格、日/分钟复权、因子、标签和账户，才可重新验收。"
    )
    d.add(r"""## 3. 除息与复权：哪些变化应该调整

### 3.1 不用开盘跳空推断公司行动

原始成交价已经反映除权息。复权是将历史价格放到可比尺度；不再从原价扣一次股息。原始收盘记为C，当日昨收参考记为P：普通日P等于前次真实收盘；除权息日P由公司行动改变。开盘价由交易形成，与P是两个量。

只有连续真实成交链成立时，参考价法才使用下面的日比例。a为截至当时的锚定日，同日全部日线/分钟OHLC乘同一A，股数与金额保持原始单位。

$$
q_d=\frac{P_d}{C_{d-1}},\qquad
S_d=-\sum_{u\le d}\log q_u,\qquad
A_d^{(a)}=\exp(S_d-S_a),\qquad
\widetilde p_d=A_d^{(a)}p_d.
$$

**普通低开不会被平滑：** 茅台2020-02-03开盘985元，前收/参考价1052.80元，开盘跳空−6.44%，但q仍为1。全市场审计中167,866个绝对幅度超过5%的普通开盘跳空保留。这个检查证明“没用开盘价调整”，不能单独证明所有公司行动正确。

### 3.2 用公告核对真实分红和转增
""")
    d.table(
        "真实公司行动计算例子；公告核对经济事件，参考价还需考虑分币取整。",
        ["事件", "已披露条款", "参考价 / 计算"],
        [
            [
                "茅台2024-06-19",
                "每股现金30.876元",
                "参考价1490.62元（分币取整）",
            ],
            ["鑫铂2022-03-29", "每10股转增2股、派3元", "参考价51.82元（分币取整）"],
            ["茅台普通低开日", "没有参考价变化", "倍率为1，市场下跌完整保留"],
        ],
    )
    d.add(
        "核验来源：[茅台实施公告](https://www.moutaichina.com/eportal/attachDir/mtgf/2024/06/2024061210531834730.pdf)、[鑫铂实施公告](https://static.cninfo.com.cn/finalpage/2022-03-22/1212632906.PDF)、[BaoStock复权说明](https://www.baostock.com/helpdocs/pdf/BaoStock%E5%A4%8D%E6%9D%83%E5%9B%A0%E5%AD%90%E7%AE%80%E4%BB%8B.pdf)。原公告及文件哈希在本地证据目录；这里仅保留与计算直接有关的来源。"
    )
    d.add(r"""$$
P_{\mathrm{Moutai}}=1521.50-30.876=1490.624\approx1490.62,\qquad
P_{\mathrm{Xinbo}}=\frac{62.48-0.30}{1.2}\approx51.82.
$$""")
    d.figure(
        "moutai_full_history.png",
        "茅台2006-01-04至2024-12-31全研究期。上图为线性轴，下图为对数轴；供应商本地因子从2010年起。原价与复权价差异清楚，供应商前复权与参考价连续化基本重合，不存在再扣一次股息的第三层处理。",
    )
    d.add(
        r"""图中统一锚到2024年末只为展示；特征计算取信号日可知的滚动尺度，价格比须处于同证券同调整段。不能拿未来锚定后的绝对价格当作历史特征。

**这是价格收益连续化代理，尚不是真实股息账本。** 茅台该日收盘1501元，参考价法与一股股票收到现金后的收益分别是：

$$
r^{proxy}=\frac{1501}{1490.62}-1\approx0.6964\%,\qquad
r^{cash}=\frac{1501+30.876}{1521.50}-1\approx0.6820\%.
$$

两者不同。配股认购资金、股息税、真实派发日、空头权益补偿尚未完整入账；不能把比例代理称为精确总收益。

### 3.3 全量证据到哪一步
"""
    )
    d.table(
        "2006–2024参考价变化审计，共42,288条。供应商因子与日线同源，一致性不等于公告独立核验。",
        ["证据类别", "条数", "含义"],
        [
            ["供应商因子有变且比例对齐", "36,581", "通过同源交叉核对"],
            ["缺可比较的因子记录", "5,690", "早期及部分北交所档案缺失，不直接判为错价"],
            [
                "有因子、但参考变化未直接匹配",
                "16",
                "混有真实分红、状态错标及源间冲突，不能一刀切",
            ],
            ["小额参考差异", "1", "即便只有一分钱，也不自动授权复权"],
        ],
    )
    d.add(
        "本地因子表2010年才开始，连续链的因子可核对覆盖率约82.01%。鑫铂是真实事件但本地因子漏记，海通2020-11-27的现金分红与本地因子比例不符；另29条只有供应商因子跳变、参考价未变，均保留待核。新增证据门控要求成交链无疑点，且公告或事件因子支持调整；否则隔离/断段。它尚未替换旧链，不能盲信任一来源。"
    )
    d.add(
        """## 4. 因子与X/Y处理：逐项用实验说话

### 4.1 候选池与当前输入

261列是候选库；冻结参考模型实际输入61列，完整清单见[因子配置](config/final_factor_columns_v32.yaml)。没有把缺少点时财报的数据包装成已实现的财务因子。"""
    )
    d.table(
        "61列参考输入的类别与代表；完整定义在因子目录，正文保留能解释信号的例子。",
        ["类别 / 列数", "代表", "直观定义"],
        [
            ["动量12 / 反转6", "20日动量、短期反转", "区间复权价格比减1；反转取相反数"],
            [
                "风险10 / 市场关系3",
                "60日波动、残差波动",
                "历史日收益波动、剔除市场关系后的波动",
            ],
            [
                "流动性10 / 技术8",
                "成交金额均值、均线偏离",
                "历史金额平均；当前价相对移动均线",
            ],
            [
                "市值4 / 价值4 / 质量代理4",
                "流通市值、EP、账面回报代理",
                "股价×流通股；估值倍数倒数及其组合",
            ],
        ],
    )
    d.add(r"""### 4.2 固定的缺失处理与待比较的尺度处理

先按信号日可知信息筛资格，再在该日候选截面补NaN：有限值中位数；全缺失则补0。原始正负无穷保留顺序，不填成中位数；本次61列原输入未发现无穷值。NaN填补是用户固定协议，尚无同口径“最优填补法”的结论。

RankX用平均并列名次映射到[-1,1]，常数截面为0。Z-score用同日总体标准差，零标准差置0，再截到±3；原值对照仅加训练期日期等权尺度缩放，避免单位主导Ridge惩罚。

$$
R_t(x_i)=\frac{2(\operatorname{rank}_{avg}(x_i)-1)}{n_t-1}-1,\qquad
Z_t(x_i)=\operatorname{clip}\!\left(\frac{x_i-\overline x_t}{s_t},-3,3\right).
$$

### 4.3 新增配对对照：60组，只改一个变量

同61列、同成熟训练行、同参数和日期权重。2模型×5切分×6种处理，15组复用已核验预测、45组新拟合；均不打开2025–2026。评价始终对原始未来5日收益，不能拿不同尺度Y的MSE直接比较。**这批诊断仍基于冻结旧数据，受第2节状态缺陷影响。**
""")

    def icrows(recipes):
        rows = []
        for r in recipes:
            vals = []
            for model in ["ridge", "xgb"]:
                a = pre.loc[(pre.model == model) & (pre.recipe == r), "mean_rank_ic"]
                vals.append(f"{a.median():.4f} [{a.min():.4f}, {a.max():.4f}]")
            rows.append([LABELS[r], *vals])
        return rows

    d.table(
        "X尺度对照，Y均为5日收益减截面中位数；日Rank IC的五组中位数[最小,最大]。",
        ["X处理", "Ridge", "XGB"],
        icrows(["reference", "x_raw_train_scale", "x_zscore"]),
    )
    d.table(
        "Y目标对照，X均为RankX；目标变换只用于已成熟训练日。指标口径同上。",
        ["Y处理", "Ridge", "XGB"],
        icrows(["reference", "y_raw", "y_rank", "y_zscore"]),
    )
    d.figure(
        "preprocessing.png",
        "X/Y对照的全部五切分范围。只展示原模型预测Rank IC，未混入风险调整；重叠测试窗的范围不是置信区间。",
    )
    d.table(
        "以2020切分的完整2020–2024预测为例：高/低预测十分位的平均未来5日收益，非可交易年化收益。",
        ["模型 / Y", "Rank IC", "最高组", "最低组"],
        [
            [
                f"{m.upper()} / {LABELS[r]}",
                f"{a.mean_rank_ic:.4f}",
                f"{a.mean_top_decile_5d:.3%}",
                f"{a.mean_bottom_decile_5d:.3%}",
            ]
            for m in ["ridge", "xgb"]
            for r in ["reference", "y_rank", "y_zscore"]
            for a in pre.loc[
                (pre.fold == 2020) & (pre.model == m) & (pre.recipe == r)
            ].itertuples()
        ],
    )
    better = []
    for m in ["ridge", "xgb"]:
        med = pre.loc[pre.model.eq(m)].groupby("recipe").mean_rank_ic.median()
        better.append(m.upper() + "的中位数最高为" + LABELS[med.idxmax()])
    d.add(
        "结论："
        + "；".join(better)
        + "。IC与高分组收益不是同一目标；新增Y方案尚未重新走组合/费用回测，不据此自动更换参考策略。RankX保留为已跑完整账户的参照，不再声称它已全面优于其他处理。"
    )
    d.add(r"""## 5. 标签与时序：先有因子，再入场

### 5.1 统一时钟：5日必须到t+6

尾盘近似收盘是14:50–14:55的一根五分钟柱，不是最后十分钟。Close取该柱末价，VWAP取窗口真实成交金额/股数；零成交时VWAP缺失，不编造可交易标签。Open1d/5d及Close1d/5d也保留供后续对照。

信号日t收盘后获得X，t+1尾盘入场，t+1+h尾盘退出。用相同调整尺度计算：

$$
\mathcal W=(14{:}50,14{:}55],\qquad
W_d=\frac{\mathrm{Amount}_{d,\mathcal W}}{\mathrm{Shares}_{d,\mathcal W}},\qquad
y^{(h)}_{i,t}=\frac{A_{t+1+h}W_{i,t+1+h}}{A_{t+1}W_{i,t+1}}-1.
$$

例如周一收盘因子，对应周二尾盘买入到周三尾盘卖出的1d收益。当天完整成交窗口用于事后模拟；周二14:49下单时不能知道周二完整VWAP。标签在退出的下一交易日才允许训练。
""")
    d.table(
        "同一信号t的两种5日目标；全部按市场交易日推进，不能按个股有记录的行数移动。",
        ["目标", "计划入场", "计划退出", "保守训练可用日"],
        [
            ["Close5d：14:55柱末价", "t+1尾盘", "t+6尾盘", "t+7"],
            ["VWAP5d：14:50–14:55真实成交均价", "t+1尾盘", "t+6尾盘", "t+7"],
            ["Open5d：日线正式开盘价", "t+1开盘", "t+6开盘", "t+7"],
        ],
    )
    example = json.loads((timing / "label_example.json").read_text())
    d.table(
        "茅台实际样本：2024-01-02收盘信号，01-03入场、01-10退出、01-11保守成熟；示例窗口无公司行动。",
        ["标签", "入场基准/元", "退出基准/元", "5日收益"],
        [
            [
                name.upper() + "5d",
                f"{example['prices'][0][name]:.4f}",
                f"{example['prices'][1][name]:.4f}",
                f"{example['labels'][name]:.4%}",
            ]
            for name in ["open", "close", "vwap"]
        ],
    )
    d.add(
        r"""Close5d与VWAP5d都是尾盘目标，价格基准不同。实际尾盘交易仍按窗口VWAP加费用/滑点；不能承诺恰好成交在14:55最后一笔。Open5d是开盘到开盘，若到t+6收盘卖，必须另命名为Open-to-close，不能混用。

日线open是当日第一笔成交价，集合竞价无成交时可来自连续竞价，不能逐行认作09:25价格；[交易所开盘定义](https://investor.szse.cn/knowledge/stock/deal/t20200102_573002.html)说明了这个区别。因此Open标签有数值不等于开盘竞价可成交，严格竞价回测还需逐日核验匹配价、量和状态。

### 5.2 每日净值：旧仓过夜、新仓日内

不直接相加两段按各自净值归一化的收益率。以开盘调仓为例，无公司行动时，严格的金额公式为：

$$
\Delta NAV_d=\sum_i q^{old}_{i,d}(O_{i,d}-C_{i,d-1})
+\sum_i q^{new}_{i,d}(C_{i,d}-O_{i,d})-K_d,\qquad
r_d=\frac{\Delta NAV_d}{NAV_{d-1}}.
$$

旧仓先承担昨收到今开；开盘实际成交后，新股数承担开到今收。K包括手续费和相对开盘基价的成交偏差。初始空仓的隔夜盈亏为0，买入当天仍计开到收的盈亏；最终汇总以全账户昨收净值为分母。

例如开盘前净值100，旧仓过夜赚10，开盘后日内又赚10，则日收益20%；不能把10%与10/110直接相加。五袖各算现金与股票市值，再相加得总净值，不等权平均袖收益。

尾盘模式把日内再拆成“旧仓开盘→成交窗口”和“新仓成交窗口→正式收盘”。新引擎逐日核对四段金额之和与NAV变化完全一致；逐股票、逐批次、逐袖均保留账本。分红/转增只接已核验事件，普通低开不生成现金或股票；现金分红先计应收、到派发日再转现金，配股和税费完整权益账本仍未完成。

### 5.3 切分和purge使用同一个时钟
"""
    )
    d.table(
        "新时序标签全量复算：有效条数与旧标签比较；未填补任何缺失Y。",
        ["标签", "有效行", "与旧值关系"],
        [
            [
                "Open1d / Open5d",
                f"{int(coverage.open1d):,} / {int(coverage.open5d):,}",
                "共同有效行差异0",
            ],
            [
                "Close1d / Close5d",
                f"{int(coverage.close1d):,} / {int(coverage.close5d):,}",
                "共同有效行差异0；移除51,954 / 51,095条无尾盘成交报价",
            ],
            [
                "VWAP1d / VWAP5d",
                f"{int(coverage.vwap1d):,} / {int(coverage.vwap5d):,}",
                "交易信号日的5d与原平台逐行复算一致",
            ],
        ],
    )
    d.add(
        "已按唯一证券日键将6个标签和隔夜/日内分量关联到12,445,477行日频候选表，61列因子原值保持不变；分量与未来标签不进入X白名单。候选表仍被源数据审核门控阻止晋级。日期对齐通过不等于真实分红/配股权益口径已经完全对齐，新引擎与旧标签的权益差异需在新数据版本继续验证。"
    )
    d.table(
        "五组扩展训练/历史测试；每行均要求标签可用日严格早于切分点，训练起点2010。",
        ["切分点", "训练上界", "历史测试"],
        [
            [str(y) + "-01-01", "信号早于切分，1d/5d标签均已成熟", f"{y}–2024"]
            for y in range(2020, 2025)
        ],
    )
    d.add(r"""共同训练队列要求1d/5d都有效，按交易日历检查：

$$
a_h(t)=t+h+2,\qquad t<c,\qquad a_1(t)<c,\quad a_5(t)<c.
$$

这里t+h表示交易日位置；5d队列的边界间隔为lag1+持有5日+次日可用1日，即7个交易日位置，不是只删5行。测试期每只合资格股票均预测，未来标签缺失只影响评分分母。

另跑2020–2024连续年度换模型账户，跨年不重置现金和持仓。五个静态测试相互重叠，中位数和范围是稳定性描述，不是五次独立验证。
""")
    d.add(r"""## 6. 模型：排序能力与最终仓位分开

参考目标为5日VWAP收益减同一成熟训练日的截面中位数；每个日期总拟合权重相同。参数按经验固定，未证明为最优，也未进行搜索。

$$
y^{rel}_{i,t}=y^{(5)}_{i,t}-\operatorname{median}_{j\in\mathcal T_t}y^{(5)}_{j,t},\qquad
\omega_{i,t}=\frac{N}{D n_t},\qquad
\mathcal L=\sum_{t,i}\omega_{i,t}\bigl(f(X_{i,t})-y^{rel}_{i,t}\bigr)^2.
$$
""")
    d.table(
        "固定模型族与关键参数；两类等权/IC基线的方向与权重只能取训练期IC。",
        ["模型", "固定设置"],
        [
            ["方向等权 / IC加权", "训练IC取符号后等权；或按训练平均IC绝对和归一化"],
            ["OLS / Ridge", "均含截距；Ridge惩罚=0.01×拟合权重总和"],
            [
                "Lasso / ElasticNet",
                "alpha=0.00002 / 0.00004；后者l1_ratio=0.5；max_iter=3000",
            ],
            [
                "RF / ExtraTrees",
                "100树、深8、叶最少512、sqrt特征；bootstrap 25%；seed42",
            ],
            [
                "XGBoost参考",
                "300树、深5、lr0.035、min_child_weight256、subsample0.75、colsample0.8、lambda100、hist/max_bin128、seed42",
            ],
        ],
    )
    d.add(r"""冻结账户使用风险调整分数；R表示同日[-1,1]排名，三种波动均只用过去60日：

$$
s_{i,t}=R_t(\widehat y_{i,t})-0.65\,\operatorname{mean}\!\left[R_t(\sigma_{60}),R_t(\sigma^-_{60}),R_t(\sigma^{res}_{60})\right].
$$

**市场头已不控制当前总预算。** 市场头预测截面共同涨跌、决定买多少；股票模型预测相对收益、决定买谁。旧市场头曾导致长期高现金，不能借此证明截面选股好。当前固定99%目标总敞口；0.65风险倾斜和5日持有是冻结参照，尚缺当前口径下的单变量最优性证据。
""")
    d.add(
        """## 7. 持仓：固定到期与缓冲留仓分开

**新时序引擎：** 1亿元分五袖，t日收盘信号只允许在t+1执行；本批仓位的计划退出永久固定为t+6。到期无法卖出就保留真实股数、标记逾期并继续退出，不删除、不重新起算5天。默认买单只在计划入场窗口有效，未成交余量撤销并留档；可设置重试天数，但晚成交仍沿用原到期日。

五袖有独立现金账与股票批次，共享同股票真实窗口5%成交上限；这是保守分账实现，尚未联合净额优化。开盘默认不预借同一场竞价尚未确认的卖出收入。ST/退市等已知状态在提交前检查，T+1、整数股、手续费、真实部分成交继续保留。

**下面的冻结历史参照使用缓冲留仓，不是严格每笔持有5天，旧净值不能改名为新时序业绩。**"""
    )
    d.add(
        """### 7.1 冻结历史参照：五袖缓冲

1亿元分五个逻辑袖，每天刷新一个；信号日排除已知ST/*ST、无交易、退市限制及上市不足30日。买入当时再检查状态和涨跌停。筛选不保证持仓以后不变成异常股，必须保留退出与估值规则。

只多200个目标名额、已有仓前400可保留，10%调整缓冲减少小改单；多空各100名额、各前200保留。跨袖可能重叠，最终股票数不强制等于200。目标股数持续保存，部分成交后保留剩余意图，信号刷新/到期后更新。

组合优化曾尝试：训练OOF分数校准到收益单位，加入风险、双边费用、二次冲击和历史窗口量约束；多期规划每日只执行第一步。收益差不足覆盖成本时不换股。它们与原缓冲存在维护方式差异，比较属于策略包，不是单独证明求解器的因果效应。"""
    )
    d.table(
        "严格只多组合实验的连续结果；收益校准与预测文件均冻结，旧数据缺陷仍适用。",
        [
            "持仓方案",
            "XGB Sharpe",
            "Ridge Sharpe",
            "XGB/ Ridge换手",
            "XGB/ Ridge实际敞口",
        ],
        [
            [
                label,
                *[
                    f'{portfolio.loc[(portfolio.model==m)&(portfolio.variant==r),"sharpe"].iloc[0]:.3f}'
                    for m in ["xgb", "ridge"]
                ],
                " / ".join(
                    f'{portfolio.loc[(portfolio.model==m)&(portfolio.variant==r),"annual_turnover"].iloc[0]:.2f}'
                    for m in ["xgb", "ridge"]
                ),
                " / ".join(
                    f'{portfolio.loc[(portfolio.model==m)&(portfolio.variant==r),"mean_gross"].iloc[0]:.1%}'
                    for m in ["xgb", "ridge"]
                ),
            ]
            for r, label in PORT.items()
        ],
    )
    d.figure(
        "portfolio.png",
        "严格只多组合的换手与Sharpe取舍。更少交易没有自动带来更高净Sharpe，不能只展示省下的费用。",
    )
    d.add(
        "结论：优化器把敞口推近98%、降低换手，却没有共同提高两模型净Sharpe。原因包括高分端校准平台压缩收益差、风险成本主导权重、分袖订单未完全联合净额化。物理成交仍共享5%量上限，但规划层并不保证五袖同时可行；因此暂不晋级复杂优化器。"
    )
    replay = json.loads(
        (
            ROOT
            / "data/processed/a_share_execution_timeline_v47/replay_case/audit.json"
        ).read_text()
    )
    d.add(
        """## 8. 回测：先验证账本，再比较收益

### 8.1 新时序引擎的真实数据接口检查

用预先指定的茅台2024年1月、22个交易日检查接口与账务，不用它选择策略或计算新Sharpe。严格开盘需要09:25集合竞价价格和匹配数量；缺少该数据时不制造成交。09:30–09:35柱量不等于集合竞价量。Open proxy仅为显式情景，不能称真实竞价复现。"""
    )
    d.table(
        "新时序引擎的集成检查；每项均为首日空仓、信号次日执行、逐股票盈亏可对账。",
        ["模式", "成交笔数", "最大逐股PnL对账误差/元", "解释"],
        [
            [
                r["mode"],
                r["fills"],
                f"{r['max_stock_pnl_reconciliation_error']:.2g}",
                (
                    "真实尾盘窗口"
                    if r["mode"] == "tail"
                    else (
                        "无竞价数据，未制造成交"
                        if r["mode"] == "open"
                        else "正式开盘价+过去量预测的条件情景"
                    )
                ),
            ]
            for r in replay["cases"]
        ],
    )
    d.add("""### 8.2 冻结历史账户的成交对照

以下仍描述旧账户，用于解释原结果，不表示已用新到期规则重跑。""")
    d.add(
        """14:45前可知参考价用于目标换算，14:49提交，14:50–14:55窗口用于事后撮合。成交后至当天官方收盘的盈亏也入账，每日按官方收盘盯市。未成交部分不虚构持仓。"""
    )
    d.table(
        "成交层级的配对区别；同模型同切分共享分数与行情。",
        ["机制", "严格", "宽松", "理想"],
        [
            ["基础价格", "有效成交VWAP", "同严格", "VWAP优先，缺失回退已知参考报价"],
            ["窗口数量上限", "真实量5%", "移除", "移除"],
            ["停牌/涨跌停/订单价格保护", "保留", "保留", "移除"],
            ["价差/冲击", "保留", "同公式，超量增加冲击", "置0"],
            ["税费/真实现金/整数股/T+1", "保留", "保留", "保留"],
        ],
    )
    d.add(
        """费用随时点与交易所变化：卖出印花税在2023-08-28由10bp降到5bp；沪深过户费2022-04-29由0.2bp降到0.1bp。另按历史经手/监管费、经纪净费率2.313bp及实际子单最低5元佣金计费，详见[费用配置](config/intraday_backtest.yaml)。

滑点包括半价差、相对滞后ADV的平方根冲击、超过窗口容量的额外冲击；同股累计成交按积分差收费，不能拆单重置低冲击。系数是情景假设，未经自身实盘成交校准，五分钟数据不能复原盘口队列或保证冲击误差。

现金、冻结卖空收入、空头负债分别记账；多空目标49.5%/49.5%，99%总敞口。借券统一8%/年按自然日计提、额外现金保证金100%、假设全部目标可借券。缺真实券源/召回/强平合同，因此“严格”仅指模拟撮合规则。

异常持仓不会直接消失：按约定直接退市多头归零；退市空头保留最后正价格负债；ST退出附加折价。公司行动仍沿用第3节比例代理，尚非真实权益账本。

## 9. 结果：先看完整比较，再谈改善

下表重现冻结旧链的108个账户（18个连续、90个静态），不是本次状态修订后的业绩。连续账户2020–2024不重置，五组统计各自从初始资金运行。现金利息和无风险利率为0；空仓收益为0、Sharpe无定义，不能算作做空赚钱。
"""
    )
    rows = []
    for a in continuous.itertuples():
        folds = static.loc[
            (static.model == a.model) & (static.variant == a.variant), "sharpe"
        ]
        rows.append(
            [
                a.model.upper(),
                {"strict": "严格", "relaxed": "宽松", "ideal": "理想"}[a.execution]
                + "/"
                + {"long": "只多", "short": "只空", "long_short": "多空"}[a.direction],
                f"{a.sharpe:.3f}",
                f"{a.cagr:.2%}",
                f"{a.calmar:.3f}",
                f"{a.max_drawdown:.2%}",
                f"{folds.median():.3f} [{folds.min():.3f},{folds.max():.3f}]",
            ]
        )
    d.table(
        "全部方向×成交结果。多空数字依赖借券假设；尚待新状态/复权链重算。",
        [
            "模型",
            "成交 / 方向",
            "Sharpe",
            "CAGR",
            "Calmar",
            "最大回撤",
            "五组Sharpe中位数[范围]",
        ],
        rows,
    )
    d.figure(
        "nav.png",
        "严格只多与条件多空的连续净值及回撤，截止2024-12-31。当前冻结旧链的历史研究图，不是已修复数据的最终业绩，也不是实盘证明。",
    )
    d.add(r"""$$
\mathrm{Sharpe}=\sqrt{252}\,\frac{\overline r}{s(r)},\qquad
\mathrm{CAGR}=\left(\frac{NAV_T}{NAV_0}\right)^{365.25/\Delta\mathrm{days}}-1,\qquad
\mathrm{Calmar}=\frac{\mathrm{CAGR}}{\mathrm{MaxDrawdown}}.
$$

结论：在这些冻结信号和条件假设下，多空比单腿稳定；复杂只多优化未系统超过原缓冲。严格放宽到理想会同时改变仓位路径和费用，差值不等于纯滑点。正IC不保证正超额收益，更不保证高Sharpe。

## 10. 验收状态与下一步
""")
    d.table(
        "证据边界和晋级条件；失败项先修数据或约束，再讨论更高Sharpe。",
        ["项目", "目前证据", "尚缺什么"],
        [
            [
                "公司行动 / 交易状态",
                "开盘不参与倍率；真实公告抽查；新发现6个状态矛盾日",
                "新版本全链重建、事件证据补齐；当前准入未通过",
            ],
            [
                "X/Y选型",
                "60组固定参数配对诊断，完整展示IC和分组收益",
                "新数据上复核、相同成交框架的净收益检验",
            ],
            [
                "因子数量 / 风险倾斜 / 持有期",
                "61列冻结参照，261列候选；无最优性宣称",
                "当前口径逐项消融，避免拿不同现金策略比较",
            ],
            [
                "成交与账户",
                "旧链96账户17,201,896笔基础价区间检查通过",
                "该检查依赖旧日线状态，不能推翻新发现；需重建后复验",
            ],
            [
                "空头可行性",
                "有借券费用和负债模型",
                "真实历史券源、召回、强平和权益补偿",
            ],
            [
                "独立验证",
                "本轮图表/拟合/结果均截止2024；不新增预留期策略评价",
                "旧项目已看过部分2025–2026，不能再称真正未见",
            ],
        ],
    )
    d.add(
        """审核顺序固定为：**原始源证据 → 状态/价格 → 日与分钟调整 → 因子和标签 → mature-date purge → 模型 → 目标/成交/账本 → 指标**。每一步记录输入、源代码和结果哈希；不能用好看的净值替代数据验收。

本轮检查分区结构时曾意外返回一条2026证券日摘要，已登记，未参与任何图表、拟合、选型或收益分析。所有正式审计和新实验读取均限定2025年前。此前已查看历史留出结果的事实同样保留。

唯一报告为本文；[复现入口与环境](README.md)、[本轮审核协议](config/report_review_v46.yaml)、[方向/成交协议](config/direction_execution_v44.yaml)、[组合实验协议](config/portfolio_decisions_v45.yaml)分别说明如何复现。数据、预测、模型和逐笔账本仅本地保存，公开仓库只含代码、配置、汇总图表。"""
    )
    report = ROOT / "PROJECT.md"
    backup = P / "previous_report.md.gz"
    if not backup.exists():
        backup.write_bytes(gzip.compress(report.read_bytes(), mtime=0))
    report.write_text("\n\n".join(d.parts) + "\n")
    write_json(
        P / "report_receipt.json",
        dict(
            report_sha256=digest(report),
            source_sha256=digest(Path(__file__)),
            tables=d.tables,
            figures=d.figures,
            lines=len(report.read_text().splitlines()),
            holdout_accessed=False,
            production_approved=False,
            evidence={
                str(f.relative_to(ROOT)): digest(f)
                for f in [
                    P / "adjustment_audit.json",
                    P / "trade_status_audit.json",
                    P / "preprocessing/fold_results.csv",
                    V44 / "continuous_results.csv",
                    V44 / "static_results.csv",
                    V45 / "continuous_results.csv",
                    TIES / "continuous_results.csv",
                    timing / "manifest.json",
                    timing / "daily_manifest.json",
                    timing / "replay_case/audit.json",
                ]
            },
            images={str(f.relative_to(ROOT)): digest(f) for f in FIG.glob("*.png")},
        ),
    )
    print(
        "Published",
        d.tables,
        "tables,",
        d.figures,
        "figures;",
        len(report.read_text().splitlines()),
        "lines",
    )


if __name__ == "__main__":
    if "<!-- audited-data: v49 -->" in (ROOT / "PROJECT.md").read_text():
        raise SystemExit("Current report uses audited v49 data; legacy publisher cannot overwrite it")
    publish()
