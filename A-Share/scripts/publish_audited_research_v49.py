"""Publish one concise report only after data and fresh accounts pass acceptance."""

import json
from concurrent.futures import ThreadPoolExecutor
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
from publish_report_review_v46 import Document

P = ROOT / "data/processed/a_share_audited_research_v49"
FIG = ROOT / "docs/figures/audited_research_v49"


class Report(Document):
    def add(self, text):
        text = text.strip()
        if text.startswith("$$") and text.endswith("$$"):
            text = "$$\n" + text[2:-2].strip() + "\n$$"
        super().add(text)

    def figure(self, filename, caption):
        self.figures += 1
        self.add(
            f"![图 {self.figures} {caption}](docs/figures/audited_research_v49/{filename})\n\n*图 {self.figures}　{caption}*"
        )


def summary(a, percent=False):
    a = np.asarray(a, float)
    fmt = (lambda x: f"{100*x:.2f}%") if percent else (lambda x: f"{x:.3f}")
    return f"{fmt(np.median(a))}（{fmt(np.min(a))}～{fmt(np.max(a))}）"


def figures_and_ic():
    FIG.mkdir(parents=True, exist_ok=True)
    font = Path("/tmp/quant-report-font.otf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(12.5, 3.6), layout="constrained")
    ax.axis("off")
    stages = [
        "免费公开行情\n日线 / 五分钟 / 公告",
        "证据审核\n状态 → 公司行动 → 调整段",
        "t日收盘后\n因子 → 缺失填补 → RankX",
        "冻结模型打分\n排名及风险后处理",
        "t+1尾盘\n五袖目标 → 受约束成交",
        "每日官方收盘\n持仓 + 现金 → NAV",
    ]
    for j, label in enumerate(stages):
        col, row = (j, 0) if j < 3 else (5 - j, 1)
        x, y = 0.17 + 0.33 * col, 0.77 - 0.50 * row
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=.65", fc="#edf4fa", ec="#456d8a"),
        )
        if j:
            prev_col, prev_row = (j - 1, 0) if j - 1 < 3 else (6 - j, 1)
            px, py = 0.17 + 0.33 * prev_col, 0.77 - 0.50 * prev_row
            dx, dy = x - px, y - py
            ax.annotate(
                "",
                xy=(x - 0.11 * np.sign(dx), y - 0.13 * np.sign(dy)),
                xytext=(px + 0.11 * np.sign(dx), py + 0.13 * np.sign(dy)),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#456d8a"),
            )
    fig.savefig(FIG / "flow.png", dpi=170)
    plt.close(fig)
    m = pd.read_parquet(
        P / "history.parquet", filters=[("instrument_id", "=", "sh.600519")]
    ).sort_values("trade_date")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for ax in axes:
        ax.plot(m.trade_date, m.close, color="#b39b87", lw=0.9, label="原始收盘价")
        first = True
        for _, group in m.loc[m.observed_trade].groupby(
            "qfq_segment_start_session", sort=False
        ):
            ax.plot(
                group.trade_date,
                group.close * group.qfq_multiplier,
                color="#27688f",
                lw=1,
                label="核验公司行动后的前复权价" if first else None,
            )
            first = False
        ax.set_ylabel("元 / 股")
        ax.grid(alpha=0.2)
    axes[0].set_title("贵州茅台 · 2006–2024完整研究期：同一股价的两种尺度")
    axes[0].legend(fontsize=9)
    axes[1].set_yscale("log")
    axes[1].set_title("对数轴展示早期差异；有未核实断点时分段绘制，不跨段连线")
    fig.savefig(FIG / "moutai_full_history.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True, layout="constrained")
    for model, color in [("ridge", "#39799a"), ("xgb", "#b9783e")]:
        nav = pd.read_parquet(P / f"backtests/continuous/{model}/nav.parquet")
        v = nav.nav / 1e8
        axes[0].plot(nav.trade_date, v, label=model.upper(), color=color)
        axes[1].plot(nav.trade_date, (v / v.cummax() - 1) * 100, color=color)
        axes[2].plot(nav.trade_date, (1 - nav.cash / nav.nav) * 100, color=color)
    axes[0].set_ylabel("净值 / 初始资金")
    axes[0].legend()
    axes[0].set_title("新数据、新训练、新时钟：连续账户2020–2024")
    axes[1].set_ylabel("回撤（%）")
    axes[2].axhline(99, ls="--", lw=0.7, color="#888888")
    axes[2].set_ylabel("实际仓位（%）")
    axes[2].set_ylim(0, 102)
    axes[2].set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"))
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(FIG / "nav.png", dpi=170)
    plt.close(fig)
    keys = pd.read_parquet(P / "models/inputs/keys.parquet")
    meta = json.loads((P / "models/inputs/manifest.json").read_text())
    dates = keys.trade_date.to_numpy()
    ic, buckets = [], []
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for model in ["ridge", "xgb"]:
        for fold in range(2020, 2025):
            daily = pd.read_csv(P / f"models/fold_{fold}/{model}_daily_ic.csv")
            ic.append(
                dict(
                    model=model,
                    fold=fold,
                    raw_ic=daily.raw_ic.mean(),
                    score_ic=daily.score_ic.mean(),
                )
            )
        series = []
        for year in range(2020, 2025):
            left, right = np.searchsorted(
                dates,
                [np.datetime64(f"{year}-01-01"), np.datetime64(f"{year+1}-01-01")],
            )
            first = meta["folds"][str(year)]["first"]
            score = np.load(
                P / f"models/fold_{year}/{model}_scores.npy", mmap_mode="r"
            )[left - first : right - first]
            frame = keys.iloc[left:right][["trade_date", "vwap5d"]].copy()
            frame["score"] = score
            frame["bucket"] = np.minimum(
                9,
                (
                    frame.groupby("trade_date").score.rank(method="average", pct=True)
                    * 10
                ).astype(int),
            )
            series.append(
                frame.groupby(["trade_date", "bucket"]).vwap5d.mean().reset_index()
            )
        group = pd.concat(series).groupby("bucket").vwap5d.mean()
        ax.plot(group.index + 1, group * 100, marker="o", label=model.upper())
        buckets.extend(
            dict(model=model, bucket=int(b) + 1, mean_5d_return=float(value))
            for b, value in group.items()
        )
    ax.set(
        xlabel="模型最终分数分组（低 → 高）",
        ylabel="平均五日标签收益（%）",
        xticks=range(1, 11),
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(FIG / "deciles.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(ic).to_csv(P / "fresh_ic_results.csv", index=False)
    pd.DataFrame(buckets).to_csv(P / "score_deciles.csv", index=False)
    return pd.DataFrame(ic), m


def publish():
    release = json.loads((P / "release.json").read_text())
    assert (
        release["status"] == "FROZEN_FOR_RESEARCH" and release["accounts_passed"] == 12
    )
    assert not release["holdout_outcomes_accessed"]
    checks = [(ROOT / path, sha) for path, sha in release["files"].items()]
    for receipt_path in (P / "backtests").glob("*/*/receipt.json"):
        receipt = json.loads(receipt_path.read_text())
        for name, sha in receipt["files"].items():
            checks.append((receipt_path.parent / name, sha))

    def verify(item):
        path, sha = item
        assert digest(path) == sha, path

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(verify, checks))
    ic, moutai = figures_and_ic()
    accepted = release["acceptance"]
    results = pd.read_csv(P / "backtests/results.csv")
    account = pd.read_csv(P / "backtest_acceptance.csv")
    data = json.loads((P / "manifest.json").read_text())
    raw = json.loads((P / "raw_manifest.json").read_text())
    inputs = json.loads((P / "models/inputs/manifest.json").read_text())
    supplements = json.loads((P / "evidence/supplement_manifest.json").read_text())
    audit = pd.read_csv(P / "action_audit.csv")
    history_flags = pd.read_parquet(
        P / "history.parquet",
        columns=["security_id", "trade_date", "return_reference_consistent"],
    )
    audit.trade_date = pd.to_datetime(audit.trade_date)
    audit = audit.merge(
        history_flags, on=["security_id", "trade_date"], validate="one_to_one"
    )
    unknown = audit.action_evidence.eq("unconfirmed_break")
    consistent_unknown = int((unknown & audit.return_reference_consistent).sum())
    bad_reference = int(
        (unknown & ~audit.return_reference_consistent.fillna(False)).sum()
    )
    changes = int(pd.read_csv(P / "factor_changes.csv").changed.sum())
    d = Report()
    d.add(
        "# A股截面选股：数据、预测与交易\n\n<!-- report: unified_v44 -->\n<!-- portfolio-study: v45 -->\n<!-- report-review: v46 -->\n<!-- audited-data: v49 -->\n\n> 更新：2026-12-04。正文只维护这一份；2025–2026不新增策略评价。"
    )
    d.add(
        "## 1. 这次确认了什么\n\n研究每天收盘后给股票打分，下一交易日尾盘买入，检验预测能否转化为只多净收益。本轮先修数据，再重训和重放账户；固定原模型参数，未按新结果调参。\n\n**新版本通过研究数据验收并封板。** 修复6个成交状态错标，接入真实公司行动日期和条款，重算61列实际输入因子、六种收益标签与12个账户。未核实的参考价连接断段，不伪造复权，也不填补收益标签。"
    )
    continuous = results.loc[results.fold.eq("continuous")]
    d.table(
        "新链连续账户，2020–2024；1亿元，只多，固定五日到期，计费用和成交约束。属于研究回测。",
        ["模型", "Sharpe", "CAGR", "最大回撤", "Calmar", "平均实际仓位"],
        [
            [
                r.model.upper(),
                f"{r.sharpe:.3f}",
                f"{r.cagr:.2%}",
                f"{r.max_drawdown:.2%}",
                f"{r.calmar:.3f}",
                f"{r.actual_exposure:.2%}",
            ]
            for r in continuous.itertuples()
        ],
    )
    d.add(
        "这些结果不能直接与旧缓冲策略的Sharpe相减后归因于数据修复：本次同时落实了`t+1→t+6`固定到期，旧缓冲可能持有更久。旧预测、净值和候选版本保留追溯，但不再作为当前业绩。"
    )
    d.add(
        "**当前严格窗口协议尚未达到近满仓目标。** 实际平均仓位约26%–28%，主要是单个五分钟窗的5%成交容量、手数要求和不在窗口外追买，不是市场头主动留现金。不能因现金降低回撤，就宣称已完成1亿元、近满仓的策略设计。"
    )
    d.figure(
        "flow.png",
        "从公开源到每日净值。目标数量在成交窗前确定；事后窗口量仅用于撮合，不能倒推可买股票或预算。",
    )
    d.add(
        "## 2. 数据从哪里来，保留多少\n\n日线原始价、成交股数/金额、换手、估值和历史状态来自BaoStock及公开归档；分钟线来自OpenFinMind、StockChina-Minute、neigezhu及后续免费补档。按稳定证券标识连接历史，保留退市股，未用今天的上市名单筛过去。分钟股数统一为股，金额为元；一分钟和逐笔按北京时间聚合为五分钟，时间戳表示柱终点。\n\n2006–2009分钟覆盖不足，只用于日线因子预热；主研究从2010开始。后续原始归档有更晚日期，本次只读取截至2024的行情与收益。"
    )
    d.table(
        "本轮数据范围与分母。模型预测资格由当时状态决定，不按未来标签是否存在筛选。",
        ["表", "范围 / 行数", "用途"],
        [
            [
                "历史日线与调整映射",
                f"2006–2024 / {accepted['raw_and_scale_rows']:,}",
                "预热、原价、状态和公司行动",
            ],
            [
                "研究日频表",
                f"2010–2024 / {data['rows']:,}",
                "61列原始因子 + 六标签 + 隔夜/日内分量",
            ],
            [
                "每日模型候选行",
                f"{inputs['rows']:,}",
                "非ST、真实成交、上市满30个日历日等资格",
            ],
            [
                "五分钟视图",
                "不可变原始柱 + 新日级调整映射",
                "按需生成复权OHLC与成交VWAP，避免复制整库",
            ],
        ],
    )
    d.add(
        "13,913,692行原始日线的adjustflag均为3（未复权）。重建从原价出发，未把已经前复权的序列再除息一次。"
    )
    d.add(
        "日分钟总量的小偏差允许保留；成交量为零的延续报价不当成可成交VWAP。北交所80股/368元保留80股，不能取整成100股。`sz.000018`在2013-06-21的收盘9.92→10.03修订继续进入主链。\n\n**财务时点仍遵循约定假设：** 直接使用供应商历史PE/PB/PS等估值，假设其处理了available date。原文件缺少逐值公告日和修订版本，因此这部分不是独立PIT证明。"
    )
    d.table(
        "六个状态修复样本及证据；成交日状态修订，不随意改价。",
        ["证券 / 日期", "证据", "修复含义"],
        [
            [
                "光一退 / 2023-06-20",
                "分钟股数、金额、15:00价0.88一致",
                "保留4.56→0.88的真实跌幅，去掉次日假复权",
            ],
            [
                "600647、600766、002087 / 2024-06-13",
                "真实分钟成交与日线一致",
                "不再跳过成交日",
            ],
            ["603133 / 2024-06-13", "真实分钟成交与日线一致", "恢复因子和标签端点资格"],
            [
                "凯赛688065 / 2023-06-15",
                "15:00报价55.53；最后正量分钟55.58",
                "保留正式收盘55.53，修复成交状态",
            ],
        ],
    )
    d.add(
        "凯赛先前的‘冲突’来自把最后有成交分钟误当成正式收盘。正式收盘可与最后正量分钟不同；零量报价能核对收盘标记，但不能单独证明该时刻可以成交。六条修订均保存源文件哈希。"
    )
    d.add(
        "## 3. 除权息：先核实行动，再统一价格尺度\n\n### 3.1 证据规则\n\n原始成交价已经反映除权息，不能再扣一遍股息。也不能看到低开就认定分红。新链先比较当日昨收参考价与前次真实收盘：相等时倍率为1；不等时，必须由有日期的现金、送股、转增、配股条款或专项公告解释。\n\n补充了东方财富41,554条历史实施记录；再对全部未解释连接涉及的证券逐一请求新浪分红/配股表，补特别分红与停牌期间的行动。不同来源分别验证，避免把同一行动重复计算；同日冲突条款不随意择优。一般参考价容差为1分钱加微小相对项，适配分币取整。"
    )
    d.table(
        "公司行动证据与保守处置；数字为连接数，不是覆盖率。",
        ["检查项", "结果"],
        [
            [
                "补充源请求",
                f"{supplements['completed']:,}/{supplements['attempted']:,}只证券完成；仅保留2025年前行动条款",
            ],
            [
                "按条款确认的非单位倍率",
                f"{raw['action_status'].get('dividend_terms',0):,}",
            ],
            ["专项一手公告确认", f"{raw['action_status'].get('primary_document',0):,}"],
            ["数值自洽但行动仍未确认", f"{consistent_unknown:,}个连接断段"],
            [
                "参考收益与原始涨跌幅已不一致",
                f"{bad_reference:,}个比较位置断段，不解释为新增公司行动",
            ],
            ["未有证据却缩放的连接", "0"],
        ],
    )
    d.add(
        "供应商复权因子仅作交叉检查，不能独立授权调整。例如鑫铂实际除权日是2022-03-29，供应商因子跳变记在03-30；新链按实施日处理，不在次日再调一次。停牌期间多次行动按实施顺序复合，到复牌日核对参考价。\n\n### 3.2 计算公式与实际例子\n\n现金每股为D，送转比例为b，配股比例为r、认购价为K，一次行动的参考价为："
    )
    d.add(r"$$P_d^{\mathrm{theory}}=\frac{C_{d-1}-D+rK}{1+b+r}. $$")
    d.add(
        "只有该理论值与已发布参考价核对通过，才接受相邻价格连接。设q为当日参考价/前次真实收盘，S为截至当时的累计尺度，a为同段展示锚点："
    )
    d.add(
        r"$$q_d=\frac{P_d}{C_{d-1}},\qquad S_d=-\sum_{u\le d}\log q_u,\qquad A_d^{(a)}=\exp(S_d-S_a),\qquad \widetilde p_d=A_d^{(a)}p_d.$$"
    )
    d.table(
        "真实样本：调整公司行动，不消除市场涨跌。",
        ["样本", "计算", "含义"],
        [
            [
                "茅台2024-06-19",
                "前收1521.50，每股分红30.876；参考1490.62",
                "q=1490.62/1521.50≈0.979704",
            ],
            [
                "该日收盘1501.00",
                "1501/1490.62−1≈0.696%",
                "保留除息后真实涨跌；原价日收益约−1.347%",
            ],
            [
                "茅台2020-02-03普通低开",
                "前收=参考1052.80；开盘985，q=1",
                "−6.44%的低开保留，绝不按开盘修平",
            ],
            [
                "000018错价修订",
                "2013-06-21四价10.04/10.37/9.80/10.03；次日参考10.03",
                "q恢复1，避免把旧收9.92与参考10.03之差误当行动",
            ],
        ],
    )
    d.add(
        "同一天的日线和所有分钟OHLC乘相同A；成交股数、金额保持原始单位，分钟复权VWAP为`金额/股数×A`。计算历史因子使用当时累计S与段内比例，不把未来锚点的绝对价格输入模型；截断未来的复算已核对。\n\n**经济含义：参考价收益的比例再投资代理。** 它连续化价格单位，包含除息，不是‘普通前复权后再除息一次’。它不等于逐账户收到现金红利、缴纳红利税、认购配股和认沽权证的完整经济收益。对未知事件断段的代价是损失部分长窗因子/标签，而不是凭空获得平滑收益。"
    )
    d.add(
        r"$$r_{\mathrm{reference}}=\frac{C_d}{C_{d-1}-D}-1,\qquad r_{\mathrm{cash}}=\frac{C_d+D}{C_{d-1}}-1. $$"
    )
    d.add(
        "两者不可混称：前收100、分红10、除息后收99时，参考价再投资收益为10%，现金红利留在账户时为9%。当前标签和账户统一使用前一种代理；它不平掉市场跳空，但仍有再投资时点假设。"
    )
    d.figure(
        "moutai_full_history.png",
        "茅台2006–2024全研究期的原价与核验前复权价。只连接通过证据审核的段；展示锚点不作为历史输入特征。",
    )
    d.add(
        "## 4. 因子与X处理\n\n本次重算的是实际使用的61列，旧261列候选库未冒充已全部重建。代表性定义如下；长窗需要同一有效段并达到最小历史长度。"
    )
    d.add(
        "价量滚动窗口要求连续有效成交日；停牌或数据断点后重新预热，不把缺档跳过去凑足窗口。波动率因子采用样本标准差（ddof=1），为未年化日波动。新上市和重新预热会留下合理缺失，不等于2006起有历史就能保证2010后每个因子都有值。"
    )
    d.table(
        "当前因子类型及代表定义。价格类用核验尺度，成交量类保留股/元。",
        ["类型", "代表因子 / 公式"],
        [
            [
                "动量、反转",
                r"$M_k=\widetilde C_t/\widetilde C_{t-k}-1$；反转为相应动量取负",
            ],
            [
                "波动、风险",
                r"$\sigma_{60}=\operatorname{std}(r_{t-59:t})$；下行波动、残差波动、最大回撤",
            ],
            [
                "趋势、技术",
                r"$\mathrm{MAgap}_{20}=\widetilde C_t/\operatorname{mean}(\widetilde C_{t-19:t})-1$；RSI、MACD、ATR",
            ],
            [
                "流动性",
                r"20/60日成交额、换手；$\mathrm{Amihud}_{20}=\operatorname{mean}(\lvert r\rvert/\mathrm{amount})$",
            ],
            [
                "价值、市值、质量代理",
                r"$EP=1/PE$、$BP=1/PB$、$SP=1/PS$；流通市值、估算ROE/利润率",
            ],
        ],
    )
    d.add(
        f"61列独立抽核及历史截断检查通过；相对旧因子有{changes:,}个单元发生变化，包括新断段造成的缺失。日频封板表保留原值和缺失标志；训练输入另外生成：按当日可知候选截面，NaN填有限值中位数，全缺失填0；正负无穷保持次序，再做平均并列秩。"
    )
    d.add(
        r"$$X_{i,t,j}=2\frac{\operatorname{rank}_{i\in U_t}(f_{i,t,j})-1}{|U_t|-1}-1. $$"
    )
    d.add(
        f"模型输入共填补{inputs['missing_filled']:,}个缺失因子单元；该候选池观察到的正负无穷共{inputs['infinities_preserved_before_rank']:,}个。单个候选时RankX取0。每个交易日单独处理，不使用未来日期，也不按未来Y是否缺失改变当天X截面。本轮固定RankX与原始参数，没有用此次结果宣称它优于其他X方案。"
    )
    sample = pd.read_parquet(
        P / "daily/year=2024/data.parquet",
        filters=[
            ("instrument_id", "=", "sh.600519"),
            (
                "trade_date",
                "in",
                pd.to_datetime(["2024-06-18", "2024-06-19", "2024-06-20"]).tolist(),
            ),
        ],
    )
    d.table(
        "新日频表的实际原始因子样本，贵州茅台；未做填补、排名或标准化。",
        ["信号日期", "原始收盘", "20日动量", "60日波动（日）", "EP"],
        [
            [
                str(r.trade_date.date()),
                f"{r.close:.2f}",
                f"{r.momentum_20d:.3%}",
                f"{r.volatility_60d:.3%}",
                f"{r.earnings_yield_ttm:.5f}",
            ]
            for r in sample.sort_values("trade_date").itertuples()
        ],
    )
    d.add(
        "## 5. 标签和交易时钟\n\n信号日t收盘后拿到因子，最早在t+1交易；五日持有的退出是t+6，不是t+5。所有偏移按市场交易日历，不能把某只股票缺失的一天跳过去。"
    )
    d.add(
        r"$$Y^{(h,p)}_{i,t}=\frac{\widetilde p_{i,t+1+h}}{\widetilde p_{i,t+1}}-1,\qquad h\in\{1,5\}. $$"
    )
    d.table(
        "六标签均已重新核对。Close为14:55柱末价；本次VWAP是14:50–14:55窗口，不冒充最后十分钟。",
        ["价格p", "1d有效行", "5d有效行", "成交证据"],
        [
            [
                "Open / 官方开盘价",
                f"{accepted['label_coverage']['open1d']:,}",
                f"{accepted['label_coverage']['open5d']:,}",
                "用于价格标签，不等于已证明能在竞价成交",
            ],
            [
                "Close / 近收盘价",
                f"{accepted['label_coverage']['close1d']:,}",
                f"{accepted['label_coverage']['close5d']:,}",
                "入场/退出窗口均有正股数与金额",
            ],
            [
                "VWAP / 五分钟成交均价",
                f"{accepted['label_coverage']['vwap1d']:,}",
                f"{accepted['label_coverage']['vwap5d']:,}",
                "窗口金额/股数；同段同尺度",
            ],
        ],
    )
    d.add(
        "缺端点、无成交或跨调整段时Y保留NaN；不能用截面中位数或0填Y。无标签的股票仍可进入当日预测与实盘候选。另保留`close_to_open`和`open_to_close`，用于开盘执行的每日盯市；两段收益按旧/新持股数量计算PnL，不直接相加百分比。\n\n训练时采用五日VWAP收益，减同日训练截面中位数，只拟合相对收益。标签保守在退出后下一交易日才成熟：1d为t+3，5d为t+7。训练样本要求成熟日严格早于切分日，所以不是机械删5行就算purge。"
    )
    d.add(
        "## 6. 模型、切分与打分\n\n五组分别用2010至2019/2020/2021/2022/2023训练，测试从2020/2021/2022/2023/2024开始、共同止于2024年底。无验证集，不搜索参数。每个训练日总权重相等，避免股票数量多的年份支配损失。"
    )
    d.table(
        "本轮重新训练的固定配置；其余模型和新因子筛选不混入此次数据修复对照。",
        ["模型 / 环节", "设置"],
        [
            ["Ridge", r"平方损失；$\alpha=0.01\sum w$；含截距"],
            [
                "XGBoost",
                "300棵，深5，学习率0.035，min_child_weight=256；subsample=0.75，colsample=0.8，λ=100；hist，max_bin=128，seed=42",
            ],
            [
                "最终分数",
                "模型输出截面排名 − 0.65×三类60日波动RankX均值；无市场头择时减仓",
            ],
            [
                "连续账户",
                "每年仅用该年前已成熟样本训练；年界不清仓、不重置现金，按信号年份选模型",
            ],
        ],
    )
    d.table(
        "新链日度Spearman IC：五切分均值的中位数（最小～最大），未扣交易成本。",
        ["模型", "原模型分数IC", "风险后处理分数IC"],
        [
            [model.upper(), summary(g.raw_ic), summary(g.score_ic)]
            for model, g in ic.groupby("model")
        ],
    )
    d.figure(
        "deciles.png",
        "按每日最终分数分十组的平均五日收益。使用年度因果模型；这是标签诊断，存在标签的样本口径，未计成本，不能当可交易组合净值。",
    )
    d.add(
        "## 7. 持仓、成交和每日收益\n\n资金1亿元，分为五个独立现金袖。每天一个新批次，选当时合资格分数前200只，袖内99%等权目标；按信号日价格先算目标股数，不能用当天事后VWAP规划数量。允许各袖持有相同股票，全账户共享市场成交容量。本轮严格固定五日到期，不加入额外缓冲换股或组合优化。\n\n股票池排除已知ST/*ST、退市及新上市未满30个日历日股票；14:45前无成交也不新买。已有仓位转异常则尝试退出；停牌/跌停不能凭空卖掉，逾期库存仍入账。确认终止上市后终值归零；仅仅缺报价不推定退市。"
    )
    d.add(
        "本轮不同批次不内部净额抵消：即使重叠持股，到期卖出与新批次买入仍计双边成交与费用。它有保守的换手代价；未把其结果称为低换手组合优化的最终答案。"
    )
    d.table(
        "成交与账户约束；均进入新结果。",
        ["环节", "实现"],
        [
            ["时钟", "14:49提交，14:50–14:55窗口成交，15:00官方收盘盯市"],
            ["数量", "实际股数、买卖手数规则、T+1；全账户买卖合计≤窗口成交股数5%"],
            [
                "价格",
                r"窗口VWAP，点差比例$s=\max(2\mathrm{bp},0.005/P)$，叠加下式积分冲击；ST退出再折价50bp",
            ],
            ["限制", "涨跌停和历史板块规则；零量/坏柱不成交；价格不能超出法定区间"],
            [
                "费用",
                "净佣金2.313bp加历史经手/监管费，最低5元；拆单计费；卖出印花税2023-08-28由千分之一降为万分之五，过户费按日期",
            ],
            [
                "未成交",
                "入场只在计划窗口有效，余单取消；到期退出失败保留并继续卖，不能重设到期日",
            ],
            [
                "公司行动",
                "仅证据批准的参考价事件按比例改变收益单位；分币残值入现金，不由低开自动创设权益",
            ],
        ],
    )
    d.add(
        "正式结果仍是参考价再投资代理下的整数股账户。真实分红支付日、个人红利税及配股资金、借券库存未完成全量核对，因此没有把它标为可直接实盘的完整经济账本。五分钟数据也不能重建盘口队列；5%参与率和冲击是研究假设。\n\n每日收益先算金额：旧库存承担昨收→开盘、开盘→执行窗；执行后库存承担执行窗→官方收盘，再扣交易费和冲击。"
    )
    d.add(
        r"$$I=0.5\sigma\sqrt{\frac{P}{ADV}}\frac{2\big[(u+Q)^{3/2}-u^{3/2}\big]}{3Q}. $$"
    )
    d.add(
        "I为冲击比例，Q为本次股数，u为本窗此前全账户已成交股数，P为窗口VWAP，ADV为前20交易日平均成交额。σ用前日可知60日波动，暂缺沿用上次，初始回退0.02。买入价加点差与冲击，卖出价减去；它是经验压力模型，不是盘口队列重建。"
    )
    d.add(
        r"$$R_d=\frac{\mathrm{PnL}_{\mathrm{overnight}}+\mathrm{PnL}_{\mathrm{before}}+\mathrm{PnL}_{\mathrm{execution}}+\mathrm{PnL}_{\mathrm{after}}}{\mathrm{NAV}_{d-1}},\qquad \mathrm{NAV}_d=\mathrm{cash}_d+\sum_{s,i}q_{s,i,d}C_{i,d}. $$"
    )
    d.add(
        "首日只有现金，不计不存在持仓的涨跌。各袖收益不能简单平均：逐股PnL汇总除以上一日全账户NAV。账户已有现金、实际持股与未成交余单分别维护；目标99%不代表实际始终满仓。"
    )
    d.add(
        "## 8. 新结果与验收\n\n所有模型、预测和账本从新日频数据重建；原候选v48未作为最终封板。下面五切分测试区间重叠，能观察起点敏感性，不能当五次独立验证。Sharpe按252日、无风险利率0，CAGR按实际日历年，Calmar=CAGR/最大回撤。"
    )
    static = results.loc[results.fold.ne("continuous")]
    d.table(
        "五切分净回测：中位数（最小～最大）。费用、滑点、部分成交和固定到期均已纳入。",
        ["模型", "Sharpe", "CAGR", "最大回撤", "Calmar"],
        [
            [
                model.upper(),
                summary(g.sharpe),
                summary(g.cagr, True),
                summary(g.max_drawdown, True),
                summary(g.calmar),
            ]
            for model, g in static.groupby("model")
        ],
    )
    d.figure(
        "nav.png",
        "连续年度模型账户净值、回撤及实际仓位。虚线为99%目标；真实仓位受成交约束。年度不重置账户，终点固定2024-12-31；未到期仓位按当日收盘估值，不借用2025平仓。",
    )
    capacity_rows = []
    capacity = pd.read_parquet(
        P / "market.parquet", columns=["security_id", "trade_date", "shares"]
    )
    for model in ["ridge", "xgb"]:
        orders = pd.read_parquet(P / f"backtests/continuous/{model}/orders.parquet")
        buy = orders.loc[orders.side.eq("buy")].copy()
        buy.trade_date = pd.to_datetime(buy.trade_date).astype("datetime64[ns]")
        buy = buy.merge(
            capacity,
            on=["security_id", "trade_date"],
            how="left",
            validate="many_to_one",
        )
        ratio = float(buy.filled.sum() / buy.requested.sum())
        over = float(buy.requested.gt(np.floor(buy.shares * 0.05)).mean())
        capacity_rows.append(
            [
                model.upper(),
                f"{buy.reason.eq('filled').mean():.2%}",
                f"{over:.2%}",
                f"{ratio:.2%}",
            ]
        )
    d.table(
        "成交容量诊断：不能拿未买到的仓位收益补进净值。按股数成交率不等于资金成交率。",
        ["模型", "买单完整成交占比", "需求超过整窗5%容量", "按股数成交率"],
        capacity_rows,
    )
    d.table(
        "独立验收与可复核边界。",
        ["检查", "结果"],
        [
            [
                "逐行调整状态机",
                f"{accepted['raw_and_scale_rows']:,}行，最大误差{accepted['independent_scale_max_error']:.2e}",
            ],
            [
                "普通大幅跳空保留",
                f"{accepted['ordinary_large_open_gaps_preserved']:,}个超过5%的开盘跳空未被调整",
            ],
            [
                "61因子",
                "另套公式在47只证券抽核；截断未来不变，不宣称所有单元都作独立公式双算",
            ],
            [
                "六标签",
                f"{accepted['labels_independently_checked']:,}行按独立整数交易日索引核对",
            ],
            [
                "分钟尺度",
                f"同日OHLC抽核{accepted['minute_same_day_scale_checks']}个实际样本；全部执行窗口对照原始柱；{accepted.get('bse_unambiguous_quantity_repairs',0):,}个北交所股数修订独立复核",
            ],
            [
                "12账户",
                f"逐股/袖/总NAV、PnL桥、共享容量、费用和到期检查全通过；最大桥差{account.max_pnl_bridge_error.max():.2e}元",
            ],
            [
                "留出边界",
                "本轮无2025–2026收益评估；旧研究曾查看部分留出，因此不再称完全未见独立验证",
            ],
        ],
    )
    d.add(
        "**本轮完成的是数据修复后的可复算研究基线。** 未核实连接与财务PIT假设仍显式保留；不以提高Sharpe为数据修复的验收标准。需要比较X/Y、模型或新持仓方案时，应基于这一封板重新配对实验，不能把旧链的最佳数字搬进新结论。"
    )
    d.add(
        "## 9. 固定文件与复现\n\n当前目录：`data/processed/a_share_audited_research_v49/`。`daily/year=*/data.parquet`是原始因子与标签表；`history.parquet`是原始行情及调整映射；`AuditedMinuteView`按不可变原始柱生成同尺度五分钟视图；`models/`、`backtests/`保存新结果。`release.json`固定文件哈希，`acceptance.json`与`backtest_acceptance.csv`给出机器验收。\n\n主入口、访问边界与命令见[README](README.md)、[活动配置](config/current_research.yaml)、[数据协议](config/data_repair_v49.yaml)。公开仓库只包含代码、配置、本文及展示图，不分发行情、模型、预测或逐笔账本。"
    )
    report = ROOT / "PROJECT.md"
    old = report.read_bytes()
    archive = P / "previous_report.md"
    if not archive.exists():
        archive.write_bytes(old)
    report.write_text("\n\n".join(d.parts) + "\n")
    write_json(
        P / "report_receipt.json",
        dict(
            report_sha256=digest(report),
            release_sha256=digest(P / "release.json"),
            figures=d.figures,
            tables=d.tables,
            images={str(x.relative_to(ROOT)): digest(x) for x in FIG.glob("*.png")},
            holdout_outcomes_accessed=False,
            source_sha256=digest(Path(__file__)),
        ),
    )
    print("Published v49", d.tables, "tables", d.figures, "figures", flush=True)


if __name__ == "__main__":
    if "<!-- holding-attribution: v50 -->" in (ROOT / "PROJECT.md").read_text():
        raise SystemExit(
            "Use publish_holding_regression_v50.py to preserve the corrected strategy comparison"
        )
    publish()
