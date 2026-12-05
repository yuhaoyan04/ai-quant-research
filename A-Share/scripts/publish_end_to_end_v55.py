"""The single, captioned report, built only after all registered cases pass."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import rankdata
from research_end_to_end_v51 import P, DATA, CFG, context, task_id
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from publish_report_review_v46 import Document
from quant_research.ingest import ROOT

FIG = ROOT / "docs/figures/end_to_end_v55"
NAMES = dict(
    rank_equal_direction="方向等权·Rank",
    z_equal_direction="方向等权·Z",
    rank_ic="IC加权·Rank",
    z_ic="IC加权·Z",
    ols="OLS",
    ridge="Ridge",
    lasso="Lasso",
    elasticnet="ElasticNet",
    xgb="XGBoost",
    gbdt="直方图GBDT",
    catboost="CatBoost",
    rf="RF",
    extratrees="ExtraTrees",
)


def summary(values, percent=False):
    a = np.asarray(values, float)
    if percent:
        return f"{np.median(a):.1%} [{a.min():.1%}, {a.max():.1%}]"
    return f"{np.median(a):.3f} [{a.min():.3f}, {a.max():.3f}]"


class Report(Document):
    def figure(self, name, caption):
        self.figures += 1
        self.add(
            f"![图 {self.figures} {caption}](docs/figures/end_to_end_v55/{name})\n\n*图 {self.figures}　{caption}*"
        )


def benchmark():
    f = pd.read_parquet(
        ROOT / "data/a_share_full/benchmark_indices.parquet",
        columns=["trade_date", "close", "pre_close"],
        filters=[
            ("instrument_id", "=", "sh.000300"),
            ("trade_date", ">=", "2020-01-01"),
            ("trade_date", "<", "2025-01-01"),
        ],
    )
    return pd.Series(
        f.close.to_numpy() / f.pre_close.to_numpy() - 1,
        index=pd.to_datetime(f.trade_date),
    )


def prediction_diagnostics(final):
    c = context()
    names = c["names"]

    def category(n):
        if n in {
            "earnings_yield_ttm",
            "book_to_price_mrq",
            "sales_yield_ttm",
            "net_cashflow_yield_ttm",
        }:
            return "价值"
        if "proxy" in n:
            return "质量代理"
        if "mcap" in n or "shares" in n:
            return "市值"
        if n.startswith("reversal"):
            return "反转"
        if any(
            s in n
            for s in (
                "volatility",
                "amplitude",
                "parkinson",
                "drawdown",
                "garman",
                "max_return",
                "beta",
                "residual_vol",
            )
        ):
            return "波动风险"
        if any(n.startswith(s) for s in ("ma_gap", "rsi", "macd", "bollinger", "atr")):
            return "技术"
        if any(
            s in n for s in ("amount", "turnover", "amihud", "volume", "zero_return")
        ):
            return "流动性"
        return "动量"

    groups = ["价值", "质量代理", "市值", "动量", "反转", "波动风险", "技术", "流动性"]
    corr = []
    train = [
        sl for sl in c["slices"] if c["dates"][sl.start] < np.datetime64("2020-01-01")
    ]
    for sl in train[::10]:
        a = np.asarray(c["x"]["rank"][sl], float)
        nonconstant = a.std(axis=0) > 0
        z = np.full((len(names), len(names)), np.nan)
        z[np.ix_(nonconstant, nonconstant)] = np.corrcoef(
            a[:, nonconstant], rowvar=False
        )
        corr.append(z)
    corr = np.nanmean(np.abs(corr), axis=0)
    np.fill_diagonal(corr, np.nan)
    indices = {g: [i for i, n in enumerate(names) if category(n) == g] for g in groups}
    matrix = np.array(
        [
            [np.nanmean(corr[np.ix_(indices[a], indices[b])]) for b in groups]
            for a in groups
        ]
    )
    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(range(len(groups)), groups, rotation=35, ha="right")
    ax.set_yticks(range(len(groups)), groups)
    for i in range(len(groups)):
        for j in range(len(groups)):
            ax.text(
                j,
                i,
                f"{matrix[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if matrix[i, j] > 0.6 else "#233746",
            )
    fig.colorbar(im, ax=ax, label="平均绝对相关")
    fig.savefig(FIG / "factor_correlation.png", dpi=170)
    plt.close(fig)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    for ax, label in zip(axes, CFG["labels"]):
        for model in ["ridge", "xgb"]:
            r = final.loc[
                final.group.eq("final")
                & final.direction.eq("long")
                & final.label.eq(label)
                & final.model.eq(model)
                & final.cut.eq("2020-01-01")
            ].iloc[0]
            spec = json.loads((P / "accounts" / r.id / "receipt.json").read_text())[
                "spec"
            ]
            pred = np.full(len(c["dates"]), np.nan)
            sources = []
            if spec["kind"] == "fit":
                sources = [(spec["fit_id"], "2025-01-01")]
            else:
                for boundary in pd.date_range(
                    "2020-01-01", "2024-12-01", freq=f"{spec['months']}MS"
                ):
                    start = (
                        pd.Timestamp("2010-01-01")
                        if spec["regime"] == "expanding"
                        else boundary
                        - pd.DateOffset(years=5 if spec["regime"] == "rolling5" else 8)
                    )
                    span = (
                        6
                        if boundary.month in (1, 7)
                        else 3 if boundary.month in (4, 10) else 1
                    )
                    end = min(
                        boundary + pd.DateOffset(months=span),
                        pd.Timestamp("2025-01-01"),
                    )
                    t = (
                        label,
                        model,
                        "rank",
                        "median",
                        str(start.date()),
                        str(boundary.date()),
                        str(end.date()),
                        "adaptive",
                    )
                    sources.append(
                        (
                            task_id(t),
                            str(
                                (boundary + pd.DateOffset(months=spec["months"])).date()
                            ),
                        )
                    )
            for fitid, end in sources:
                meta = json.loads((P / "fits" / fitid / "receipt.json").read_text())
                first, last = meta["first"], min(
                    meta["last"], int(np.searchsorted(c["dates"], np.datetime64(end)))
                )
                pred[first:last] = np.load(
                    P / "fits" / fitid / "prediction.npy", mmap_mode="r"
                )[: last - first]
            buckets = []
            for sl in c["slices"]:
                if c["dates"][sl.start] < np.datetime64("2020-01-01"):
                    continue
                s = pred[sl].copy()
                assert np.isfinite(s).all()
                if spec.get("risk", 0):
                    riskcols = [
                        names.index(n)
                        for n in [
                            "volatility_60d",
                            "downside_volatility_60d",
                            "market_residual_vol_60d",
                        ]
                    ]
                    s = (
                        2 * (rankdata(s) - 1) / max(1, len(s) - 1)
                        - 1
                        - spec["risk"] * c["x"]["rank"][sl][:, riskcols].mean(axis=1)
                    )
                # Assign bins BEFORE checking future outcome availability.
                bucket = np.clip(((rankdata(s) - 0.5) / len(s) * 10).astype(int), 0, 9)
                y = c["y"][label][sl, 0]
                dayvalues = []
                for b in range(10):
                    valid = (bucket == b) & np.isfinite(y)
                    dayvalues.append(np.mean(y[valid]) if valid.any() else np.nan)
                buckets.append(dayvalues)
            means = np.nanmean(buckets, axis=0)
            ax.plot(np.arange(1, 11), means * 100, marker="o", label=NAMES[model])
            rows.extend(
                dict(label=label, model=model, decile=i + 1, mean_5d_return=float(v))
                for i, v in enumerate(means)
            )
        ax.set(title=label, xlabel="预测分数分组：低 → 高", ylabel="平均五日收益 %")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(FIG / "score_deciles.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(P / "score_deciles.csv", index=False)


def figures(modules, final):
    FIG.mkdir(parents=True, exist_ok=True)
    font = Path("/tmp/quant-report-font.otf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font)
        ).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    ax.axis("off")
    boxes = [
        ("公开原价、五分钟柱\n稳定证券ID、历史状态", 0.17, 0.82),
        ("实施公告核验\n原价×同日公司行动尺度", 0.50, 0.82),
        ("研究表：X_t与两套Y\nX按信号日截面处理", 0.83, 0.82),
        ("只取已成熟训练标签\n静态 / 扩展 / 滚动拟合", 0.83, 0.48),
        ("预测t+1至t+6收益\n开盘与尾盘各自训练", 0.50, 0.48),
        ("五个目标袖\n筛选、缓冲、权重、净额", 0.17, 0.48),
        ("t+1实际执行\n容量、涨跌停、费用、冲击", 0.17, 0.14),
        ("共享现金与逐股库存\n隔夜 / 日内 / 五袖归因", 0.50, 0.14),
        ("每日正式收盘净值\nSharpe / CAGR / Calmar", 0.83, 0.14),
    ]
    for text, x, y in boxes:
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=11,
            bbox=dict(
                boxstyle="round,pad=.8", facecolor="#edf4f8", edgecolor="#5f859d"
            ),
            transform=ax.transAxes,
        )
    for a, b in zip(boxes[:-1], boxes[1:]):
        dx, dy = b[1] - a[1], b[2] - a[2]
        ax.annotate(
            "",
            xy=(b[1] - 0.12 * np.sign(dx), b[2] - 0.08 * np.sign(dy)),
            xytext=(a[1] + 0.12 * np.sign(dx), a[2] + 0.08 * np.sign(dy)),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=1.5, color="#50748b"),
        )
    fig.savefig(FIG / "flow.png", dpi=160)
    plt.close(fig)
    m = pd.read_parquet(
        DATA / "history.parquet", filters=[("instrument_id", "=", "sh.600519")]
    ).sort_values("trade_date")
    m = m.loc[m.observed_trade].copy()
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
        ax.plot(m.trade_date, m.close, lw=0.8, label="原始收盘价", color="#a58e7d")
        ax.plot(
            m.trade_date,
            vendor_price,
            lw=1,
            label="供应商因子直接比例复权（机制对照）",
            color="#e3ad4e",
            alpha=0.8,
        )
        for j, (_, g) in enumerate(
            m.loc[m.observed_trade].groupby("qfq_segment_start_session", sort=False)
        ):
            ax.plot(
                g.trade_date,
                g.close * g.qfq_multiplier,
                lw=1.1,
                color="#286d91",
                label="行动核验后的复权" if j == 0 else None,
            )
        ax.grid(alpha=0.2)
        ax.set_ylabel("元 / 股")
    axes[0].legend(fontsize=9)
    axes[0].set_title("贵州茅台 · 2006–2024完整研究期")
    axes[1].set_yscale("log")
    axes[1].set_title("对数轴：展示早期价格尺度及日期核验的差异")
    fig.savefig(FIG / "moutai.png", dpi=170)
    plt.close(fig)
    # Every plotted model is the same primary X/Y and portfolio protocol.
    panel = modules.loc[modules.group.eq("core")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, label in zip(axes, CFG["labels"]):
        for model, g in panel.loc[panel.label.eq(label)].groupby("model"):
            ic = []
            for fitid in g.fit_id:
                r = json.loads((P / "fits" / fitid / "receipt.json").read_text())
                ic.append(r["result"]["rank_ic"])
            ax.scatter(np.median(ic), g.sharpe.median(), s=30)
            ax.annotate(
                NAMES[model],
                (np.median(ic), g.sharpe.median()),
                fontsize=8,
                xytext=(3, 3),
                textcoords="offset points",
            )
        ax.set(xlabel="五切分中位Rank IC", ylabel="成本后中位Sharpe", title=label)
        ax.grid(alpha=0.2)
    fig.savefig(FIG / "ic_sharpe.png", dpi=170)
    plt.close(fig)
    b = benchmark()
    selected = final.loc[final.group.eq("final") & final.cut.eq("2020-01-01")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, layout="constrained")
    for (label, model), ax in zip(
        [(l, m) for l in CFG["labels"] for m in ["ridge", "xgb"]], axes.flat
    ):
        for direction, color in [
            ("long", "#337f9e"),
            ("short", "#b48440"),
            ("long_short", "#6f8e59"),
        ]:
            r = selected.loc[
                selected.label.eq(label)
                & selected.model.eq(model)
                & selected.direction.eq(direction)
            ].iloc[0]
            n = pd.read_parquet(P / "accounts" / r.id / "nav.parquet")
            ax.plot(
                pd.to_datetime(n.trade_date),
                n.nav / 1e8,
                label={
                    "long": "只多",
                    "short": "只空（条件借券）",
                    "long_short": "多空（条件借券）",
                }[direction],
                lw=1,
                color=color,
            )
        idx = pd.to_datetime(n.trade_date)
        benchmark_nav = (1 + b.reindex(idx)).cumprod()
        ax.plot(
            idx,
            benchmark_nav / benchmark_nav.iloc[0],
            color="#999999",
            lw=0.9,
            ls="--",
            label="沪深300价格指数",
        )
        ax.set(title=f"{label} · {NAMES[model]}", ylabel="净值（初始1）")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.savefig(FIG / "final_nav.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.3), sharex=True, layout="constrained")
    for (label, model), ax in zip(
        [(l, m) for l in CFG["labels"] for m in ["ridge", "xgb"]], axes.flat
    ):
        r = selected.loc[
            selected.label.eq(label)
            & selected.model.eq(model)
            & selected.direction.eq("long")
        ].iloc[0]
        n = pd.read_parquet(P / "accounts" / r.id / "nav.parquet")
        ax.fill_between(
            pd.to_datetime(n.trade_date),
            (n.nav / n.nav.cummax() - 1) * 100,
            0,
            color="#4884a3",
            alpha=0.35,
        )
        right = ax.twinx()
        right.plot(
            pd.to_datetime(n.trade_date),
            n.gross_exposure * 100,
            color="#b48440",
            alpha=0.65,
            lw=0.7,
        )
        ax.set(title=f"{label} · {NAMES[model]}", ylabel="回撤 %")
        right.set_ylabel("总敞口 %")
    fig.savefig(FIG / "drawdown_exposure.png", dpi=170)
    plt.close(fig)
    d.add(
        "风险项具体为60日波动、60日下行波动和60日市场残差波动的截面Rank均值；只使用信号日已知值。五袖共用一个资金账户，袖现金是归因分配，单袖可能暂时为负；五袖收益贡献逐日汇总成总账户收益，不将它们冒充五个独立融资账户。"
    )
    port = modules.loc[modules.group.eq("portfolio")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, label in zip(axes, CFG["labels"]):
        for (w, risk), g in port.loc[port.label.eq(label)].groupby(["weights", "risk"]):
            ax.scatter(g.annual_turnover.median(), g.sharpe.median(), s=35)
            ax.annotate(
                f"{w}/risk{risk:g}",
                (g.annual_turnover.median(), g.sharpe.median()),
                fontsize=8,
            )
        ax.set(
            title=label,
            xlabel="年双边换手倍数（中位数）",
            ylabel="成本后Sharpe（中位数）",
        )
        ax.grid(alpha=0.2)
    fig.savefig(FIG / "portfolio.png", dpi=170)
    plt.close(fig)


def paired_rows(frame, choices, field):
    rows = []
    for model in ("ridge", "xgb"):
        for choice in choices:
            cells = [NAMES[model], choice]
            for label in CFG["labels"]:
                g = frame.loc[
                    frame.model.eq(model)
                    & frame.label.eq(label)
                    & frame[field].eq(choice)
                ]
                assert len(g) == 5, (model, label, choice, len(g))
                ic = [
                    json.loads((P / "fits" / v / "receipt.json").read_text())["result"][
                        "rank_ic"
                    ]
                    for v in g.fit_id
                ]
                cells.extend([f"{np.median(ic):.4f}", summary(g.sharpe)])
            rows.append(cells)
    return rows


def paired_conclusion(frame, field, baseline, alternatives):
    keys = ["label", "model", "cut"]
    base = frame.loc[frame[field].eq(baseline)].set_index(keys).sharpe
    words = []
    for value in alternatives:
        other = frame.loc[frame[field].eq(value)].set_index(keys).sharpe
        delta = other - base
        assert len(delta) == 20 and delta.notna().all()
        words.append(
            f"{value}相对{baseline}：20组配对中{int(delta.gt(0).sum())}组改善，Sharpe差中位数{delta.median():+.3f}"
        )
    return "；".join(words) + "。"


def publish():
    assert (
        P.name == "a_share_end_to_end_v55"
        and DATA.name == "a_share_audited_research_v54"
    )
    acceptance = json.loads((P / "acceptance.json").read_text())
    assert acceptance["all_accounting_passed"] and not acceptance["holdout_accessed"]
    for name, sha in acceptance["files"].items():
        assert digest(P / name) == sha, name
    modules = pd.read_csv(P / "all_module_results.csv")
    final = pd.read_csv(P / "final_results.csv")
    cert = json.loads((P / "data_audit/certificate.json").read_text())
    sel = pd.read_csv(P / "framework_selection.csv")
    unresolved = json.loads((P / "data_audit/unconfirmed_summary.json").read_text())
    correction = json.loads((DATA / "primary_action_acceptance.json").read_text())
    coverage = pd.read_csv(DATA / "label_coverage.csv")
    factor_sample = json.loads((DATA / "acceptance.json").read_text())[
        "factor_causality_sample_securities"
    ]
    selected = json.loads((P / "final_replay_plan.json").read_text())[
        "selected_framework"
    ]
    chosen_spec = json.loads((P / "final_replay_plan.json").read_text())["specs"][0]
    xname = {"raw": "原值", "rank": "截面Rank", "z": "截面Z"}[
        chosen_spec.get("x", "rank")
    ]
    yname = {
        "raw": "原始收益",
        "median": "收益减截面中位数",
        "z": "截面Z后截尾",
        "rank": "收益Rank",
    }[chosen_spec.get("y", "median")]
    training = (
        "静态训练"
        if chosen_spec["kind"] == "fit"
        else {
            "expanding": "扩展训练",
            "rolling5": "近5年滚动训练",
            "rolling8": "近8年滚动训练",
        }[chosen_spec["regime"]]
        + f"、每{chosen_spec['months']}月更新"
    )
    weightname = {
        "equal": "等权",
        "rank_tilt": "Rank倾斜",
        "z_softmax": "分数Z后Softmax",
        "inverse_vol": "逆波动倾斜",
    }[chosen_spec["weights"]]
    floor = chosen_spec.get("adv_floor_cny", 0.0)
    human = f"{xname}输入、{yname}目标、{training}、{weightname}持仓、风险扣分{chosen_spec.get('risk',0):g}"
    human += f"、日均成交额至少{floor/1e4:.0f}万元" if floor else "、无额外成交额门槛"

    figures(modules, final)
    prediction_diagnostics(final)
    from factor_ic_groups_v55 import build as factor_group_diagnostics

    factor_groups = factor_group_diagnostics(FIG)
    d = Report()
    d.add(
        "# A股横截面选股：数据、预测、持仓与执行\n\n<!-- end-to-end-study: v55 -->\n\n更新：2026-12-05。正文只维护这一份；全部新增实验止于2024年底，2025–2026继续隔离。"
    )
    d.add(
        "## 1. 研究内容与结论\n\n收盘后观察当日因子，预测下一交易日起五个交易日的收益。分别研究尾盘成交和开盘成交，以1亿元、五个目标袖、一个共享资金账户回放只多、只空和多空组合。重点检查预测优势能否在交易限制和成本后保留。"
    )
    chosen = final.loc[final.group.eq("final")]
    rows = []
    for (label, model), g in chosen.loc[chosen.direction.eq("long")].groupby(
        ["label", "model"]
    ):
        rows.append(
            [
                label,
                NAMES[model],
                summary(g.sharpe),
                summary(g.cagr, True),
                summary(g.calmar),
            ]
        )
    d.table(
        "最终只多方案的五切分结果：中位数 [最小, 最大]。切分相互重叠，不能当作五次独立验证。",
        ["标签", "模型", "Sharpe", "CAGR", "Calmar"],
        rows,
    )
    d.add(
        f"数据检查通过：全部复权链和六标签已复算；实际建模使用61个已审核因子。预注册模块比较完成{len(modules)}个账户，最终和执行敏感性比较{len(final)}个账户。共同选型为：{human}，按两模型、两标签、五切分的中位和最差Sharpe选择，避免为每段单挑最优参数。\n\n这些结果来自反复使用的研究期，不能证明未来稳定盈利。旧项目也曾查看部分历史留出，因此不再宣称留出段是完全未见的独立验证；本轮没有新增查看其策略结果。只空、多空另有借券条件，不能据此声称可直接实盘。"
    )
    d.figure(
        "flow.png",
        "信息先可得，订单后执行，最后才计算正式收盘净值。训练只取已成熟Y；实际撮合量不能反过来挑股票。",
    )
    d.add(
        "## 2. 数据：下载、公司行动和质量\n\n### 2.1 来源与保留范围\n\n日线原价、股数、金额、换手、估值及历史状态来自BaoStock和公开归档；分钟源包括OpenFinMind、StockChina-Minute、neigezhu及免费补档。按稳定证券ID和交易日连接，保留退市历史。每个选用分区保存来源、哈希和修订证据；一分钟、逐笔统一为北京时间五分钟柱，时间戳表示柱终点。早期分钟缺档较多，2006–2009只作日线预热。"
    )
    d.add(
        "下载先固定仓库版本和文件清单，限并发、限频、断点续传；校验文件长度及SHA256。每个证券日只选择一份合格来源，补档不重复叠加成交量。一分钟合成五分钟时，开/高/低/收分别取首值/最大/最小/末值，成交股数和金额求和；时间桶按交易时段对齐，午休不造柱。09:30报价归首个09:35桶，收盘集合信息留在15:00桶。后期逐笔归档也按相同规则处理，本轮研究不读取2025以后的收益。"
    )
    d.table(
        "封板研究数据及单位；更晚原始归档保持隔离，不混入当前实验。",
        ["数据层", "范围 / 行数", "处理"],
        [
            [
                "原价与日级尺度",
                "2006–2024 / 13,913,692",
                "全部adjustflag=3，从未复权价重建",
            ],
            [
                "日频研究表",
                "2010–2024 / 12,445,477",
                "61个原始因子、六标签、时序和质量字段",
            ],
            ["信号日候选", "11,447,127行", "按当时状态筛选，不按未来Y是否有值筛选"],
            [
                "开盘容量代理",
                "2020–2024 / 5,725,361证券日",
                "09:30–09:35量，股 / 元；不等于竞价量",
            ],
            [
                "五分钟复权视图",
                "不可变原始柱 + 核验日级倍率",
                "按需重建OHLC及VWAP，避免重复复制整库",
            ],
        ],
    )
    d.add(
        "日表保留沪深和北交所历史记录；当前模型候选只有沪深股票。北交所历史ST状态不足时保守不纳入模型，不能将这一轮实验声称为全板块覆盖。首五分钟另有17条北交所VWAP与日线区间冲突，原值保留并标记不能用于成交；没有用它们的未来成交状态回补候选股票。"
    )
    d.add(
        "### 2.2 除息与复权是一套尺度变换\n\n原始成交价已经反映除权息，不能再次扣股息。价格机械调整依据**除权除息日**，不能用实际现金到账日替代。先核对现金、送转、配股的实施条款及日期，再与交易所式参考价核对；普通市场低开不调平。停牌期间多次行动按实施顺序合成，在复牌时连接。"
    )
    d.add(r"""$$
P_d=\frac{C_{\mathrm{prev}}-D+rK}{1+b+r},\quad q_d=\frac{P_d}{C_{\mathrm{prev}}},\quad S_d=-\sum_{u\le d}\log q_u,\quad A_d^{(a)}=e^{S_d-S_a},\quad \widetilde p_d=A_d^{(a)}p_d.
$$""")
    d.add(
        "D与b是公告用于除权参考价的现金和送转比例，差异化分红时可能按总股本摊薄，不能直接视为账户实际到账权益；r与K为实际配售比例和认购价。理论参考价容差为1分钱加微小相对项；不支持的连接断段保留原值，不凭空补平。同日所有分钟与日线四价乘同一倍率，股数和成交金额不缩放。因子使用截至当时的累计尺度或比例；图上的2024锚点只用于展示。"
    )
    d.table(
        "逐条公司行动复核及反例。",
        ["检查 / 样本", "结果 / 计算", "解释"],
        [
            [
                "非恒等连接",
                f"{cert['nonidentity_links']:,}个连接；其中新增{correction['corrected_connections']:,}个公告核验",
                "没有无证据缩放",
            ],
            [
                "停牌期间行动",
                f"{cert['suspension_interval_compositions']:,}次合成连接",
                "行动在真实实施日，观察连接在复牌日",
            ],
            [
                "未确认参考连接",
                f"{unresolved['self_consistent_unconfirmed']:,}自洽未证实；{unresolved['inconsistent_or_missing_reference']:,}不一致或缺失",
                f"共{unresolved['unconfirmed_breaks']:,}断段，保留原始记录",
            ],
            [
                "新晨科技2020-06-02",
                "(14.28−0.044276)/(1+0.295176)=10.99134，公告参考10.99；收11.02",
                "公告按总股本摊薄；原价变动−22.83%，参考收益代理+0.27%，并非将市场跳空抹平",
            ],
            [
                "茅台2024-06-19",
                "前收1521.50，D=30.876，参考1490.62",
                "收1501：复权日收益约0.696%",
            ],
            [
                "茅台2020-02-03",
                "前收=参考1052.80；开盘985；q=1",
                "约−6.44%的真实跳空保留",
            ],
            [
                "000018 / 2013-06-21",
                "四价10.04 / 10.37 / 9.80 / 10.03",
                "次日参考10.03，去掉由旧错价产生的假复权",
            ],
        ],
    )
    d.add(
        f"旧持仓穿越审计发现的201个未确认行动日期已全部核对；又将检查扩展至完整候选池，补齐另外10个普通股事件。2020–2024沪深非ST股票的非恒等参考连接已全部核验。全表共补{correction['corrected_connections']}个连接，包括差异化分红、实际配股比例及个别更正公告。旧绩效因此撤回，新表、因子、标签、模型和账户全部重算；没有通过事后剔除这些股票来改善结果。仍未确认的连接断段，不冒称完整连续。"
    )
    d.figure(
        "moutai.png",
        "茅台2006–2024完整研究期的原价、供应商因子直接比例复权、行动核验复权。后两条是复权展示尺度；供应商曲线仅作机制对照。",
    )
    d.add(
        "**收益口径是参考价比例再投资代理。** 它不是逐账户收取红利、缴税和认购配股的完整现金流账本。回测不另加现金分红，以免重复计算；三份来源记录不会把同一行动重复应用。前收100、股息10、收99时，当前口径为99/90−1=10%，现金留账口径为(99+10)/100−1=9%，不能混称。"
    )
    d.add(
        "### 2.3 缺失、错值和因子\n\n日分钟总量小偏差允许保留；零股数的延续报价不作成交价。北交所80股、368元样本保留80股，使VWAP为4.60，而不是错误的3.68。六个成交状态错标日已按真实分钟量和正式15:00价修正，保留光一退4.56→0.88的真实大跌。\n\n61列覆盖动量、反转、波动、技术、流动性、价值、市值和质量代理；旧261列候选未全部重建，不冒充当前输入。长窗要求同段连续有效日，停牌或断点后重新预热。缺失在信号日有效截面用有限值中位数填补，全缺补0；原始无穷值保序，当前模型接口实际为0个无穷。Y不填补。PB/PS非正值按缺失处理；PE/现金流倍数的非零负值保留符号。"
    )
    d.add(
        "最终可直接读取`data/processed/a_share_end_to_end_v55/prepared_daily/year=YYYY/data.parquet`：原价、复权展示价、61个填补后的原值因子、六标签及资格标记在同一张表中。保留全部12,445,477行；训练/预测先取model_eligible，再按任务决定是否需要已成熟Y。该表的有效行已逐值核对，转float32后与本轮模型实际输入完全一致。不能把标签列或未来锚定的绝对展示价误作X。"
    )
    preparation = pd.read_csv(P / "inputs/preparation.csv")
    d.add(
        f"模型候选行中共填补{int(preparation.missing_filled.sum()):,}个原因子缺失单元；模型输入剩余NaN与正负无穷均为0。完整日表保留资格标记和填补前缺失数，Y和OHLC维持原有缺失；不能把收益标签缺失也当作因子填0。"
    )
    d.table(
        "代表因子；比例使用核验价格，成交单位不变。",
        ["类别", "例子 / 定义"],
        [
            ["动量、反转", r"$M_k=\widetilde C_t/\widetilde C_{t-k}-1$；反转取其负值"],
            [
                "波动、技术",
                r"$\sigma_k=\operatorname{std}(r,k)$，ddof=1；均线偏离$\widetilde C/MA_k-1$",
            ],
            [
                "流动性",
                r"$ILLIQ_k=10^8\operatorname{mean}(\lvert r\rvert/Amount,k)$；换手均值、量比",
            ],
            ["价值、市值", r"$EP=1/PE$、$BP=1/PB$、$SP=1/PS$；流通市值及其对数"],
            [
                "质量代理",
                r"$ROE_{proxy}=PB/PE$；$Margin_{proxy}=PS/PE$，均非完整财报口径",
            ],
        ],
    )
    d.add(
        f"PE/PB/PS等沿用已约定的供应商可用日假设。原文件没有逐值公告日期和修订版本，不能宣称这一部分通过了独立PIT证明。因子公式已用独立实现核对61列、{factor_sample}只证券，并对{correction['corrected_securities']}只行动修订证券追加截断未来复算；复权链与六标签则是全量检查。"
    )
    d.figure(
        "factor_correlation.png",
        "2010–2019每十个信号日采样一次，先计算当日RankX相关，再按日等权汇总为类别间平均绝对相关；同组排除自身相关。它用于诊断冗余，不用测试收益反选因子。",
    )
    d.figure(
        "factor_ic_groups.png",
        "每个切分只用训练期单因子绝对IC将61因子分十组、按训练IC定方向。组内RankX等权评分后先选全候选池最高10%，再统计测试期有标签样本相对全截面的五日均值；点和误差线为五切分中位及范围。收益重叠、未扣成本，不是组合回测。",
    )
    d.add(
        "训练IC强度与测试组收益的十组秩相关为："
        + "；".join(
            f"{r['label']} {r['group_monotonic_rank_correlation']:+.2f}"
            for r in factor_groups
        )
        + "。这是泛化诊断；组别不使用测试期IC，也不据此重新筛选本轮因子。"
    )
    d.add(
        f"## 3. 标签与模型：先对齐时钟，再比较\n\n### 3.1 两种五日标签与purge\n\nt日收盘后获得X。open5d对应t+1开盘至t+6开盘；close5d对应t+1、t+6的14:55柱末价。尾盘实际执行基准是14:50–14:55 VWAP，和柱末标签存在执行偏差，不能混称同一个价。open5d按固定协议使用官方开盘价，另作首五分钟VWAP对照。全日表可计算的close5d为{int(coverage.close5d.sum()):,}条，open5d为{int(coverage.open5d.sum()):,}条；标签缺失不会被回填成0，也不会在预测前删除对应股票。"
    )
    d.add(r"""$$
y^{open5d}_{i,t}=\frac{\widetilde O_{i,t+6}}{\widetilde O_{i,t+1}}-1,\qquad
y^{close5d}_{i,t}=\frac{\widetilde P^{14:55}_{i,t+6}}{\widetilde P^{14:55}_{i,t+1}}-1.
$$""")
    d.add(
        "成熟日保守设为t+7。每次拟合只接收known_date严格早于拟合边界的标签；不能只在原始行尾机械删除5行。五组静态训练均从2010开始，分别止于2020/2021/2022/2023/2024年初，测试各自起点至2024年底。无验证集，无自动超参搜索。每个信号日训练总权重相等；两标签有各自有效Y覆盖率，因此它们的训练行不完全相同，时钟对照也包含这部分覆盖差异。"
    )
    sample = pd.read_parquet(
        DATA / "daily/year=2024/data.parquet",
        filters=[
            ("instrument_id", "=", "sh.600519"),
            ("trade_date", "=", pd.Timestamp("2024-06-18")),
        ],
    ).iloc[0]
    sample_days = [pd.Timestamp(sample.entry_date), pd.Timestamp(sample.exit5d_date)]
    raw = pd.read_parquet(
        DATA / "history.parquet",
        filters=[
            ("instrument_id", "=", "sh.600519"),
            ("trade_date", "in", sample_days),
        ],
        columns=["trade_date", "open"],
    )
    windows = pd.read_parquet(
        DATA / "raw_windows.parquet",
        filters=[
            ("instrument_id", "=", "sh.600519"),
            ("trade_date", "in", sample_days),
        ],
        columns=["trade_date", "close"],
    )
    raw = raw.merge(windows, on="trade_date", validate="one_to_one").sort_values(
        "trade_date"
    )
    d.table(
        "一条固定样本：茅台2024-06-18信号。因子在该日收盘后可计算；两个五日标签均延后到下一交易日入场，数值为参考收益代理。",
        ["字段", "实际值"],
        [
            [
                "原始因子",
                f"20日动量{sample.momentum_20d:.6f}；60日波动{sample.volatility_60d:.6f}；EP{sample.earnings_yield_ttm:.6f}",
            ],
            [
                "入场日",
                str(sample.entry_date.date())
                + f"；官方开盘{raw.open.iloc[0]:.2f}元，14:55柱末{raw.close.iloc[0]:.2f}元",
            ],
            [
                "退出日",
                str(sample.exit5d_date.date())
                + f"；官方开盘{raw.open.iloc[1]:.2f}元，14:55柱末{raw.close.iloc[1]:.2f}元",
            ],
            ["open5d / close5d", f"{sample.open5d:.6%} / {sample.close5d:.6%}"],
            [
                "保守成熟标记",
                str(sample.label5d_known_date.date()) + "；拟合边界须晚于此日期",
            ],
        ],
    )
    d.add(
        "### 3.2 X与Y处理对照\n\nX比较原值、截面Rank、截面Z；原值在线性模型中只用训练期均值/标准差作数值缩放，树模型保留原值。X的Z不截尾。Y比较原始收益、减当日中位数、截面Z后截至±3、截面Rank。测试IC始终对原始未来收益计算。惩罚数值固定，变换也会改变有效收缩强度，比较对象是整套预处理配方。"
    )
    d.add(r"""$$
R_t(x_i)=2\frac{\operatorname{rank}_t(x_i)-1}{N_t-1}-1,\quad
Z_t(x_i)=\frac{x_i-\mu_t}{\sigma_t},\quad
y_t^{med}=y_t-\operatorname{median}_t(y),\quad
y_t^z=\operatorname{clip}(Z_t(y),-3,3),\quad y_t^{rank}=R_t(y).
$$""")
    d.add(
        "Rank采用平均平秩，Z的标准差按总体口径计算；常量列置0。X在下一交易日下单前，用t日因子和此前已公开的股票状态冻结候选截面。标签只在收益实现后用于训练，不能进入当时预测。"
    )
    core = modules.loc[modules.group.eq("core")]
    xpanel = pd.concat(
        [
            core.loc[core.model.isin(["ridge", "xgb"])],
            modules.loc[modules.group.eq("x")],
        ]
    )
    d.table(
        "只改X：IC为五切分中位数，Sharpe为中位数 [最小, 最大]；Y固定减中位数，持仓和执行固定。",
        ["模型", "X", "close IC", "close Sharpe", "open IC", "open Sharpe"],
        paired_rows(xpanel, ["raw", "rank", "z"], "x"),
    )
    d.add(paired_conclusion(xpanel, "x", "rank", ["raw", "z"]))
    ypanel = pd.concat(
        [
            core.loc[core.model.isin(["ridge", "xgb"])],
            modules.loc[modules.group.eq("y")],
        ]
    )
    d.table(
        "只改Y：X固定Rank。排序目标提升IC不一定提升成本后组合收益。",
        ["模型", "Y", "close IC", "close Sharpe", "open IC", "open Sharpe"],
        paired_rows(ypanel, ["raw", "median", "z", "rank"], "y"),
    )
    d.add(paired_conclusion(ypanel, "y", "median", ["raw", "z", "rank"]))
    d.add(
        "每组只改一个模块，最终只从实际完整回放过的组合中选择。不会把各表单项最好的一行直接拼接后，声称那个未经检验的组合也最好。"
    )
    d.add(
        "### 3.3 模型与无参数基线\n\n四个因子基线的方向和IC权重都只由训练期确定。等权先对齐正负方向；IC加权保留强弱，Rank/Z两条输入分别计算。没有用测试收益翻转因子符号。"
    )
    d.add(r"""$$
\rho_j=\frac{1}{|\mathcal T_j|}\sum_{d\in\mathcal T_j}\operatorname{Spearman}(X_{j,d},y_d),\quad
w_j^{eq}=\frac{\operatorname{sign}(\rho_j)}{\sum_k|\operatorname{sign}(\rho_k)|},\quad
w_j^{IC}=\frac{\rho_j}{\sum_k|\rho_k|},\quad s_i=\sum_j w_j Z_{i,j}\ \text{或}\ \sum_jw_j R_{i,j}.
$$""")
    d.table(
        "固定经验参数；日期等权回归损失，截距不惩罚。直方图GBDT不是另一套验证集调参。",
        ["模型", "参数"],
        [
            ["OLS / Ridge", "全61列；Ridge归一化平方损失惩罚0.01"],
            [
                "Lasso / ElasticNet",
                "α=0.00002；α=0.00004、L1比例0.5；L1解用凸目标驻点条件验收",
            ],
            [
                "XGBoost",
                "300树、深5、lr=.035、min_child_weight=256、subsample=.75、colsample=.8、λ=100、hist128",
            ],
            ["直方图GBDT", "240轮、深6、31叶、lr=.04、叶样本≥256、L2=1；关闭自动早停"],
            [
                "CatBoost",
                "240轮、深6、lr=.04、L2=100、Bernoulli采样.75、RMSE；不传验证集",
            ],
            [
                "RF / ExtraTrees",
                "128树、深12、叶样本≥256、max_features=.5；bootstrap、每树采样10%（固定计算预算，不按收益选择）",
            ],
            ["随机性", "seed=42；树样本权重均值为1，避免改变正则与最小叶权重的含义"],
        ],
    )
    rows = []
    for model in [*CFG["factor_baselines"], *CFG["models"]]:
        cells = [NAMES[model]]
        for label in CFG["labels"]:
            g = core.loc[core.model.eq(model) & core.label.eq(label)]
            ic = [
                json.loads((P / "fits" / v / "receipt.json").read_text())["result"][
                    "rank_ic"
                ]
                for v in g.fit_id
            ]
            cells += [f"{np.median(ic):.4f}", summary(g.sharpe)]
        rows.append(cells)
    d.table(
        "模型面板：全部采用RankX、Y减中位数、同一等权缓冲组合，禁止将模型差异和执行改动混在一起。",
        ["模型", "close IC", "close Sharpe", "open IC", "open Sharpe"],
        rows,
    )
    ranked = core.groupby("model").sharpe.median()
    best_factor = ranked.loc[CFG["factor_baselines"]].idxmax()
    best_model = ranked.loc[CFG["models"]].idxmax()
    a = core.loc[core.model.eq(best_model)].set_index(["label", "cut"]).sharpe
    b = core.loc[core.model.eq(best_factor)].set_index(["label", "cut"]).sharpe
    delta = a - b
    d.add(
        f"本面板中位表现最好的模型是{NAMES[best_model]}，最好的因子基线是{NAMES[best_factor]}；前者在10组配对中{int(delta.gt(0).sum())}组领先，Sharpe差中位数{delta.median():+.3f}。这描述当前61列输入和固定经验参数，不代表各架构的能力上限。"
    )
    d.figure(
        "ic_sharpe.png",
        "同一面板的预测与交易表现。IC没有包含交易成本、价格限制或持仓路径，不能用它替代策略收益。",
    )
    d.figure(
        "score_deciles.png",
        "最终框架2020切分的预测分数组合：先对完整候选池分十组，再统计有标签样本的每日组均值并按日平均。五日标签重叠、未扣成本，此图仅检验排序关系，不是可交易净值。",
    )
    rows = []
    for model in ["xgb_shallow", "xgb", "xgb_deep", "rf_shallow", "rf", "rf_deep"]:
        cells = [model]
        for label in CFG["labels"]:
            g = modules.loc[
                modules.model.eq(model)
                & modules.label.eq(label)
                & modules.cut.eq("2020-01-01")
                & modules.group.isin(["core", "depth"])
            ]
            cells.extend([f"{g.sharpe.iloc[0]:.3f}", f"{g.cagr.iloc[0]:.1%}"])
        rows.append(cells)
    d.table(
        "小范围树深敏感性，仅2020静态切分；XGB深3/5/7，RF深8/12/16，其余参数相同。它不是五组稳健性结论。",
        ["模型深度", "close Sharpe", "close CAGR", "open Sharpe", "open CAGR"],
        rows,
    )
    d.add(
        "树深敏感性仅检验‘更深是否自然更好’；不据这一段结果为每个测试时期单独选深度。共同框架的主模型参数保持预先固定值。"
    )
    d.add(
        "### 3.4 静态、扩展和滚动训练\n\n扩展训练固定起点2010；滚动训练保留最近5或8年信号日。每1、3、6个日历月更新一次，块内模型固定。旧测试行只有在收益已经成熟后才能进入后续训练；每种方案、每个切分都重新以现金起步。不同更新块长度共用同一边界的模型，静态对照另行训练留档；复用预测不等于复用未来信息。"
    )
    policies = modules.loc[modules.group.eq("training")]
    rows = []
    for regime, span in [("static", 0)] + [
        (r, m) for r in ["expanding", "rolling5", "rolling8"] for m in [1, 3, 6]
    ]:
        cells = ["静态" if regime == "static" else f"{regime}/{span}月"]
        for label in CFG["labels"]:
            for model in ["ridge", "xgb"]:
                g = (
                    core.loc[core.label.eq(label) & core.model.eq(model)]
                    if regime == "static"
                    else policies.loc[
                        policies.label.eq(label)
                        & policies.model.eq(model)
                        & policies.regime.eq(regime)
                        & policies.months.eq(span)
                    ]
                )
                assert len(g) == 5
                cells.append(summary(g.sharpe))
        rows.append(cells)
    d.table(
        "只改训练策略：五切分成本后Sharpe。X/Y和等权组合固定，不能把更新时间收益归给模型结构。",
        ["训练 / 更新块", "close Ridge", "close XGB", "open Ridge", "open XGB"],
        rows,
    )
    baseline = (
        core.loc[core.model.isin(["ridge", "xgb"])]
        .set_index(["label", "model", "cut"])
        .sharpe
    )
    policy_stats = []
    for (regime, span), g in policies.groupby(["regime", "months"]):
        diff = g.set_index(["label", "model", "cut"]).sharpe - baseline
        policy_stats.append(
            (float(diff.median()), regime, int(span), int(diff.gt(0).sum()))
        )
    change, regime, span, wins = max(policy_stats)
    d.add(
        f"相对静态训练，配对差中位数最大的更新方案为{regime}/{span}月，ΔSharpe={change:+.3f}，20组中{wins}组改善。更新频繁是否有效必须看这些成本后配对结果，而非默认更新越快越好。"
    )
    d.add(
        "## 4. 持仓：预测分数到模拟库存\n\n五个目标袖每天轮换更新一个；每袖两次刷新相隔五个交易日。只多/只空每次选200只；多空每侧100只。旧成员仍在各侧前2K时优先保留，目标股数变化不超过10%不调整。五袖先汇总成逐股净目标，再扣实际库存，避免为了旧批次到期、新批次入场制造无意义对敲。\n\n99%是目标总敞口，不保证成交。未成交目标在有效期内持续维护，刷新或状态失效时替换。t+1至t+6是标签区间；模拟库存可因新预测续持或退出受限而超过五天，不能把它说成每笔都严格五天清仓。袖间按执行时钟价格转移所有权，不产生交易收益；实际总现金与逐股库存始终保留，五袖收益贡献之和逐日等于总账户收益。"
    )
    d.add(r"""$$
u_i^{rank}=\tfrac12+\operatorname{PctRank}(s_i),\quad
u_i^{softmax}=e^{\operatorname{clip}(Z(s_i),-3,3)},\quad
u_i^{invvol}=u_i^{rank}/\max(\sigma_i,0.005),\qquad
w_i=g\frac{u_i}{\sum_j u_j}.
$$""")
    d.add(
        "等权取u=1。分数后处理另比较原始模型排序与‘Rank分数减0.65倍三项波动率Rank均值’；后者改变股票排序，不是控制总仓位的市场头。仅排序选TopK时，单调变换不改变成员；选中后如何加权才会改变组合。"
    )
    port = modules.loc[modules.group.eq("portfolio")]
    rows = []
    for weight in CFG["portfolio"]["weights"]:
        for risk in [0.0, 0.65]:
            cells = [weight, f"{risk:g}"]
            for label in CFG["labels"]:
                for model in ["ridge", "xgb"]:
                    g = port.loc[
                        port.weights.eq(weight)
                        & port.risk.eq(risk)
                        & port.label.eq(label)
                        & port.model.eq(model)
                    ]
                    cells.append(f"{g.sharpe.median():.3f}")
            g = port.loc[port.weights.eq(weight) & port.risk.eq(risk)]
            cells.append(f"{g.annual_turnover.median():.1f}")
            rows.append(cells)
    d.table(
        "持仓对照：每格为五切分中位Sharpe；最后一列为两标签、两模型、五切分的中位双边年换手倍数。",
        [
            "权重",
            "风险扣分",
            "close Ridge",
            "close XGB",
            "open Ridge",
            "open XGB",
            "年换手",
        ],
        rows,
    )
    baseline = (
        port.loc[port.weights.eq("equal") & port.risk.eq(0)]
        .set_index(["label", "model", "cut"])
        .sharpe
    )
    comparisons = []
    for (weight, risk), g in port.groupby(["weights", "risk"]):
        diff = g.set_index(["label", "model", "cut"]).sharpe - baseline
        comparisons.append(
            (float(diff.median()), weight, float(risk), int(diff.gt(0).sum()))
        )
    change, weight, risk, wins = max(comparisons)
    d.add(
        f"相对等权、不扣风险分的组合，配对改善中位数最高的是{weight}、风险扣分{risk:g}：ΔSharpe={change:+.3f}，20组中{wins}组改善。最终仍要求它与其他模块组合后的真实账户结果成立。"
    )
    d.figure(
        "portfolio.png",
        "权重与风险扣分的成本后收益—换手对照。所有组合保留同一目标敞口和成交约束，降低换手不靠主动空仓。",
    )
    liq = modules.loc[modules.group.eq("liquidity")].copy()
    base = core.loc[core.model.isin(["ridge", "xgb"])].assign(adv_floor_cny=0.0)
    liq = pd.concat([base, liq], ignore_index=True)
    rows = []
    for floor in [0.0, 20000000.0, 50000000.0, 100000000.0]:
        g = liq.loc[liq.adv_floor_cny.eq(floor)]
        cells = ["无门槛" if not floor else f"{floor/1e4:.0f}万元/日"]
        for label in CFG["labels"]:
            for model in ["ridge", "xgb"]:
                cells.append(
                    summary(g.loc[g.label.eq(label) & g.model.eq(model), "sharpe"])
                )
        cells.extend(
            [f"{g.mean_gross.mean():.1%}", f"{g.annual_turnover.median():.1f}"]
        )
        rows.append(cells)
    d.table(
        "仅改股票流动性门槛：沿用同一预测、等权缓冲组合及执行约束。ADV来自下单前已知的过去至多20个交易日成交额，禁止用当前窗口量挑选股票。每格为五切分Sharpe中位及范围。",
        [
            "最低日均成交额",
            "close Ridge",
            "close XGB",
            "open Ridge",
            "open XGB",
            "平均敞口",
            "年换手",
        ],
        rows,
    )
    d.add(
        paired_conclusion(
            liq, "adv_floor_cny", 0.0, [20000000.0, 50000000.0, 100000000.0]
        )
    )
    d.add(
        "## 5. 回测：时间、费用、容量与边界\n\n### 5.1 开盘和尾盘是两套执行时钟\n\n开盘订单用前收盘参考价及已确认公司行动确定股数，不能看到实际开盘价后再反算竞价订单。尾盘用14:45已知报价，在14:50–14:55窗口模拟成交，保留相对已知报价±1%的保护。开盘不套用这条尾盘保护，否则会误拒绝正常跳空。两种账户均在正式收盘计净值。"
    )
    d.add(
        "开盘订单在撮合前按已知涨跌停限价及费用冻结资金。同轮卖出收入、未成交订单释放的额度、较低成交价节省的额度均不用于追补其他竞价订单；剩余目标下轮重新提交。买券还券可使用该空仓已有的受限卖空款和现金担保，这是单列的经纪账户假设。官方开盘场景记录09:20提交、09:25条件竞价成交；首五分钟量只作事后容量代理，不能称为09:25已观测到的竞价量。首柱VWAP对照保留相同的资金冻结规则。"
    )
    d.add(r"""$$
\Delta V_d=\underbrace{\sum_iq^{old}_{i,d}(O_{i,d}-C^{ref}_{i,d-1})}_{\text{隔夜盈亏}}
+\underbrace{\sum_iq^{old}_{i,d}(C_{i,d}-O_{i,d})+\sum_{f\in fills}\Delta q_f(C_{i(f),d}-p_f)}_{\text{日内盈亏，包含成交价偏移}}
-F_d-B_d,\qquad R_d=\Delta V_d/V_{d-1}.
$$""")
    d.add(
        "q为该参考收益代理账户的股数；F为费用，B为借券费。公司行动先按核验参考价统一库存单位，并保留分币残差。开盘首日旧持仓为0，因此只有成交后的日内收益；之后先算旧仓隔夜，再算调整后的日内收益。尾盘同样按模拟成交时钟维护存量。滑点已经进入成交价，不能再从净值重复扣一次。"
    )
    d.table(
        "费用和撮合最终口径；公开费率与券商、滑点假设分开说明。",
        ["项目", "口径"],
        [
            ["卖出印花税", "2023-08-28前10bp，其后5bp；买入0"],
            ["过户费", "沪深2022-04-29前0.20bp，其后0.10bp；北交所另按历史档"],
            [
                "佣金",
                "券商净佣金假设2.313bp，加当时经手/证管费；每子单最低5元。不是已核实的历史券商合同",
            ],
            ["容量", "同股同窗买卖共享实际股数的5%；部分成交，余量留在目标差额"],
            [
                "滑点",
                "至少2bp半价差并设半tick底线；使用滞后波动、ADV和累积参与量的平方根冲击",
            ],
            [
                "交易约束",
                "T+1、历史涨跌停、ST/*ST、停牌、退市、新股上市满30个日历日；缺报价不等于退市",
            ],
            [
                "异常持仓",
                "新增异常状态触发退出；ST卖出另加50bp折价假设；确认退市的多仓终值0，空头负债不自动消失",
            ],
        ],
    )
    d.add(
        "**官方开盘价是条件场景。** 09:30–09:35的5%股数上限只是竞价容量代理；五分钟数据没有逐笔队列，无法证明这个量能按开盘价成交。主结果按官方开盘价加不利价差/冲击计价，同时列首五分钟VWAP敏感性，不能把竞价假设当成已经被数据验证。\n\n只空与多空假设所有目标有券可借，年费8%、按日历天计提，卖空收入受限并另留100%现金抵押；卖空开仓价不得低于当时参考价代理。历史逐股券源、费率和召回未核验；任何未解决保证金缺口及退市空头都单列，不能算作已通过实盘验收。空头卖出所得不是自由闲置现金，仓位看实际总敞口而非现金余额。"
    )
    rows = []
    for (label, model, direction), g in final.loc[final.group.eq("final")].groupby(
        ["label", "model", "direction"]
    ):
        rows.append(
            [
                label,
                NAMES[model],
                direction,
                summary(g.sharpe),
                summary(g.cagr, True),
                summary(g.calmar),
                f"{g.max_drawdown.max():.1%}",
                f"{g.mean_gross.mean():.1%}",
                f"{(g.mean_long-g.mean_short).mean():+.1%}",
            ]
        )
    d.add("## 6. 最终组合与检验结果")
    d.add(
        f"共同框架采用{human}，来自完整回放的研究候选，不是把未测组合拼起来。选择分数为20个只多账户的中位Sharpe加0.25倍最差Sharpe，平均实际敞口至少70%；空头结果不参与挑框架。最终仍分别展示Ridge与XGBoost，检验改善是否只依赖单一模型。"
    )
    d.table(
        "最终三种方向、两种标签、两模型的五切分统计。回撤取五组最差；敞口均值剔除首20个建仓日，仅作诊断，净值指标不剔除任何建仓日。空头为条件模拟。",
        [
            "标签",
            "模型",
            "方向",
            "Sharpe",
            "CAGR",
            "Calmar",
            "最差回撤",
            "实际总敞口",
            "实际净敞口",
        ],
        rows,
    )
    d.add(
        "多空两侧的成交限制不同，因此目标各49.5%不保证实际市场中性，须同时看净敞口。测试末日按正式收盘价计未平仓市值，不利用研究期外的退出价格，也不假装已强制清仓。"
    )
    by_direction = chosen.groupby("direction").sharpe.median()
    d.add(
        "三种方向的20账户Sharpe中位数为："
        + "；".join(
            f"{key} {by_direction[key]:.3f}" for key in ["long", "short", "long_short"]
        )
        + "。不能仅因允许空头就预设一定改善，借券条件也不能被研究期较高Sharpe替代。"
    )
    d.figure(
        "final_nav.png",
        "最终共同框架，2020年切分至2024年底的参考收益代理下的资金净值；每条线从1亿元现金开始，含费用、容量、滑点和条件借券成本。沪深300为未扣成本的价格指数，非含息基准。",
    )
    concentration = []
    for label in CFG["labels"]:
        for model in ["ridge", "xgb"]:
            row = chosen.loc[
                chosen.label.eq(label)
                & chosen.model.eq(model)
                & chosen.direction.eq("long")
                & chosen.cut.eq("2020-01-01")
            ].iloc[0]
            q = pd.read_parquet(
                P / "accounts" / row.id / "positions.parquet",
                columns=["trade_date", "value"],
            )
            q = q.loc[q.value.gt(0)]
            n = pd.read_parquet(
                P / "accounts" / row.id / "nav.parquet", columns=["trade_date", "nav"]
            )
            exposure = q.groupby("trade_date").agg(
                names=("value", "size"),
                largest=("value", "max"),
                total=("value", "sum"),
                squares=("value", lambda v: float(np.square(v).sum())),
            )
            exposure = exposure.join(n.set_index("trade_date"))
            concentration.append(
                [
                    label,
                    NAMES[model],
                    f"{exposure.names.median():.0f}",
                    f"{(exposure.largest/exposure.nav).max():.2%}",
                    f"{(exposure.total**2/exposure.squares).median():.0f}",
                ]
            )
    d.table(
        "实际持仓分散度，2020起始的只多账户。有效持仓数为投资市值归一权重的逆HHI；这些是回放结果，不是额外施加的个股上限。",
        ["标签", "模型", "持股数中位", "最高单股权重", "有效持仓数中位"],
        concentration,
    )
    from analyze_framework_review_v35 import metrics

    annual = []
    annual_curves = {}
    for label in CFG["labels"]:
        for model in ["ridge", "xgb"]:
            row = chosen.loc[
                chosen.label.eq(label)
                & chosen.model.eq(model)
                & chosen.direction.eq("long")
                & chosen.cut.eq("2020-01-01")
            ].iloc[0]
            nav = pd.read_parquet(P / "accounts" / row.id / "nav.parquet")
            nav["year"] = pd.to_datetime(nav.trade_date).dt.year
            annual_curves[label, model] = nav
    bm = benchmark()
    for year in range(2020, 2025):
        cells = [str(year)]
        for label in CFG["labels"]:
            for model in ["ridge", "xgb"]:
                g = annual_curves[label, model]
                r = g.loc[g.year.eq(year), "return"].to_numpy()
                sh = (252**0.5) * r.mean() / r.std(ddof=1)
                cells.append(f"{sh:.3f} / {np.prod(1+r)-1:.1%}")
        b = bm.loc[bm.index.year == year]
        cells.append(f"{np.prod(1+b)-1:.1%}")
        annual.append(cells)
    d.table(
        "不重叠年度诊断：同一2020起始账户逐年观察，不在年初重置资金。策略各格为年度Sharpe / 年累计收益；指数仅列价格涨跌。它补充五个相互重叠切分，仍属研究期。",
        ["年度", "close Ridge", "close XGB", "open Ridge", "open XGB", "沪深300价格"],
        annual,
    )
    d.figure(
        "drawdown_exposure.png",
        "最终只多账户的回撤与实际总敞口，检验净值是否主要来自空仓，以及改善收益时付出的回撤。",
    )
    rows = []
    for model in ["ridge", "xgb"]:
        for direction in ["long", "short", "long_short"]:
            a = final.loc[
                final.group.eq("final")
                & final.label.eq("open5d")
                & final.model.eq(model)
                & final.direction.eq(direction)
            ]
            b = final.loc[
                final.group.eq("open_execution")
                & final.model.eq(model)
                & final.direction.eq(direction)
            ]
            rows.append(
                [
                    NAMES[model],
                    direction,
                    summary(a.sharpe),
                    summary(b.sharpe),
                    summary(a.cagr, True),
                    summary(b.cagr, True),
                ]
            )
    d.table(
        "同一open5d预测和目标：官方开盘成交假设与首五分钟VWAP执行对照。包含同样的费用和冲击，容量均用首柱量代理。",
        ["模型", "方向", "官方开盘Sharpe", "首5m VWAP Sharpe", "官方CAGR", "首5m CAGR"],
        rows,
    )
    aa = (
        final.loc[final.group.eq("final") & final.label.eq("open5d")]
        .set_index(["model", "direction", "cut"])
        .sharpe
    )
    bb = (
        final.loc[final.group.eq("open_execution")]
        .set_index(["model", "direction", "cut"])
        .sharpe
    )
    d.add(
        f"官方开盘假设相对首五分钟VWAP，30组配对的Sharpe差中位数为{(aa-bb).median():+.3f}。这衡量执行价敏感性，不能反向证明竞价量假设真实。"
    )
    rows = []
    for setting, value in [
        ("base", 0),
        ("capacity", 0.025),
        ("capacity", 0.1),
        ("impact", 0.25),
        ("impact", 1.0),
    ]:
        cells = [
            "主口径：容量5%、冲击系数0.5" if setting == "base" else f"{setting}={value}"
        ]
        for label in CFG["labels"]:
            if setting == "base":
                g = final.loc[
                    final.group.eq("final")
                    & final.label.eq(label)
                    & final.direction.eq("long")
                    & final.cut.eq("2020-01-01")
                ]
            else:
                col = "participation" if setting == "capacity" else "impact_coefficient"
                g = final.loc[
                    final.group.eq(setting)
                    & final.label.eq(label)
                    & final[col].eq(value)
                ]
            cells.append(f"{g.sharpe.median():.3f} / {g.cagr.median():.1%}")
        rows.append(cells)
    d.table(
        "执行敏感性：2020切分，两模型的中位Sharpe / CAGR。只改容量或冲击，不能称滑点已完成实证校准。",
        ["场景", "close5d", "open5d"],
        rows,
    )
    d.add(
        f"### 验收边界\n\n{acceptance['models_checked']}次拟合均检查了样本数、成熟日、测试边界和预测完整性；{acceptance['accounts_checked']}个账户均复核了现金、库存、容量、净值及五袖贡献。出现过保证金缺口的条件场景有{acceptance['conditional_margin_unresolved']}个，须与普通已平衡账户区分。\n\n研究版数据可固定使用；完整实盘证明仍受参考价收益代理与实际权益到账差异、未确认公司行动断段、供应商财务时点、竞价量和历史券源缺失限制。沪深300价格指数只作行情背景；本报告不把参考价再投资收益与无息指数之差直接宣称已证实的经济alpha。多轮选择也会产生研究期过拟合风险，不能通过更换措辞消除。"
    )
    d.add(
        "### 复核入口\n\n[固定实验协议](config/end_to_end_v55.yaml)、[全部61列输入](config/final_factor_columns_v32.yaml)、[数据验收脚本](scripts/audit_action_rebuild_v54.py)、[模型实验](scripts/research_end_to_end_v51.py)、[时钟账户](scripts/replay_end_to_end_v51.py)。完整数据、模型和逐笔账本仅留本地，不上传仓库。"
    )
    text = "\n\n".join(d.parts) + "\n"
    previous = ROOT / "PROJECT.md"
    if not (P / "previous_report.md").exists():
        (P / "previous_report.md").write_text(previous.read_text())
    previous.write_text(text)
    write_json(
        P / "report_receipt.json",
        dict(
            source_sha256=digest(__file__),
            report_sha256=digest(previous),
            tables=d.tables,
            figures=d.figures,
            data_release_sha256=digest(P / "data_release.json"),
            acceptance_sha256=digest(P / "acceptance.json"),
            holdout_accessed=False,
        ),
    )
    print("Single report written", d.tables, d.figures, flush=True)


if __name__ == "__main__":
    publish()
