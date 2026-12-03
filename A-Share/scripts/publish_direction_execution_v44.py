"""Build the single, logically ordered report from the complete matched experiment."""

from pathlib import Path
import gzip
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.research_review import digest, checked_file
from fit_rich_factor_study import write_json
from research_direction_execution_v44 import ROOT, P, CFG
from report_version import MARKER

FIG = ROOT / "docs/figures/direction_execution_v44"
PROFILES = {"strict": "严格", "relaxed": "宽松", "ideal": "理想"}
DIRECTIONS = {"long": "只多", "short": "只空", "long_short": "多空"}


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(map(str, headers)) + " |",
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
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for i, model in enumerate(CFG["models"]):
        for j, kind in enumerate(["连续账户", "五组中位数"]):
            a = axes[i, j]
            vals = np.array(
                [
                    [
                        (
                            float(
                                c.loc[
                                    c.model.eq(model) & c.variant.eq(f"{e}_{d}"),
                                    "sharpe",
                                ].iloc[0]
                            )
                            if j == 0
                            else float(
                                s.loc[
                                    s.model.eq(model) & s.variant.eq(f"{e}_{d}"),
                                    "sharpe",
                                ].median()
                            )
                        )
                        for d in DIRECTIONS
                    ]
                    for e in PROFILES
                ]
            )
            a.imshow(vals, cmap="RdYlGn", vmin=0, vmax=3.3, aspect="auto")
            a.set_xticks(range(3), list(DIRECTIONS.values()))
            a.set_yticks(range(3), list(PROFILES.values()))
            a.set_title(f"{model.upper()} · {kind} Sharpe")
            for y in range(3):
                for x in range(3):
                    a.text(
                        x, y, f"{vals[y,x]:.3f}", ha="center", va="center", fontsize=13
                    )
    fig.savefig(FIG / "matrix.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    colors = ["#2764a5", "#d8772b", "#21845a"]
    for col, e in enumerate(["strict", "ideal"]):
        for model, ls in [("xgb", "-"), ("ridge", "--")]:
            for d, color in zip(DIRECTIONS, colors):
                n = pd.read_parquet(P / f"continuous/{model}__{e}_{d}/nav.parquet")
                v = n.nav / 1e8
                label = f"{model.upper()} {DIRECTIONS[d]}"
                axes[0, col].plot(
                    n.trade_date, v, color=color, ls=ls, label=label, lw=1
                )
                dd = v / v.cummax() - 1
                axes[1, col].plot(n.trade_date, dd * 100, color=color, ls=ls, lw=1)
        axes[0, col].axhline(1, color="gray", lw=0.7, label="现金：零利息")
        axes[0, col].set_title(f"{PROFILES[e]}：扣交易费与借券费净值")
        axes[0, col].set_yscale("log")
        axes[0, col].legend(fontsize=8, ncol=2)
        axes[1, col].set_title("收盘回撤（%）")
        for a in axes[:, col]:
            a.grid(alpha=0.2)
    fig.savefig(FIG / "nav_drawdown.png", dpi=170)
    plt.close(fig)
    m = pd.read_parquet(P / "market_nav.parquet")
    fig, ax = plt.subplots(figsize=(11, 3.8), layout="constrained")
    for sid, name in [
        ("sh.000300", "沪深300"),
        ("sh.000905", "中证500"),
        ("sh.000852", "中证1000"),
    ]:
        ax.plot(m.index, m[sid], label=name)
    ax.axhline(1, color="gray", ls="--", label="现金：零利息")
    ax.legend(ncol=4)
    ax.grid(alpha=0.2)
    ax.set_title("市场背景：价格指数，2020-01-02 收盘 = 1（不含股息）")
    fig.savefig(FIG / "market.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 3.4), layout="constrained")
    ax.axis("off")
    boxes = [
        ("交易日 t 收盘后", "日线 → 原始因子\n当日截面填补 / RankX"),
        ("冻结模型", "5日相对收益预测\n风险调整后截面排序"),
        ("t+1 盘中决策", "14:45 已知价格 / 状态\n五袖目标股数 / 缓冲带"),
        ("t+1 尾盘成交", "14:49 提交\n14:50–14:55 模拟成交"),
        ("每日收盘记账", "实际成交 → 持仓\n费用 / 借券 / 净值"),
    ]
    for i, (title, body) in enumerate(boxes):
        x = 0.01 + i * 0.2
        ax.text(
            x + 0.09,
            0.64,
            title + "\n\n" + body,
            ha="center",
            va="center",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=.6", facecolor="#eaf0f5", edgecolor="#6388a8"
            ),
            transform=ax.transAxes,
        )
        if i < 4:
            ax.annotate(
                "",
                xy=(x + 0.205, 0.64),
                xytext=(x + 0.175, 0.64),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="#345"),
            )
    ax.text(
        0.5,
        0.1,
        "训练标签另走成熟检查：t+1 入场 → t+6 退出 → t+7 可训练；历史账户只用当时已冻结的模型。",
        ha="center",
        transform=ax.transAxes,
        fontsize=11,
    )
    fig.savefig(FIG / "flow.png", dpi=170)
    plt.close(fig)


def build_report(c, s):
    rows = []
    for model in CFG["models"]:
        for e in PROFILES:
            for d in DIRECTIONS:
                v = f"{e}_{d}"
                r = c.loc[c.model.eq(model) & c.variant.eq(v)].iloc[0]
                f = s.loc[s.model.eq(model) & s.variant.eq(v)].sharpe
                rows.append(
                    [
                        model.upper(),
                        PROFILES[e],
                        DIRECTIONS[d],
                        f"{r.sharpe:.3f}",
                        f"{r.cagr:.2%}",
                        f"{r.calmar:.3f}",
                        f"{r.max_drawdown:.2%}",
                        f"{f.median():.3f} [{f.min():.3f}, {f.max():.3f}]",
                    ]
                )
    results = table(
        [
            "模型",
            "成交",
            "方向",
            "连续 Sharpe",
            "CAGR",
            "Calmar",
            "最大回撤",
            "五组 Sharpe 中位数 [最小,最大]",
        ],
        rows,
    )
    riskrows = []
    for _, r in c.loc[c.execution.eq("strict")].iterrows():
        riskrows.append(
            [
                r.model.upper(),
                DIRECTIONS[r.direction],
                f"{r.mean_long:.1%} / {r.mean_short:.1%}",
                f"{r.mean_free_cash_weight:.1%}",
                f"{r.annual_turnover:.2f}",
                int(r.margin_deficit_days),
                f"{r.max_margin_deficit/1e4:.1f}",
                int(r.unresolved_closed_shorts),
                f"{max(0., r.terminal_unresolved_short_value)/1e4:.1f}",
            ]
        )
    risks = table(
        [
            "模型",
            "方向",
            "平均多 / 空敞口",
            "平均自由现金/NAV",
            "年双边换手",
            "保证金不足天数",
            "最大不足/万元",
            "期末退市空头数",
            "未结负债/万元",
        ],
        riskrows,
    )
    price = pd.read_csv(P / "price_quality.csv")
    strictprice = price.loc[price.variant.str.startswith("strict_")]
    assert strictprice.outside_daily_range_count.sum() == 0
    assert strictprice.nontrading_day_fill_count.sum() == 0
    x = c.loc[c.model.eq("xgb")].set_index("variant")
    r = c.loc[c.model.eq("ridge")].set_index("variant")
    return rf"""# A 股截面选股研究

{MARKER}

> 更新：2026-12-03。唯一研究报告；代码和参数可公开，本地行情、模型及逐笔账本不上传。当前主结果为 **2020–2024 历史研究段的 108 个同口径账户**。

## 1. 项目要回答什么

研究每天收盘后取得的股票因子，能否预测下一交易日起的相对收益，并在费用、成交和持仓约束下转化为净收益。流程覆盖公开数据采集、因子、严格时序、模型、组合和逐笔账户。

当前结论分三层：

- **现金不是空头。** 零利息假设下，空仓累计收益为 0；零波动使现金 Sharpe 无定义，不能报成正收益。空头则承担上涨损失、借券费和保证金风险。
- **市场并非五年一直下跌。** 2020-01-02 收盘至 2024-12-31，沪深300价格指数 −5.23%，中证500 +6.70%，中证1000 +4.95%。2022、2023 普遍下跌，不能据此推断整个区间的单多收益必然低。
- **当前排序信号在两端都有信息，但做空可实现性未获证明。** 严格撮合下，XGB 的只多 / 只空 / 多空 Sharpe 为 **{x.loc['strict_long','sharpe']:.3f} / {x.loc['strict_short','sharpe']:.3f} / {x.loc['strict_long_short','sharpe']:.3f}**；Ridge 为 **{r.loc['strict_long','sharpe']:.3f} / {r.loc['strict_short','sharpe']:.3f} / {r.loc['strict_long_short','sharpe']:.3f}**。这不是“全市场下跌所以做空赚钱”的证明，而是选中股票、市场路径和约束的共同结果。

**这些结果来自哪里？** 本轮只使用 2020–2024 历史研究段，未新增运行 2025–2026。旧现金偏重方案曾评估 2025–2026，旧项目还查看过部分历史结果；因此整个项目不能宣称拥有从未看过的独立测试集。当前隔离是访问限制，不会抹去此前查看记录。

![完整研究时序](docs/figures/direction_execution_v44/flow.png)

## 2. 数据：收集了什么，保留了什么

### 2.1 两份数据及其用途

| 数据层 | 主要内容 | 用途 |
|---|---|---|
| 日频证券日表 | 原始 OHLC、昨收、成交股数、成交金额、换手、状态、供应商估值倍数；因子及对齐标签 | 模型训练和每日打分 |
| 五分钟证券日表 | 统一窗口的原始 OHLC、股数、金额及同日复权比例、来源和质量标记 | 构建尾盘收益标签、模拟成交；不直接作为当前模型输入 |

| 规模与边界 | 当前记录 |
|---|---|
| 原始日线归档 | 2006-01-04 至 2026-11-25，16,428,911 行 |
| 当前修订研究日线 | 2010-01-04 至 2024-12-31，12,445,477 行 |
| 历史点时合资格输入 | 11,447,126 行；1d / 5d 标签有效行分别为 11,361,229 / 11,298,247 |
| 实际模型输入 | 61 列 RankX；候选原始因子库 261 列 |

这些行数对应不同层级，不能互相当作覆盖率。原始归档延伸到 2026 不代表本轮访问了其收益。2006–2009 仅用于能够取得的日线预热和归档，分钟覆盖不足，已退出主研究区间；新股和分段重启仍可能产生长窗口缺失。

### 2.2 免费数据的拼接和检查

| 数据 | 免费公开来源与处理 |
|---|---|
| 日线、估值、状态 | BaoStock；保留原始价格与昨收，按稳定证券标识连接历史记录 |
| 早期分钟补档 | OpenFinMind 五分钟、StockChina-Minute / 微盛公开分钟归档 |
| 2010 年后分钟主档 | neigezhu 公开分钟归档；yuanbosz、suncong、通达信等补充证券日 |
| 较近日期续档 | ModelScope 公开逐笔、CryUshio 五分钟及通达信 / BaoStock 可取得部分 |

下载按证券日保存来源、文件大小和哈希，限频、断点续传、失败退避，缺档尝试替代源。逐笔/一分钟聚合为五分钟，采用北京时间和**窗口结束时间**；开盘集合竞价并入 09:35，收盘竞价并入 15:00。稳定证券标识包含退市和更名历史，不能用今天的上市名单回填过去股票池。

验收区分“没有文件”“有柱但字段非法”“成交量小差异”。成交股数统一为股，金额为元；价格正数、OHLC 顺序、时间唯一、有效成交窗口、调整段一致是基本要求。日分钟总量的小差异不作为一票否决；零成交延续报价不能冒充成交 VWAP。

已修正的关键问题：

| 问题 | 修订及传导范围 |
|---|---|
| `sz.000018` 2013-06-21 日线错价 | 9.92 修为 10.03，重建日线、参考调整比例、因子和标签，已接入主训练链 |
| 北交所不足一手被错误取整 | 例如实际 80 股、368 元，不能存成 100 股后算出 3.68 元；可唯一还原时恢复股数，否则标记不可用 |
| 尾盘只有延续报价、无成交 | 不生成成交 VWAP 标签；严格/宽松撮合不按该报价制造成交，理想框架允许参考报价回退并单独统计 |

当前训练矩阵有限值检查通过。严格连续账户的基础成交价日线越界数为 **{int(strictprice.outside_daily_range_count.sum())}**，无交易证券日的成交数为 **{int(strictprice.nontrading_day_fill_count.sum())}**。价格落在日线区间内只是一项一致性检查，不能证明真实可成交。

**财务时点假设：** 按已约定的研究假设，直接使用供应商历史估值倍数，认为其已按可用日处理。原始文件缺少每个值的公告日期和修订版本，故不能独立证明 PE/PB/PS 没有回填；该风险保留，不能把假设写成验证结论。质量代理也不等于完整的点时财报库，尚未取得的财务指标不计入已计算因子。

### 2.3 除息复权：比例连续化，不冒充真实分红账本

令原始收盘为 $C_d$，供应商当日昨收参考为 $P_d$。普通交易日 $P_d=C_{{d-1}}$；除权息等事件会使参考价改变。使用

$$
q_d=\frac{{P_d}}{{C_{{d-1}}}},\qquad
S_d=-\sum_{{u\le d}}\log q_u,\qquad
A_d^{{(a)}}=\exp(S_d-S_a),\qquad
\widetilde p_d=A_d^{{(a)}}p_d.
$$

同一天日线、所有分钟 OHLC、尾盘 VWAP 乘同一比例；原始成交股数和金额不复权。跨日价格比使用同一证券、同一连续调整段；只取过去窗口的比例时，未来共同缩放会在分子分母抵消，不把未来公司行动作为模型特征。

**茅台实际例子：** 2024-06-19，前日收盘 1521.50，当日参考昨收 1490.62，当日收盘 1501.00。$q=1490.62/1521.50\approx0.97970424$。将前日价格缩至 1490.62 后，连续化收益为 $1501/1490.62-1\approx0.6964\%$，而直接原价比会受除息跳空影响。

![茅台除息日前后原价与连续化价格](docs/figures/moutai_cash_dividend.png)

这个方法保留了供应商参考价所表达的连续收益，**不是逐笔现金分红、税费、配股认购和借券权益的完整经济账本**。例如每股现金股息 30.876 元，不计税的单股真实持有收益为 $(1501+30.876)/1521.50-1\approx0.6820\%$，与上述 0.6964% 并不完全相等。回测沿用比例再投资代理，以有符号持股和零碎股现金处理；空头同样是代理，不能声称已验证其分红补偿义务。

## 3. 因子与预处理

### 3.1 候选库与实际输入分开

261 列是可供研究的候选库；当前两个冻结模型实际使用 **61 列**，不是 261 列全部送入。完整列名以 [模型因子清单](config/final_factor_columns_v32.yaml) 为准；代表性定义如下。价格类使用连续化价格，金额/股数类保留原单位。

| 类别 | 当前列数 | 代表性公式或定义 |
|---|---:|---|
| 动量 | 12 | $M_{{20,t}}=C_t/C_{{t-20}}-1$；多窗口累计收益 |
| 风险/波动 | 10 | $\sigma_{{60,t}}=\operatorname{{Std}}(r_{{t-59:t}})$；下行、残差波动 |
| 流动性 | 10 | $\operatorname{{Amihud}}_{{20,t}}=10^8\operatorname{{mean}}(\lvert r\rvert/\mathrm{{amount}})$；换手和成交额 |
| 技术指标 | 8 | 均线偏离 $C_t/\operatorname{{MA}}_{{20,t}}-1$；RSI、MACD 类 |
| 反转 | 6 | $\operatorname{{Rev}}_{{5,t}}=-(C_t/C_{{t-5}}-1)$ |
| 市值 | 4 | 流通市值约为 $C_t^{{raw}}\times\mathrm{{volume}}_t/\mathrm{{turnover\_fraction}}_t$ |
| 价值 | 4 | $EP=1/PE$，$BP=1/PB$ 等；非正分母按因子定义处理 |
| 质量代理 | 4 | $ROE^{{proxy}}=PB/PE$ 等供应商倍数派生量 |
| 市场关系 | 3 | 滚动市场暴露、相对收益等 |

列数不是独立信息量；动量、均线和波动分支有明显相关性。历史阶段已尝试较大因子池、相关过滤与多模型，当前实验**不重新挑选因子**，以免方向和成交对照同时混入特征选择变化。扩大因子数不保证提高表现。

### 3.2 缺失与截面变换

1. 每个交易日、每个因子，缺失值用当日合资格截面的中位数填补；全截面缺失则填 0。
2. 原始正负无穷按既定约定保留；当前 61 列实际未发现无穷值。RankX 会把其映射为有限端点，不直接送入线性代数运算。
3. 当前使用平均并列名次的 RankX。$n>1$ 时

$$
R_{{i,t}}=2\frac{{\operatorname{{rank}}_t(x_{{i,t}})-1}}{{n_t-1}}-1.
$$

单样本截面映射为 0。所有统计量仅使用当日可见、当日合资格股票；不用未来收益是否存在来筛股票。

备选日截面 z-score 为 $(x-\mu_t)/\sigma_t$，总体标准差，截断到 $[-3,3]$；常量列取 0。原值、RankX、z-score 及其他变换保留在历史研究入口，本轮固定 RankX，不能用不同持仓协议的旧回测来宣称本轮变换优劣。

## 4. 标签、交易时序和 purge

### 4.1 当前模型预测的是收益，不是价格

当前尾盘窗口为 **14:50–14:55**，不是最后十分钟。窗口有有效交易时

$$
W_{{i,d}}=A_{{i,d}}\frac{{\sum_{{k\in\mathcal W_d}}\mathrm{{amount}}_{{i,k}}}}{{\sum_{{k\in\mathcal W_d}}\mathrm{{shares}}_{{i,k}}}},\qquad
y^{{(h)}}_{{i,t}}=\frac{{W_{{i,t+1+h}}}}{{W_{{i,t+1}}}}-1,\quad h\in\{{1,5\}}.
$$

因子日 $t$ 收盘后拿到 $X_t$；入场是 $t+1$ 尾盘，1d 退出是 $t+2$ 尾盘，5d 退出是 $t+6$ 尾盘。**整体 lag1 已在标签端点实现，不再把因子重复后移一天。** 原始日收盘、开盘、尾盘成交 VWAP 等标签保留各自含义，不能把官方收盘标签和尾盘窗口标签混称相同结果。

| 交易日 | 可用信息与动作（没有节假日的示意） |
|---|---|
| 周一收盘后 | 取得周一因子，冻结对下一日开始持有的预测 |
| 周二 14:45 / 14:49 | 用已知价格、状态检查目标股数 / 提交订单 |
| 周二 14:50–14:55 | 作为历史成交窗口；真实成交才改变账户 |
| 周三尾盘 | 1d 标签退出端；下个交易日才允许作为成熟训练样本 |
| 下一周二尾盘 | 5d 标签退出端；下一周三才允许作为成熟训练样本 |

完整窗口 VWAP、窗口总量用于**事后成交模拟**，不作为 14:49 已知信息。账户按每日官方收盘盯市，新买股票从成交到当日收盘的收益同样入账，不能漏掉这段收益。五日预测配合滚动缓冲持仓，实际个股可能留存超过五天。

### 4.2 五组切分与连续账户

| 切分点 $c$ | 扩展训练信号区间 | 历史测试区间 |
|---|---|---|
| 2020-01-01 | 2010 起，$t<c$ 且满足成熟规则 | 2020–2024 |
| 2021-01-01 | 同上 | 2021–2024 |
| 2022-01-01 | 同上 | 2022–2024 |
| 2023-01-01 | 同上 | 2023–2024 |
| 2024-01-01 | 同上 | 2024 |

训练要求 1d 和 5d 标签都有效，且各自可用日严格早于切分点。保守约定为退出端下一交易日可训练：

$$
a_h(t)=t+h+2,\qquad t<c,\quad a_1(t)<c,\quad a_5(t)<c.
$$

所以该共同训练队列受 5d 标签约束，边界至少隔开 **7 个交易日位置**（lag1 + 持有5日 + 次日可用1日），不是只机械删 5 行。按交易日历逐条检查，不按自然日猜测。

五组静态测试每组从初始资金重新运行；另建 **2020–2024 连续年度模型账户**：跨年换冻结模型但不重置现金、持仓或订单。下文同时报告连续账户和五组中位数、范围。五组测试重叠，不能当作五次独立验证或五个独立显著性样本。

## 5. 模型、目标和打分

| 模块 | 当前实际设置 |
|---|---|
| 输入 | 同一 61 列 RankX |
| 监督目标 | 5d 尾盘收益减同日成熟训练队列的截面中位数 |
| Loss | 按日期等权的加权 MSE；本轮无新增辅助 loss |
| Ridge | 含截距；$\alpha=0.01\sum\omega$ |
| XGBoost | 300 棵，深度5，学习率0.035，min_child_weight256，subsample0.75，colsample_bytree0.8，reg_lambda100，hist，max_bin128，seed42 |
| 拟合 | 本轮直接复用此前冻结预测，未搜索参数、未重训 |
| 市场头 | 不控制当前股票总预算；不靠大幅空仓提高主策略指标 |

相对目标和日期等权写为

$$
y^{{rel}}_{{i,t}}=y^{{(5)}}_{{i,t}}-\operatorname{{median}}_{{j\in\mathcal T_t}}y^{{(5)}}_{{j,t}},\qquad
\omega_{{i,t}}=\frac{{N}}{{D n_t}},\qquad
\mathcal L=\sum_{{t,i}}\omega_{{i,t}}(f(X_{{i,t}})-y^{{rel}}_{{i,t}})^2.
$$

$\mathcal T_t$ 是该训练切分中已经成熟且有效的训练队列，不能借测试标签做中心化。模型输出的正负表示相对截面收益，不等于绝对收益的正负。

当前沿用冻结风险调整分数：

$$
s_{{i,t}}=R_t(\widehat y_{{i,t}})-0.65\frac{{R_t(\sigma_{{60}})+R_t(\sigma^-_{{60}})+R_t(\sigma^{{res}}_{{60}})}}{{3}}.
$$

这里 $R_t$ 使用前述 $[-1,1]$ RankX。做多取高分，做空取低分；**不是只按原始预测排序**。风险调整也会改变风格暴露，故结果不能全部归因于模型。所有九格使用完全相同的分数文件和原始股票池。

## 6. 持仓：固定预算后比较方向

### 6.1 点时资格与五袖目标

日收盘后构建当时可知的合资格截面，排除已知 ST/*ST、停牌、退市、新上市不足既定交易龄等异常状态；下单时再用当时已知的公告和交易状态检查。持有股票后续异常并不意味着可以按原价消失，必须走退出和估值规则。

1 亿元分为五个逻辑袖，每天更新其中一个；每个袖的目标股数持续维护，未成交部分在有效期内重试，不把一次部分成交当作目标完成。10% 调整缓冲带减少小额改仓；目标刷新或过期后替换，不能无限保留过期信号。

| 方向 | 多头目标 / NAV | 空头目标 / NAV | 每次刷新目标名额 | 已有股票保留带 |
|---|---:|---:|---|---|
| 只多 | 99% | 0 | 200 多头 | 多头前400 |
| 只空 | 0 | 99% | 200 空头 | 空头前400（低分端） |
| 多空 | 49.5% | 49.5% | 各100，合计200 | 每端前200 |

三类目标总敞口均为 99%，总名额相同；同一股票可能跨袖重叠，账户最终持股数不必恰好为 200。个股目标按袖内等预算和已知价格换算整数股，不把尚未发生的卖出收入提前分配出去。

本轮所有格子均使用原始合资格沪深北股票池，**没有单独给空头增加“前1000流动性股票”限制**，因而消除了此前券池、保证金和持仓数一起变化的混淆；代价是所有做空结果明确依赖“这些股票都可借券”的强假设。没有实际历史券源，不能证明这个池可做空。

### 6.2 现金、空头和异常持仓

$$
NAV=C+L-S,\qquad C_{{free}}=C-B_{{locked}}-mS,\qquad
\mathrm{{BorrowFee}}_d=S_{{d-1}}\,b\,\frac{{\Delta\mathrm{{calendarDays}}}}{{365}}.
$$

$L$ 为多头市值，$S$ 为正数空头负债；卖空所得 $B_{{locked}}$ 按证券冻结，不能当作自由现金复用。本轮统一额外现金保证金 $m=100\%$，借券费 $b=8\%$/年，跨周末和假期按自然日计提。它们是研究假设，不是已核验的历史券商合同。

成交优先顺序为卖出多头、回补空头、新开空头、买入多头；每步检查真实余额。增险交易要求可用现金非负，减险动作可以改善已有保证金缺口；价格上涨仍可能造成收盘保证金不足，逐日记录，不假设无限追加资金。多空目标只是金额平衡，实际成交和价格漂移后并非严格零净敞口或 beta 中性。

历史股数按板块整数单位处理，保守采用双腿 T+1。直接退市多头按用户约定归零；无法结清的退市空头保留最后正价格负债并冻结相应资金，**不允许凭退市自动赚到100%**。ST 等风险退出附加折价，不能保证能及时卖出。

## 7. 回测：三个成交层级只改变什么

| 机制 | 严格 | 宽松 | 理想 |
|---|---|---|---|
| 基础价格 | 有效成交窗口 VWAP | 同左 | 有效 VWAP 优先；否则已知提交参考价 |
| 成交数量 | 窗口真实成交量5%上限 | 移除数量上限 | 移除数量上限 |
| 停牌、涨跌停、无真实交易 | 限制成交 | 保留相同限制 | 忽略这些撮合限制 |
| 1%订单价格保护、开空参考价检查 | 保留 | 保留 | 移除 |
| 价差、成交冲击 | 有 | 相同公式，超量会加价 | 设为0 |
| 税费、借券费、现金、保证金、整数股、T+1 | 保留 | 保留 | 保留 |

**理想也不是零成本无限杠杆账户。** 宽松只放开数量，不删除涨跌停约束，也不把历史成交量调大来降低冲击。因此宽松 Sharpe 不保证高于严格：更大的成交量可能带来更多冲击、更频繁调仓和不同持仓路径。

### 7.1 历史费用

卖出收印花税，买入和回补不收；2023-08-28 起从 10bp 降至 5bp。沪深过户费 2022-04-29 起由 0.2bp 降至 0.1bp；经手费按历史日期和交易所维护。经纪净费率 2.313bp，加监管费和经手费，每个实际成交子单按 5 元最低佣金规则收费。具体口径见 [费用配置](config/intraday_backtest.yaml)，不是整段固定 20bp。

### 7.2 简化滑点和冲击

买单在基础价上加价，卖单减价；包括半价差、相对滞后 ADV 的平方根冲击，以及超过窗口5%量的额外冲击。单次尚无同股先前成交时，可写成

$$
c=\max(1,\lfloor0.05V\rfloor),\qquad
\mathrm{{slip}}_{{bp}}=\max(2,50/p)
+\frac{{16}}{{3}}\frac{{\max(q-c,0)^{{3/2}}}}{{q\sqrt c}}
+\frac{{2}}{{3}}10^4\eta\sigma\sqrt{{\frac{{qp}}{{ADV}}}},\qquad \eta=0.5.
$$

$q$ 为股数、$V$ 为窗口实际股数、$p$ 为原始价格，$\sigma$ 和 ADV 仅取信号日前已知数据。同证券多次成交采用累计数量上的积分差，不能每个子单重新享受低冲击。严格数量上限使超量项通常不触发；宽松下可触发。远超流动性的负成交价先拒绝/缩量，再报价手续费，避免异常价格传入费用函数。

五分钟数据能做条件成交和流动性敏感性，不能复原盘口队列、主动加价后真实订单簿变化或开空逐笔价格限制。这套冲击系数没有用自身真实成交做统计校准，宽松的超量外推尤其需要谨慎；“严格”只描述此模拟器的撮合规则。

## 8. 同口径结果：方向 × 成交

### 8.1 先看市场背景

![研究段市场背景](docs/figures/direction_execution_v44/market.png)

这里都是**不含股息的价格指数**，与策略的参考价连续化/再投资代理并非完全相同收益口径。图用于识别市场阶段，不能直接据此宣称已获得正式的风险调整 alpha。只空组合卖的是低分端股票，也不是卖空指数。

### 8.2 全部九格，不只展示最好的一格

同一模型、同一切分在九格中共享冻结分数和市场文件。总计 $3\times3\times2\times(5+1)=108$ 个账户。

![九格连续与五组统计](docs/figures/direction_execution_v44/matrix.png)

{results}

连续 Sharpe 按日净收益均值/样本标准差乘 $\sqrt{{252}}$；现金利息及无风险利率为0。CAGR 按实际经过的自然日年化；Calmar 为 CAGR / 最大回撤。建仓期的现金和收益保留在净值内，敞口摘要可跳过最初20日预热，不能把两者混成同一种统计。

本表统一持仓名额、股票池和保证金，替代旧的非完全配对结果；数值变化不能直接称为策略升级。严格到理想的差异也包含实际敞口和持仓路径变化，不是纯滑点金额。

结论：在固定这两组冻结分数与共同券源假设后，多空组合比单腿更稳定；但只空仍有显著回撤，不能称为低风险赚钱方式。两模型均有改善，仍不足以排除长期重复试验、因子风格及样本选择造成的乐观偏差。

### 8.3 净值、回撤与真实部署差距

![严格与理想净值及回撤](docs/figures/direction_execution_v44/nav_drawdown.png)

{risks}

年双边换手为实际买卖总金额 / 当时净值的年化量。**空头账户账面现金可能超过 NAV，这是卖空所得被锁定，不是策略闲置了超过100%的资金**；应看自由现金和保证金。实际敞口低于99%目标可能来自成交、现金、价格限制、整数股及仓位漂移，不靠改目标预算掩盖。

收盘保证金不足和期末未结退市空头是尚未消失的风险。表中负债仍计入 NAV；当前未加入按真实券商规则逐笔强平、券源召回和违约清算，存在这些事件的格子更不能视为可直接部署的策略。

## 9. 从研究问题到当前协议

| 发现 | 修订 | 当前含义 |
|---|---|---|
| 正 IC 不等于正单多收益 | 将排序、选股、仓位和成交分开检验 | 单多、单空、多空共享信号，直接观察收益来自哪一端 |
| 市场头/现金惩罚曾导致90%以上现金 | 当前固定99%目标总敞口，去掉市场头的总预算控制 | 靠截面选股，不能靠长期空仓规避亏损 |
| 部分成交后目标丢失 | 持续保存整数目标及其信号日期、有效期 | 实际持仓和剩余意图分开，不虚构已成交 |
| 报价、成交与成交量混用 | 标签只认有效成交窗口；三档撮合明确拆分 | 理想价格只作为上限对照，不包装成实盘 |
| 做空对比同时改券池、保证金和持仓数 | 本轮统一股票池、保证金、总名额与总敞口 | 差异解释更清楚，但统一“可借券”仍是强假设 |
| 日线错价、分钟股数和时序边界问题 | 修订全链重建；标签成熟日逐条 purge | 数据修复必须传导至训练和回测，不能只改展示 |

本轮是**固定信号的交易与方向归因**，不是再次搜索最高 Sharpe。旧预处理、模型容量、组合优化和市场头试验保留机器归档，正文不再堆叠不同协议的旧收益数字，也不将旧留出期结果混入本表。

## 10. 审核、复现与尚未解决的问题

审核覆盖：冻结源文件哈希；六批预测/市场文件与做空研究前记录逐字节一致；信号早于交易；训练标签成熟日；股数流水及 T+1；现金、冻结所得和空头负债；历史税费、借券自然日计提；每日 NAV 和多空损益桥；退市负债；成交基础价与日线区间。

当前证据以 [固定协议](config/direction_execution_v44.yaml)、[当前入口](config/current_research.yaml) 和本地 `data/processed/a_share_direction_execution_v44_final/` 为准。每个证券日、成交、现金和持仓均可追溯；公开仓库只包含代码、配置和汇总图表。

| 限制 | 对结论的影响 |
|---|---|
| 缺历史借券资格、库存、召回与实际费率 | 只空/多空仅是条件研究，不能直接声称可交易或有正实盘 alpha |
| 公司行动采用参考价比例代理 | 未完整验证现金分红税、配股与空头权益补偿，必须进一步做经济账本 |
| 财务可用日期依赖供应商假设 | 估值/质量因子的点时无泄露并未独立证明 |
| 五分钟成交和经验冲击模型 | 无法验证排队、真实冲击误差及逐笔开空合规；理想曲线是上限对照 |
| 保证金不足仅记录，未接真实强平合同 | 部分账户可能高估可持续性，需压力清算与召回实验 |
| 五个重叠窗口、多轮历史试验、既往查看预留期 | 不等于五次独立检验，也不能宣称未见数据验证 |

当前可以成立的结论是：**同一冻结信号在本历史区间的高低分端形成了收益差，多空对冲降低了净值波动；该优势在模拟交易约束和8%借券成本后仍存在，但真实可借券与公司行动经济账本仍是准入缺口。** 下一轮若要推进实盘，应先补这些约束，再讨论继续优化历史 Sharpe。
"""


def publish():
    if "<!-- portfolio-study: v45 -->" in (ROOT / "PROJECT.md").read_text():
        print("Portfolio study integrated; use publish_portfolio_decisions_v45.py")
        return
    audit = json.loads((P / "audit.json").read_text())
    assert audit["accounts"] == 108 and not audit["holdout_accessed"]
    for file, sha in audit["files"].items():
        checked_file(P / file, sha)
    lineage = json.loads((P / "lineage_audit.json").read_text())
    assert lineage["all_six_batches_match_pre_short_frozen_inputs"]
    c = pd.read_csv(P / "continuous_results.csv")
    s = pd.read_csv(P / "static_results.csv")
    assert len(c) == 18 and len(s) == 90
    figures(c, s)
    report = build_report(c, s)
    old = ROOT / "PROJECT.md"
    if MARKER not in old.read_text() and not (P / "previous_report.md.gz").exists():
        (P / "previous_report.md.gz").write_bytes(
            gzip.compress(old.read_bytes(), mtime=0)
        )
    old.write_text(report)
    write_json(
        P / "report_receipt.json",
        dict(
            report_sha256=digest(old),
            publisher_sha256=digest(Path(__file__)),
            accounts=108,
            holdout_accessed=False,
            figures={p.name: digest(p) for p in sorted(FIG.glob("*.png"))},
        ),
    )
    print("Rebuilt unified report:", len(report.splitlines()), "lines")


if __name__ == "__main__":
    publish()
