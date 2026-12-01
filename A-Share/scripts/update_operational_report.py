"""Review the report section by section; keep one readable report and machine evidence."""

from pathlib import Path
import gzip
import json
import re
import pandas as pd
from quant_research.ingest import ROOT

P = ROOT / "data/processed/a_share_execution_spread_v26"
V25 = ROOT / "data/processed/a_share_execution_operations_v25"
NAMES = {
    "direction_equal": "方向等权",
    "ic_weight": "IC 加权",
    "ols": "OLS",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "elasticnet": "ElasticNet",
    "rf": "RF",
    "extratrees": "ExtraTrees",
    "xgboost": "XGBoost",
}


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
        ]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def run():
    s = gzip.decompress((V25 / "previous_report.md.gz").read_bytes()).decode()
    cases = pd.read_csv(P / "comparison.csv")
    old = pd.read_csv(V25 / "comparison.csv")
    audit = json.loads((P / "audit.json").read_text())
    old_audit = json.loads((V25 / "audit.json").read_text())
    reference = cases.set_index(["model", "variant"]).loc[("xgboost", "half_tick")]
    defs = cases.pivot(index="model", columns="variant", values="sharpe")
    olddef = old.loc[old.variant.eq("legacy")].set_index("model")
    models = list(NAMES)
    matrix = table(
        [
            "选股方法",
            "旧单价口径",
            "均价 + 2bp（诊断）",
            "均价 + 半价位（参考）",
            "均价 + 一价位（压力）",
        ],
        [
            [
                NAMES[m],
                f'{olddef.loc[m,"sharpe"]:.3f}',
                *[
                    f"{defs.loc[m,v]:.3f}"
                    for v in ["operational", "half_tick", "full_tick"]
                ],
            ]
            for m in models
        ],
    )
    tests = re.search(
        r"(\d+) passed",
        Path("/tmp/execution_v26_full_tests.log").read_text().splitlines()[-1],
    ).group(1)
    end = s.index("## 2.")
    s = (
        """# A 股截面选股研究

更新于 2026-11-30。唯一持续维护的研究报告。正文说明当前框架、优化依据和可复核结果；逐项因子公式、数据细节与完整历史路径放在同一文件的附录。所有曲线均为历史模拟。

## 1. 当前采用什么，已经验证什么

**数据和模型不换，先把交易语义固定。** 当前训练主链为已修订的 v24：61 个日频因子、同日填补及 RankX、成熟标签拟合、股票预测头与市场仓位头分开。执行参考更新为 v26：只做多、1 亿元、五袖、缓冲带、窗口前现金预算、成交均价加价差与冲击、部分成交后撤销剩余委托。9 类选股方法共用同一规则，不为不同模型分别找最优回测。

"""
        + f"""固定 XGBoost 股票头与 Ridge 市场头的当前参考，2020–2024 年净 **Sharpe {reference.sharpe:.3f}、CAGR {reference.cagr:.2%}、最大回撤 {reference.max_drawdown:.2%}、Calmar {reference.calmar:.3f}**。这里采用“至少半个最小价位”的价差情景，另保留 2bp 和一个价位压力。新数值与过去采用不同成交口径的 1.534 不直接排高低；这轮没有重训模型，也不能把交易成本假设变化当作新 alpha。

"""
        + """**证据分两层。** v24 的 216 组模块对照支持缓冲、风险分配和市场仓位在多模型上的共同作用；本轮新增 45 组执行对照与 27 组价差情景，检验同一预测在不同交易合同下的结果。两个实验分别归档，不能混写为一套完全相同的实验。

**2025、2026 年保持封存。** 当前入口不进行这段数据的拟合、选型或收益评估，等最终方案确认后再安排。旧项目已查看过部分历史结果的事实保留，报告不称其为完全未见的独立验证。 [当前入口](config/current_research.yaml) · [封存规则](config/research_access_policy.yaml)

"""
        + s[end:]
    )
    s = s.replace("新上市不足 30 个交易日", "新上市不足 30 个自然日")
    s = s.replace(
        "| 费用与冲击 | 历史印花税、过户费及明确的佣金情景；窗口 VWAP 加不利半价差/冲击，不假设全部订单成交 |",
        "| 费用与冲击 | 历史税费、明确的佣金情景；窗口 VWAP 加不利价差/冲击，当前参考采用半价位下限；整笔成交金额取整到分，不将每股均价强取整 |",
    )
    s = s.replace(
        "| 容量与账本 | 基础上限为该五分钟历史成交股数的 5%；检查交易单位、T+1、锁板、现金、部分成交和退市价值 |",
        "| 容量与账本 | 窗口成交股数上限 5%，买入仅用窗口前现金；检查交易单位、T+1、锁板、部分成交和退市价值，14:55 撤销剩余委托 |",
    )
    a = s.index("## 3.")
    b = s.index("## 4.")
    history = s[a:b]
    s = s[:a] + """## 3. 优化路径：每一步解决什么问题

| 阶段 | 发现的问题 | 做法与得到的结论 |
|---|---|---|
| 数据基础 | 来源与尺度不一致，早期分钟缺档集中 | 多源对账、稳定证券标识与共同复权尺度；2010 起研究，旧行情预热，缺标签不伪造 |
| 因子与时序 | 因子方向混合，标签入场与因子可用时间错位风险 | 方向与 IC 权重只估训练期；t 盘后因子→t+1 入场→t+6 退出，按标签可知日 purge |
| 从 IC 到收益 | 正 IC 仍出现负净收益，日调仓换手很高 | 明确涨跌停与状态约束，再比较 1/5 日目标、五袖、排名缓冲和权重带 |
| 模型与信息 | 更复杂模型、更高 IC 未稳定增加收益 | 保留线性、树与无参数基线；X/Y、loss、因子分支均配对，失败结果保留 |
| 组合与总风险 | 排名会消去共同市场项，频繁替换股票成本高 | 分开股票头与市场仓位头；缓冲、低波动与风险权重跨模型比较，现金和暴露一并解释 |
| 数据修订 | sz.000018 错价曾未进入主训练链 | 原价、复权、分钟、标签、填补、模型及 216 组回放完整重建；旧版仅作对照 |
| 执行收敛 | 单价取整、同窗回款与余单状态没有讲清 | 独立切换价格、资金、费用与撤单合同；再补价位相关成本情景，不挑最低成本当成绩 |

完整的逐阶段设置、失败原因和历史数值保留在附录 E。跨阶段可能换资金、标签或模型，不能将历次最高 Sharpe 拼成单变量的增长曲线。

""" + s[b:]
    s = s.replace(
        "## 4. 模型、后处理与组合如何建模", "## 4. 信号与持仓层：固定公式和设置"
    )
    s = s.replace(
        "## 5. 本轮跨模型实验：检验框架，而非再挑赢家",
        "## 5. 框架层的跨模型证据（v24 执行口径）",
    )
    s = s.replace(
        "### 5.1 在回放前固定比较矩阵",
        "本节沿用修订后 v24 的单价成交口径，专门回答“组合框架是否跨模型改善”。第 6 节另列新执行协议；不能把本节模块效应原样当作新协议下的完整消融结果。\n\n### 5.1 在回放前固定比较矩阵",
    )
    s = s.replace(
        "![修订后市场仓位模型比较](data/processed/a_share_framework_transfer_repaired_v24/figures/controller_transfer.png)\n",
        "",
    )
    begin = s.index("## 6.")
    end = s.index("## 7.")
    old_issues = s[begin : s.index("### 6.1", begin)]
    old_issues = old_issues.replace(
        "## 6. 数据和回测曾遇到的问题，哪些已解决", "## 附录 F：已解决的问题与修订证据"
    )
    trace = pd.read_csv(P / "partial_order_example.csv").fillna("")
    example = table(
        ["状态", "本次成交股数", "累计成交", "剩余股数", "委托是否仍有效"],
        [
            [
                r.status,
                int(r.event_filled_shares),
                int(r.cumulative_filled_shares),
                int(r.remaining_shares),
                "是" if r.active_after_event else "否",
            ]
            for r in trace.itertuples()
        ],
    )
    first = trace.iloc[0]
    new_execution = rf"""## 6. 执行层：让目标持仓落实为可核对的订单

### 6.1 每天的操作顺序

![从预测到实际持仓的操作时序](data/processed/a_share_execution_operations_v25/figures/operational_timeline.png)

1. t 日收盘后完成因子与预测。t+1 日 14:45 前读取报价、状态和账户余额，五袖的相反需求在账户内净额化，不产生虚构成交量或外部手续费。
2. 14:49 根据已知报价、目标与实际持仓生成带保护价的委托。当前参考只以窗口前现金支持买入；不把尚未发生的卖出回款提前当成买入资金。
3. 14:50–14:55 读取成交窗口。先检查停牌、锁板、价格与量额、可卖库存，再按 5% 容量、申报数量、保护价、资金及费用决定成交数量。成交才改变股数和现金。
4. 14:55 剩余委托失效，原目标仍可保留。下一次决策用“新目标股数−实际股数”重算，不沿用旧单数量与旧保护价。收盘按真实模拟持仓估值；卖不出继续占仓，已知退市按规则写减。

普通未成交买单不会在非本袖轮换日自动追补，本袖下一次轮换时才重算；已要求退出却未卖出的残仓继续尝试退出，ST/退市等强制规则每日处理。

“目标持仓”“提交委托”“实际成交”“盘后持仓”是四个不同对象。五日标签是预测期限，缓冲带允许个股持有更久；五袖每五个开市日重审一袖，不要求第五天一定卖出。

### 6.2 为什么修改成交价的数值口径

旧版将不利价格逐股向上/向下取整到 0.01 元，适合“全部在一个整价成交”的情景。用来表示成百上千次成交的平均价时，取整会增加价格越低越大的附加成本。5 元买 1,000 股、2bp 半价差的例子：理论均价 5.001 元、金额 5,001 元；旧版取成 5.01 元、金额 5,010 元。多出的 9 元来自数值取整，不是已观测盘口冲击。

新版保留父单成交均价，只将总金额按不利方向取整到分，再除以股数作为账本均价。均价允许小数分钱，不表示单笔报单可以违反最小价位。涨跌停价和订单保护价仍按其原规则约束，没有直接截断不利价格来强行成交。

但仅去掉取整并保留固定 2bp，可能低估低价股的真实买卖价差。因此新参考按下式做明确的价差情景：

$$h(P)=\max\left(2,\frac{{f\times0.01}}{{P}}\times10000\right)\ \text{{bp}},\qquad f\in\{{0,0.5,1\}}.$$

当前参考 f=0.5；f=0 是数值诊断，f=1 是更高成本压力。5 元时分别约 2/10/20bp。半个价位是保守情景选择，不是从五分钟数据测出的真实盘口，也不是适用于所有股票的法定成本下限。自身冲击仍按超容量的平方根积分模型处理；5% 上限下通常不触发超额冲击。

### 6.3 把每个变化拆开验证

第一组 45 例为 9 模型×5 种合同：旧控制、只改余单/子单费用、再改窗口前现金、只改均价、均价与窗口前现金合并。第二组 27 例固定新合同，再比较三个价差情景。模型、预测、资金、筛选、标签、容量和持仓参数全部不变。

- 9 个旧控制组的净值、持仓、订单、成交与五袖表，在共有字段上**逐项精确复现** v24。
- 只改窗口前现金，本批结果未变：当前账户现金较充足。同窗卖出回款假设不是本批收益的主要来源，不代表满仓或资金紧张时仍无影响。
- 余单在窗口后失效，使订单状态更贴合执行时段；下一轮仍会重算目标，故它本身不应创造收益。
- 支持按配置的子单数量上限拆分和逐子单最低佣金，金额分摊严格守恒。本批未触发多子单收费，边界通过构造案例验证，不能称为已有真实大单证据。
- 均价变化改善多数模型，Lasso 的变化方向不同，所有结果都保留。当前参考依据执行含义选择，不按本轮最高 Sharpe 选择成本。

{matrix}

![同一预测在不同执行与价差情景下的结果](data/processed/a_share_execution_spread_v26/figures/spread_robustness.png)

这些是执行成本与持仓路径变化，不是新增预测信息。新合同下尚未重做 v24 全部 2⁴ 模块开关，因此不把本节结果冒充全部策略组件已在新成本下重新确立。 [45 组执行对照](data/processed/a_share_execution_operations_v25/comparison.csv) · [27 组价差情景](data/processed/a_share_execution_spread_v26/comparison.csv)

### 6.4 一条真实回放中的部分成交

固定 XGBoost 参考，{first.trade_date}、{first.security_id}：

{example}

剩余股数没有加进持仓，也没有继续占用一张隔夜有效委托。下一次目标是否仍需要这些股数，由新目标和实际库存决定。新增 `order_events.parquet` 同时记录提交、部分成交、到期失效/撤单及累计成交；它是模拟事件序列，不是实际券商回报。

### 6.5 看净值，也看现金、容量与风险

![固定股票和市场预测头的净值、回撤与现金](data/processed/a_share_execution_spread_v26/figures/reference_account.png)

图中含完整账户、现金和未完全成交的影响。当前半价位参考平均现金 **{reference.mean_cash_weight:.2%}**，申报股数成交比例 **{reference.share_fill_fraction:.2%}**，年化双边换手 **{reference.annual_gross_turnover:.2f} 倍**。它没有实现所有目标持仓，不能将目标权重收益当成真实账户收益。

### 6.6 仍须明确的边界

新股准入现有代码是 **30 个自然日**，报告原先误写成交易日已纠正；这是策略买入门槛，不是新股 30 天不能卖。交易所首日/前五个交易日的价格规则另按开市日处理。技术准入读取填补前字段，未知条件不视为已通过。

历史印花税、过户费按生效日期和市场计算；佣金与最低收费是账户情景，需在实盘前按合同确认。ST/退市/停牌按当时可得状态处理，未知状态不冒充已核实。企业行动账本仍用比例代理，未完整表达现金到账与配股选择；五分钟柱也不能识别盘口队列、撤单、逐笔先后和真实市场冲击。因此新协议提高了可解释性和一致性，仍是受约束的历史模拟。

"""
    s = s[:begin] + new_execution + s[end:]
    begin = s.index("## 7.")
    end = s.index("## 附录 A")
    s = s[:begin] + f"""## 7. 验收、版本与下一步

本轮共 **72 组**、每组 **1,212 个交易日**，核验 **{audit['fills']+old_audit['fills']:,} 笔成交、{audit['orders']+old_audit['orders']:,} 条委托、{audit['lifecycle_events']+old_audit['lifecycle_events']:,} 个生命周期事件**。除旧版本精确控制，还检查现金预算、按日税费、部分成交、价格取整上界、数量上限和参考/提交时钟。全套 **{tests} 项测试通过**。数据修订和 v24 框架证据保持原档，当前入口另明确执行版本。

[执行对照审计](data/processed/a_share_execution_operations_v25/audit.json) · [价差情景审计](data/processed/a_share_execution_spread_v26/audit.json) · [当前版本发布记录](data/processed/a_share_execution_spread_v26/release.json)

下一步先做可校准的执行改进：补真实委托/成交回报以估计按价格、流动性和参与率变化的价差与冲击，完善企业行动事件。策略研究继续使用共同样本与匹配控制，检查新执行下的模块增量和风险暴露，而非继续围绕一个最高回测值调参。

2025、2026 不生成新净值、模型排名或收益指标；只有最终确认策略与评估协议后，再按用户安排打开。旧历史查看情况不因隔离而被抹去，也不据此提前查看留出结果。

""" + s[end:]
    s = s.replace(
        "## 文件入口与复跑",
        history.replace(
            "## 3. 研究是如何逐步推进的", "## 附录 E：完整研究路径与历史对照"
        )
        + "\n"
        + old_issues
        + "\n## 文件入口与复跑",
    )
    s = s.replace(
        "| 原较优候选与可加载模型（仅追溯） |",
        "| 当前执行配置与结果 | `config/execution_spread_v26.yaml`、`data/processed/a_share_execution_spread_v26/` |\n| 原较优候选与可加载模型（仅追溯） |",
    )
    s = s.replace("因此本轮 216 组", "因此 v24 的 216 组")
    s = s.replace("**本次正式数据升级已完成。**", "**v24 数据修订已完成。**")
    (ROOT / "PROJECT.md").write_text(s)
    (P / "report_section_review.json").write_text(
        json.dumps(
            {
                "current_summary": "separates prediction evidence from changed execution costs",
                "protocol": "cash, cancellation, pricing and natural-day age explicit",
                "history": "short main narrative with complete appendix",
                "formulas": "unchanged stock/market models; spread formula and numerical example added",
                "model_comparison": "v24 causal module evidence kept separate",
                "execution": "72 cases, actual partial-order example, three figures",
                "validation": "audit counts, source versions and sealed holdout explicit",
                "appendices": "factor formulas and data evidence retained in same report",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "Report reviewed section by section:", len(s.splitlines()), "lines", flush=True
    )


if __name__ == "__main__":
    run()
