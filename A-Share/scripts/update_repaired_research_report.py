"""Update the single report with the repaired lineage and matched replay results."""

from pathlib import Path
import gzip
import json
import re
import pandas as pd
from quant_research.ingest import ROOT

P = ROOT / "data/processed/a_share_framework_transfer_repaired_v24"
LABEL = {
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
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def run():
    s = gzip.decompress((P / "previous_report.md.gz").read_bytes()).decode()
    a = pd.read_csv(P / "model_pairs.csv")
    g = pd.read_csv(P / "aggregate_effects.csv")
    c = pd.read_csv(P / "controller_comparison.csv")
    stress = pd.read_csv(P / "stress_pairs.csv")
    changes = json.loads((P / "repair_comparison.json").read_text())
    old = pd.read_csv(
        ROOT / "data/processed/a_share_framework_transfer_v23/model_pairs.csv"
    ).set_index("model")
    audit = json.loads((P / "audit.json").read_text())
    clock = json.loads((P / "clock_audit.json").read_text())
    tests = re.search(
        r"(\d+) passed",
        Path("/tmp/repaired_v24_full_tests.log").read_text().splitlines()[-1],
    ).group(1)
    s = (
        s.replace(
            "a_share_framework_transfer_scores_v23",
            "a_share_framework_transfer_scores_repaired_v24",
        )
        .replace(
            "a_share_framework_transfer_v23", "a_share_framework_transfer_repaired_v24"
        )
        .replace(
            "close5d_framework_transfer_v23.yaml",
            "close5d_framework_transfer_repaired_v24.yaml",
        )
    )
    s = s.replace(
        "XGB 复用经样本键、训练数量、参数和哈希核验的同窗模型分数，其余方法在本轮同一训练集拟合。",
        "本次 XGBoost 与其余方法全部在修订后的共同成熟样本上重新拟合，不复用旧模型分数。",
    )
    start = s.index("**改进已经")
    end = s.index("## 2.")
    xgb = a.set_index("model").loc["xgboost"]
    top = f"""**sz.000018 错价已接入主链。** 当前入口是 [current_research.yaml](config/current_research.yaml)，依次使用修订日频表、复权分钟替换层、重建标签、重新填补与排名的训练输入，以及重训的全部股票/市场模型。旧冻结版保留作对照，不再作为当前研究入口。

**修订后继续支持跨模型改善。** 同一设置重跑 216 组、2020–2024 年 1,212 个交易日。9 类选股基线的净 Sharpe/CAGR 均改善、回撤均下降；模型中位 Sharpe **{a.baseline_sharpe.median():.3f}→{a.full_sharpe.median():.3f}**，年化双边换手 **{a.baseline_annual_gross_turnover.median():.2f}→{a.full_annual_gross_turnover.median():.2f} 倍**。没有给修订后的模型另行调参。纯日频、标签与执行均为 14:50–14:55 的固定 XGBoost 参考，净 Sharpe **{xgb.full_sharpe:.3f}**、CAGR **{xgb.full_cagr:.2%}**、最大回撤 **{xgb.full_max_drawdown:.2%}**。它是修订后的参考规则，不是本轮再选出的新赢家。

此前 **1.534** 是修订前历史候选：XGBoost 选股、Ridge 市场仓位，股票目标为十分钟 VWAP、实际五分钟执行。保留该结果追溯，不能当作已经按修订数据重发的当前成绩；本轮完整矩阵统一采用五分钟目标。 [修订后完整对照](data/processed/a_share_framework_transfer_repaired_v24/comparison.csv) · [修订前后差异](data/processed/a_share_framework_transfer_repaired_v24/repair_replay_changes.csv)

**2025、2026 年继续封存，等最终方案确认后才评估。** 当前数据/特征/分数只生成到 2024 年；标签只有在 2025-01-01 前成熟才可进入研究。该留出区间的训练、选型、收益评估开关均关闭，当前分钟读取接口也在开文件前拒绝跨入 2025 年的请求。 [当前隔离规则](config/research_access_policy.yaml)

旧项目已经查看过部分 2021–2026-09-30 结果，这个事实无法通过重新划分撤销。已将治理表述固定为“本轮严格保留、尚未新增评估的历史区间”，不再称“从未见过的独立测试”。旧治理文件保留原样追溯，当前入口遵守新隔离规则。本轮没有新增任何 2025/2026 策略收益评估。

**其余建模限制仍如实保留。** 财务字段的公告与修订日期沿用 BaoStock 时点假设；公司行动账本使用比例代理；五分钟 OHLCV 不能识别完整委托队列和真实自身冲击。这次修复不将这些假设冒充已经得到全量证明。

"""
    s = s[:start] + top + s[end:]
    begin = s.index("### 5.2")
    end = s.index("## 6.")
    pt = table(
        [
            "选股方法",
            "基准 Sharpe",
            "完整框架 Sharpe",
            "基准 → 框架 CAGR",
            "基准 → 框架最大回撤",
            "年化双边换手",
        ],
        [
            [
                LABEL[r.model],
                f"{r.baseline_sharpe:.3f}",
                f"{r.full_sharpe:.3f}",
                f"{r.baseline_cagr:.2%} → {r.full_cagr:.2%}",
                f"{r.baseline_max_drawdown:.2%} → {r.full_max_drawdown:.2%}",
                f"{r.baseline_annual_gross_turnover:.2f} → {r.full_annual_gross_turnover:.2f}",
            ]
            for r in a.itertuples()
        ],
    )
    names = {
        "full_package": "完整框架",
        "defensive": "低波动分数倾斜",
        "buffer": "缓冲组合",
        "inverse_volatility": "逆波动权重",
        "market": "Ridge 市场仓位",
    }
    gt = table(
        ["模块", "家族等权 ΔSharpe", "改善模型数", "最差模型 ΔSharpe", "五项同时下界"],
        [
            [
                names[r.component],
                f"{r.family_balanced_delta_sharpe:+.3f}",
                f"{r.improved_models}/9",
                f"{r.worst_model_delta_sharpe:+.3f}",
                f"{r.simultaneous_lower95_five_contrasts:+.3f}",
            ]
            for r in g.itertuples()
        ],
    )
    cp = c.pivot(index="model", columns="controller", values="sharpe")
    ct = table(
        [
            "选股方法",
            "满仓目标",
            "固定 59.25%",
            "均线规则",
            "树模型仓位",
            "两头平均",
            "Ridge 仓位",
        ],
        [
            [
                LABEL[m],
                *[
                    f"{cp.loc[m,v]:.3f}"
                    for v in [
                        "full",
                        "external_constant",
                        "dual_hysteresis",
                        "external_boost",
                        "external_consensus",
                        "external_ridge",
                    ]
                ],
            ]
            for m in a.model
        ],
    )
    st = table(
        ["方法", "2020–2022 Sharpe", "2023–2024 Sharpe", "平均现金", "申报股数成交率"],
        [
            [
                LABEL[r.model],
                f"{r.full_sharpe_2020_22:.3f}",
                f"{r.full_sharpe_2023_24:.3f}",
                f"{r.full_mean_cash_weight:.1%}",
                f"{r.full_share_fill_fraction:.1%}",
            ]
            for r in a.itertuples()
        ],
    )
    stressp = stress.pivot(
        index="model", columns="scenario", values=["baseline_sharpe", "full_sharpe"]
    )
    stresst = table(
        ["模型", "双倍滑点：基准 → 框架", "3% 容量：基准 → 框架"],
        [
            [
                LABEL[m],
                *[
                    f'{stressp.loc[m,("baseline_sharpe",v)]:.3f} → {stressp.loc[m,("full_sharpe",v)]:.3f}'
                    for v in ["cost200", "cap03"]
                ],
            ]
            for m in a.model
        ],
    )
    repairt = table(
        ["模型", "修订前完整框架 Sharpe", "修订后完整框架 Sharpe", "变化"],
        [
            [
                LABEL[r.model],
                f'{old.loc[r.model,"full_sharpe"]:.4f}',
                f"{r.full_sharpe:.4f}",
                f'{r.full_sharpe-old.loc[r.model,"full_sharpe"]:+.4f}',
            ]
            for r in a.itertuples()
        ],
    )
    main = g.iloc[0]
    section = f"""### 5.2 修订后的同模型配对结果

基准与完整框架共用修订数据、共同成熟样本、五袖、容量自适应、5% 成交上限和全部基础限制。只切换 D/B/W/M；模型参数与上一版相同。

{pt}

9/9 的净 Sharpe、CAGR 改善，最大回撤下降。模型中位 CAGR **{a.baseline_cagr.median():.2%}→{a.full_cagr.median():.2%}**，回撤 **{a.baseline_max_drawdown.median():.2%}→{a.full_max_drawdown.median():.2%}**。现金中位数 **{a.baseline_mean_cash_weight.median():.2%}→{a.full_mean_cash_weight.median():.2%}**，应同时解释风险暴露变化，不能把整体改善全部归给选股预测。

![修订后各模型的配对变化](data/processed/a_share_framework_transfer_repaired_v24/figures/model_transfer.png)

### 5.3 模块的共同作用与不确定性

单模块对其余三项开关的 8 个上下文求边际差，再将四个模型家族等权。不是只对最高值做消融；B 是三项规则组合，不能将其作用归于一个参数。完整包是全开减全关，不与四个边际数字直接相加。

{gt}

缓冲组合的共同增益最明确；逆波动权重的点估计虽为 9/9 正值，但增益很小。低波动倾斜和市场仓位虽普遍有正点估计，联合区间仍不足以确认每个模块都有稳定独立增益。

所有策略同步抽相同日期，2,000 次、60 日循环区块 bootstrap。完整包的家族等权改善为 **{main.family_balanced_delta_sharpe:+.3f}**，单侧 95% 下界 **{main.bootstrap_lower95:+.3f}**，五项同时下界 **{main.simultaneous_lower95_five_contrasts:+.3f}**。没有把九个相似模型当成九份独立证据；区间也不包含完整人工选型史、重训和未来制度的不确定性。研究期已被反复使用，修数据并不会使这次检验变成独立确认。

![修订后模块边际变化](data/processed/a_share_framework_transfer_repaired_v24/figures/component_transfer.png)

[全部模块效应](data/processed/a_share_framework_transfer_repaired_v24/component_effects.csv) · [剔除家族复核](data/processed/a_share_framework_transfer_repaired_v24/leave_family_out.csv)

### 5.4 是否只依赖 Ridge 市场头

固定 D/B/W，只替换总仓位；固定目标 59.25% 仍来自成熟训练期，不按测试期平均现金倒推。

{ct}

关闭市场择时后，D+B+W 相对全关仍在各类模型改善；使用均线或树头也有增益，所以框架价值不限于一个 Ridge 拟合。接近 1.5 的较高水平仍明显受 Ridge 仓位头影响，不能称为任何市场头都同样有效。固定比例、满仓与动态比例的实际现金不同，不能当成严格相同风险预算；未来要用训练期固定的风险匹配和风格归因继续检验。

![修订后市场仓位模型比较](data/processed/a_share_framework_transfer_repaired_v24/figures/controller_transfer.png)

### 5.5 子区间与压力

{st}

多数参数模型后半段较弱，现金和未成交占比也高。1 亿元是总资产，不是每次全部投入股票；目标持仓数和实际成交不能混为一谈。

{stresst}

压力组重跑实际订单与净值，保持历史税费，双倍系数只放大半价差与冲击。5% 上限内通常没有超基础容量的冲击，不能据此证明真实冲击已校准。取整、现金和后续订单路径随成本改变，个别更高成本组 Sharpe 可能略升；不据此挑选一个过 1.5 的版本。

### 5.6 这次数据修订对结果的影响

{repairt}

本次目标是消除已知错价及依赖错误，不是提高回测。修订主要影响 2013–2014 年，当时大量相关信号已被 ST 等事前规则排除。当前筛选截面的 RankX 共 **{changes['rankx_material_changed_cells']} 个单元**变化（包含极近数值在排名中的次序变化）；z-score 在 1e−8 容差下没有变化。不能将全市场原始因子变化数直接当作最终训练 X 的变化数。

所有模型与市场头均按修订数据重训，原训练样本数 **5,938,415**、日期 **2,420** 保持不变，训练标签最晚可知日仍在 2020 年前。即使结果变化不大，已知错误也必须修复；也不应把这次差异写成新 alpha。 [输入差异](data/processed/a_share_framework_transfer_repaired_v24/repair_input_changes.csv) · [216 组逐项差异](data/processed/a_share_framework_transfer_repaired_v24/repair_replay_changes.csv)

"""
    s = s[:begin] + section + s[end:]
    s = s.replace(
        "修订影响已定位，但主冻结训练链尚未切换",
        "v24 主链已修订，次日倍率及全链结果已核验",
    )
    begin = s.index("**尚未完成的正式数据升级。**")
    end = s.index("### 6.1", begin)
    completed = """**本次正式数据升级已完成。** 错价日 OHLC 为 10.04/10.37/9.80/10.03，次日虚假倍率 10.03/9.92 改为 1。原价→复权→全部 61 因子→分钟缩放→标签→同日填补与变换→股票/市场模型→216 组账户均已接入。43 个已知受影响标签与独立修订清单一致；对 1,144 万条合格记录、698,274,686 个因子单元全量复核填补、RankX 和 z-score。修订依据包括当日真实分钟量额与 OHLC，下一日昨收只作交叉佐证，不用未来收益替代当日观测。

分钟以“不可变底档 + 整只证券替换层”归档，避免复制全部 7 亿多根柱。sz.000018 的 152,880 根柱在新入口中完整替换；原始 OHLC、股数、金额不变，复权 OHLC 与当日倍率同改，保持原锚点。读取必须通过当前替换层，不能直接绕回旧基档。其他证券沿用原档并限制日期。 [修订数据与审计](data/processed/a_share_repaired_research_v24/audit.json) · [分钟替换规则](data/processed/a_share_repaired_research_v24/five_minute/manifest.json) · [当前分钟读取代码](src/quant_research/repaired_data.py)

"""
    s = s[:begin] + completed + s[end:]
    begin = s.index("本轮 216 组全部完成")
    end = s.index("[本轮账本审计]", begin)
    s = (
        s[:begin]
        + f"""修订后 216 组全部完成 1,212 日回放，核验 **{audit['fills_checked']:,} 笔模拟成交、{clock['orders']:,} 条订单**。现金、五袖总账、仓位、部分成交、状态、历史费用、容量与冲击公式通过检查；参考价不晚于 14:45，14:49 下单，买单信号在执行日前。全套 **{tests} 项测试通过**，新增跨年份拒绝读取、稳定证券键替换及封存评估拒绝测试。

"""
        + s[end:]
    )
    s = s.replace(
        "此前 778 组有效回放独立归档",
        "此前 778 组及上一轮 v23 的 216 组有效回放均独立归档",
    )
    s = s.replace(
        "**先升级数据版本。** 接入已确认日线修订并完成依赖重建；按公告版本进一步改善财务时点与企业行动记账，保留旧版作匹配控制。",
        "**维护数据版本。** 本次日线修订及依赖重建已完成；后续按公告版本改善财务时点与企业行动记账，继续保留旧版匹配控制。",
    )
    s = s.replace(
        "旧底表的已知修订状态以第 6 节为准",
        "这些为原冻结版的全量口径，修订后仅 2010–2024 的当前入口及验收以第 6 节为准",
    )
    s = s.replace("| 本轮跨模型验证 |", "| 修订前跨模型验证 |")
    s = s.replace(
        "`data/processed/a_share_daily_20100104_20261125_v1/`；备份见",
        "`data/processed/a_share_repaired_research_v24/`（当前研究）；原档备份见",
    )
    s = s.replace(
        "`config/close5d_framework_transfer_repaired_v24.yaml`、",
        "`config/current_research.yaml`、`config/close5d_framework_transfer_repaired_v24.yaml`、",
    )
    begin = s.index("```bash\n.venv/bin/python scripts/fit_framework_transfer.py")
    s = s[:begin] + """```bash
# 当前入口只允许研究区；没有 holdout 评估阶段。
.venv/bin/python scripts/run_current_research.py --phase all
.venv/bin/python -m pytest -q
```

2025、2026 的测试等用户最后确认方案后再安排。本轮不生成该区间净值、指标、模型排名或选型结果。
"""
    (ROOT / "PROJECT.md").write_text(s)
    print("Updated single report", len(s.splitlines()), "lines", flush=True)


if __name__ == "__main__":
    run()
