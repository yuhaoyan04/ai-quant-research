"""One-report catalog publication and plots; keep the selected strategy unchanged."""

from collections import Counter
import json
from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from quant_research.ingest import ROOT

P = ROOT / "data/processed/a_share_factor_library_v29"
LABELS = {
    "momentum": "动量与趋势",
    "reversal": "反转",
    "risk": "波动与尾部风险",
    "technical": "技术指标",
    "liquidity": "流动性与量价",
    "value": "估值",
    "quality_proxy": "财务质量代理",
    "size": "市值与股本代理",
    "market_relation": "市场关联",
    "trading_activity": "交易连续性",
    "interactions": "交互项",
}


def run():
    m = json.loads((P / "manifest.json").read_text())
    audit = json.loads((P / "audit.json").read_text())
    catalog = json.loads((P / "catalog.json").read_text())
    quality = pd.read_csv(P / "training_quality.csv").set_index("name")
    selection = yaml.safe_load((P / "selections/train_pruned_rankx.yaml").read_text())
    byname = {x["name"]: x for x in catalog["computed"]}
    existing = Counter(
        x["family"] for x in catalog["computed"] if x["origin"] == "existing_93"
    )
    added = Counter(x["family"] for x in catalog["computed"] if x["origin"] == "new")
    selected = Counter(byname[n]["family"] for n in selection["selected"])
    families = list(LABELS)
    rows = [
        "| 类别 | 原有 | 新增 | 合计 | 训练期覆盖率中位数 | RankX 去冗余后 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family in families:
        c = quality.loc[quality.family.eq(family), "training_coverage"]
        rows.append(
            f'| {LABELS[family]} | {existing[family]} | {added[family]} | {m["families"][family]} | {c.median():.2%} | {selected[family]} |'
        )
    counts = "\n".join(rows)
    formulas = [
        "| 类别 | 新增因子 | 具体公式 | 训练期原值覆盖率 |",
        "|---|---|---|---:|",
    ]
    for item in catalog["computed"]:
        if item["origin"] != "new":
            continue
        formulas.append(
            f'| {LABELS[item["family"]]} | `{item["name"]}` | `{item["formula"]}` | {quality.loc[item["name"],"training_coverage"]:.2%} |'
        )
    pending = ["| 财报类别 | 待接入因子 | 定义 |", "|---|---|---|"]
    for item in catalog["pending_financial"]:
        pending.append(f'| {item["family"]} | `{item["name"]}` | {item["formula"]} |')
    tests = int(
        re.search(
            r"(\d+) passed", (P / "tests.txt").read_text().splitlines()[-1]
        ).group(1)
    )
    diagnostics = json.loads((P / "training_diagnostics.json").read_text())
    reasons = Counter(x.split(":")[0] for x in selection["excluded"].values())
    source = json.loads((P / "source_probe.json").read_text())
    if source.get("sample_announcement"):
        source_description = f"""已通过 BaoStock 官方公共节点登录并验证 2019 年三季报样本：贵州茅台的 `pubDate={source['sample_announcement']}`、`statDate=2019-09-30`，按既有规则最早从 **{source['sample_earliest_use']}** 使用。供应商原始字段已单独保存，未把单家公司样本混入全市场因子列。旧域名连接超时和公共节点成功的记录分开保留，不能据旧域名失败判断整个财报接口不可用。"""
    else:
        source_description = "本次免费财报接口未取得可核验样本，探测结果单独归档；真实报表因子定义保留待接入。"
    presets = []
    for path in sorted((P / "selections").glob("*.yaml")):
        d = yaml.safe_load(path.read_text())
        presets.append(
            f'| `{path.stem}` | {len(d["selected"])} | {", ".join(d["families_requested"] or ["全部类别"])} |'
        )
    sample_names = [
        "log_momentum_40d",
        "yang_zhang_vol_20d",
        "cci_28d",
        "earnings_yield_history_rank_252d",
        "roe_proxy_change_63d",
        "calendar_aligned_beta_20d",
    ]
    sample = pq.read_table(
        P / m["partitions"]["2024"]["path"],
        columns=["security_id", "trade_date", *sample_names],
        filters=[
            ("security_id", "in", ["sh.600519", "sz.000001", "sh.600036"]),
            ("trade_date", "=", pd.Timestamp("2024-12-30")),
        ],
    ).to_pandas()
    sample.to_csv(P / "review_samples.csv", index=False)
    sample_table = [
        "| 证券 / 信号日 | 40 日对数动量 | YZ 年化波动 | CCI28 | 盈利收益率历史分位 | ROE 代理 63 观测变化 | Beta20 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sample.itertuples(index=False):
        sample_table.append(
            "| "
            + f"{row.security_id} / {row.trade_date}"
            + " | "
            + " | ".join("缺失" if pd.isna(v) else f"{v:.5f}" for v in tuple(row)[2:])
            + " |"
        )
    plot(families, existing, added, quality)
    text = f"""## 9. 扩充原始候选因子库（v29）

### 9.1 库存与用途

本轮将可计算候选从 **93 列扩展至 {m['factors']} 列，新增 {m['new']} 列**，按 11 类管理。另登记 {m['pending_statement_factors']} 个真实报表因子定义，等待全市场原始财报、单位口径、公告和版本对齐；它们不计入 {m['factors']} 列，也没有用零填成“已完成”。原有正式模型、因子设置和回测参考保持原配置。

新库包含 **{m['rows']:,} 个证券日**，覆盖 2010–2024；2006–2009 用于预热。单证券的原值保留历史 ST、停牌等证券日，另带 `research_eligible` 标记，当前标准候选截面为 {m['screened_rows']:,} 行。各因子公式和依赖字段在机器目录统一登记；之前的 93 列沿用第 8 节及附录 B 的定义。新增不只靠重复时间窗口，还加入隔夜/日内分解、收益非对称风险、价格通道、交易连续性、市场条件关联和乘法交互。

{counts}

![候选池分布与训练期覆盖](data/processed/a_share_factor_library_v29/figures/library_inventory.png)

数量只说明后续可研究的范围；预测增量仍需在共同样本上逐类、逐模型验证。本轮只建设和验收特征库，**没有读取标签、没有重训模型、没有新增回测，也没有打开 2025/2026 的策略评估**。

### 9.2 计算、时序和原值处理

日频 OHLC 采用已修订的公司行动复权链；成交股数和成交金额保持原始单位。原 61 列全证券日、v28 的 32 列标准候选日共 **{audit['inherited_cells_verified_exactly']:,} 个单元格逐一保持一致**。新时间序列因子对 **{audit['new_time_series_backend_cells_checked']:,} 个有限值**做 Pandas/NumPy 双滚动后端核对，归一误差最大 {audit['backend_maximum_normalized_error']:.4g}，门限为 1；另有手算示例、截断未来、复权锚点和拆股缩放测试。六个截面项另用不同秩算法和正交投影公式核验 {audit['cross_section_formula_cells_checked']:,} 个单元格。

全库检查 {audit['raw_cells']:,} 个单元格，当前 ±inf 为 {audit['raw_infinite_cells']}，全部行的 `available_date` 晚于信号日。原始 NaN 保留，后续送模型时沿用同日中位数、全空补零的规则；现有无穷值规则保持不改。分母为零、缺必要字段或窗口未满的**新公式**定义为缺失，不凭空制造有限值。

需要明确的设置：

**窗口时钟有两类。** 原 61 列中的滚动价量因子要求连续开市日，停牌、观测缺口或复权段变化会触发重新预热；v28 的 32 列及本次多数新增列按同段有效成交观测滚动。目录逐项写入 `window_clock`。例如旧 120 日动量的训练覆盖率为 {quality.loc['momentum_120d','training_coverage']:.2%}，新 126 个有效观测对数动量为 {quality.loc['log_momentum_126d','training_coverage']:.2%}；两者定义与长度不同，高覆盖率不能当作多下载了行情或有更强预测能力。默认覆盖率筛选也会排除部分严格连续的长窗口列，需要它们时可调整门槛，原值始终保留。

- 新时间序列列的 `n` 默认表示同一稳定证券、同一连续复权段的 n 个有效成交观测，停牌不补造 K 线。`observation_gap_fraction` 记录这些观测跨过多少交易所开市日。252 年化仅是共同缩放口径；停牌多的股票不应被解释为已经观测了 252 个单日收益。
- 新 `skipped_momentum_nd_skips` 为 `C_(t-s)/C_(t-s-n)-1`，需要 n+s+1 个价格；以具体公式为准，避免同旧名称的窗口含义混淆。
- Beta、个股与市场相关性只用连续开市日的个股单日链接，排除停牌跨期收益；相对动量则比较**相同日历起终点**，市场在个股停牌期间的涨跌也计入。
- MFI 的方向由复权典型价判断，金额权重用原始典型价×原始股数；不会把复权价格与未调整股数直接混乘。Roll 价差、日频跳跃、量价资金流都是日线代理，不能当成实测盘口或主动买卖订单。
- 六个截面项使用当时标准候选股票，先于任何未来标签过滤。交互项逐分量按可观察值排名，缺失分量仍缺失；非线性市值为三次项对常数及一次项回归后的残差。**更换股票池时须重新计算这些截面项**。
- 估值和质量代理仍依赖此前接受的 BaoStock 日频财报可用日期假设。ROE 代理的变化、趋势或稳定性不是新的财报 ROE；PCF 仍代表现金净增加额口径，不冒充经营现金流。

### 9.3 可按需求筛选，筛选信息只来自训练期

特征统计共使用 {diagnostics['training_rows']:,} 条 X、{diagnostics['training_dates']:,} 个日期，没有按 Y 是否完整或成熟删行；模型训练的标签 purge 仍单独执行。

筛选统计只读取 **2010–2019 年 X**，截至 2019-12-31；不使用 IC、收益标签或测试期表现。覆盖率由完整标准候选截面计算。冗余诊断先在完整同日截面做 RankX，再按日期各抽最多 128 只股票，共 {diagnostics['sample_rows']:,} 行；日期权重不会随市场股票数变大而自动倾斜。

默认门槛为训练期可算率至少 80%、与已保留列的绝对 RankX 相关小于 0.98。按覆盖率、已登记预热长度、名称确定顺序；符号相反的重复列也会被识别。结果保留 **{len(selection['selected'])} 列**；剔除原因完整保存：`{dict(reasons)}`。这是一个可复现的起点，不是收益最优子集。RankX 下的高度冗余关系不直接推广到原值或 z-score 模型，可用 `--no-correlation-pruning` 关闭该步骤。

年度覆盖表仍保留全部研究年份，用于核查来源变化。训练期较高的财务覆盖率不代表后来所有市场也覆盖完整，例如北交所原有四项估值字段的缺失仍保留；不会按后续年份表现反向决定本轮筛选。

| 筛选配置 | 保留列数 | 类别 |
|---|---:|---|
{chr(10).join(presets)}

按需求导出，例如：

```bash
.venv/bin/python scripts/select_rich_factor_pool.py \\
  --families momentum reversal technical \\
  --minimum-coverage 0.8 --maximum-correlation 0.98 \\
  --output data/processed/a_share_factor_library_v29/selections/my_subset.yaml
```

通过 `quant_research.factor_pool_selection.read_pool_year(root, year, factors, eligible_only=True)` 可直接读取所选原值和证券/信号键；接口拒绝 2025 起分区、标签列和只有定义的财报列。后续按照原时序与独立的标签表拼接，模型训练仍须按具体 Y 的可知日期 purge。

### 9.4 财报源的实际进展与缺口

{source_description}

该样本用于说明公告后的日期映射；当前查询结果是否等于 2019 年原始披露版本，还没有得到独立证明。

接入真实盈利、成长、负债和现金流因子，还需完成全市场含退市股票的历史回补、公告版本处理，以及元/万元、比例/百分比、合并/归母、累计/单季/TTM 的核对。当前还没有完成这些步骤。因此下列 27 项只有定义，不属于可训练数据；不得整列补零后计入因子数量。

{chr(10).join(pending)}

### 9.5 实际原值样本

以下行均以信号日为键，次一开市日可用；不含未来收益。

{chr(10).join(sample_table)}

### 9.6 新增 168 列的逐项公式

`C/O/H/L` 为同段共同尺度的复权价，`r=C_t/C_previous−1`，`gap=log(O/C_previous)`，`intraday=log(C/O)`。`sample_std` 用 n−1 分母，`std0/var0` 用 n；样本不足或分母为零留空。`amount/volume/turnover` 用原始人民币、股数、比例。`RankAvailable` 在同日该分量的可观察股票中取平均并列秩后映射到 [-1,1]，缺失不参与排名。EMA/Wilder 从首个完整算术均值起步，后续递推，缺失时重启。

{chr(10).join(formulas)}

全套 **{tests} 项测试通过**。原始数据、目录、训练期诊断、筛选结果和公式验收均归档，人工说明继续只维护本报告。[因子库目录](data/processed/a_share_factor_library_v29/catalog.json) · [原始分区清单](data/processed/a_share_factor_library_v29/manifest.json) · [全量审计](data/processed/a_share_factor_library_v29/audit.json) · [训练期筛选结果](data/processed/a_share_factor_library_v29/selections/train_pruned_rankx.yaml)

"""
    report = ROOT / "PROJECT.md"
    body = report.read_text()
    start = "<!-- rich_library_v29:start -->"
    end = "<!-- rich_library_v29:end -->"
    block = start + "\n" + text + end + "\n\n"
    if start in body:
        a = body.index(start)
        b = body.index(end) + len(end)
        body = body[:a] + block.rstrip() + body[b:]
    else:
        body = body.replace(
            "## 附录 A：原始数据、复权与财务时点",
            block + "## 附录 A：原始数据、复权与财务时点",
        )
    body = body.replace("更新于 2026-11-30。", "更新于 2026-12-01。", 1)
    if "候选因子库 v29" not in body:
        body = body.replace(
            "**2025、2026 年保持封存。**",
            f'候选因子库 v29 已扩展到 {m["factors"]} 列，按类别及训练期覆盖/冗余筛选；真实财报的 27 项定义另列待接入，详见第 9 节。\n\n**2025、2026 年保持封存。**',
            1,
        )
    report.write_text(body)


def plot(families, old, new, quality):
    output = P / "figures"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    y = np.arange(len(families))
    before = [old[x] for x in families]
    added = [new[x] for x in families]
    axes[0].barh(y, before, color="#b7c7ce", label="Existing 93")
    axes[0].barh(y, added, left=before, color="#167a78", label="New 168")
    axes[0].set(
        yticks=y,
        yticklabels=families,
        title="Raw candidate library | 261 computed columns",
        xlabel="Number of definitions",
    )
    axes[0].invert_yaxis()
    axes[0].legend()
    for i, f in enumerate(families):
        v = quality.loc[quality.family.eq(f), "training_coverage"]
        axes[1].plot([v.min(), v.max()], [i, i], color="#b7c7ce")
        axes[1].scatter(v.median(), i, color="#167a78")
    axes[1].set(
        yticks=y,
        yticklabels=families,
        xlim=(0, 1.03),
        title="2010-2019 raw coverage | min / median / max",
        xlabel="Finite fraction before imputation",
    )
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.15)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(output / "library_inventory.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    run()
