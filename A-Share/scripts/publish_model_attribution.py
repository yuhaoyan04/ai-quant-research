"""Record bounded model/portfolio attribution in the single project report and freeze."""

from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import tarfile
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from fit_model_attribution import P, PARENT, CFG, CONFIG, write_json


def run():
    if (P / "release.json").exists():
        r = json.loads((P / "release.json").read_text())
        for name, h in r["artifacts"].items():
            assert sha(ROOT / name) == h
        print("Published attribution study verified.")
        return
    audit = json.loads((P / "audit.json").read_text())
    assert audit["exact_ledger_controls"] == 2 and not audit["holdout_accessed"]
    d = pd.read_csv(P / "comparison.csv")
    ref = d.loc[d.variant.eq("reference")].set_index("model")
    signal = pd.read_csv(P / "signal_diagnostics.csv").set_index("model")
    fit = pd.read_csv(P / "fit_generalization_diagnostics.csv").set_index("model")
    cost = pd.read_csv(P / "realized_cost_diagnostics.csv")
    overlap = pd.read_csv(P / "holding_overlap.csv").set_index("model")
    contrasts = pd.read_csv(P / "paired_contrasts.csv")
    effect = json.loads((P / "transfer_effect.json").read_text())
    protocol = json.loads((P / "protocol.json").read_text())
    testtext = (P / "tests.txt").read_text()
    tests = int(re.search(r"(\d+) passed", testtext.splitlines()[-1]).group(1))
    out = "data/processed/a_share_model_attribution_v31"

    def metrics(name):
        r = ref.loc[name]
        return f"{r.sharpe:.3f} | {r.cagr:.2%} | {r.max_drawdown:.2%} | {r.calmar:.3f} | {r.annual_gross_turnover:.2f}"

    pairs = []
    for setting in ["xgboost", *CFG["paired_xgboost"]]:
        a = ref.loc["base_" + setting]
        b = ref.loc["full_" + setting]
        c = signal.loc["full_" + setting]
        interaction = contrasts.loc[
            contrasts.contrast.eq("pool_parameter_interaction")
            & contrasts.setting.eq(setting)
        ]
        extra = (
            "参考"
            if interaction.empty
            else f"{interaction.iloc[0].delta_sharpe:+.3f} [{interaction.iloc[0].conditional_ci_lower:+.3f}, {interaction.iloc[0].conditional_ci_upper:+.3f}]"
        )
        pairs.append(
            f"| {setting} | {a.sharpe:.3f} | {b.sharpe:.3f} | {c.raw_rank_ic:.4f} | {b.annual_gross_turnover:.2f} | {extra} |"
        )
    fullrows = [
        f"| {n} | {metrics(n)} |"
        for n in [
            "full_xgboost",
            "full_depth3",
            "full_child1024",
            "full_guarded",
            "full_fixed_ensemble",
        ]
    ]
    familyrows = []
    for name, pool in [
        ("base_xgboost", "base"),
        ("branch_price", "branch_price"),
        ("branch_risk_liquidity", "branch_risk_liquidity"),
        ("branch_valuation", "branch_valuation"),
        ("new168_only", "new168_only"),
        ("full_xgboost", "full"),
        ("balanced_xgboost", "balanced"),
    ]:
        familyrows.append(
            f"| {name} | {len(protocol['pools'][pool])} | {signal.loc[name,'raw_rank_ic']:.4f} | {metrics(name)} |"
        )
    balanced = []
    for model in ["ridge", "rf", "xgboost"]:
        a = ref.loc["base_" + model]
        b = ref.loc["balanced_" + model]
        balanced.append(
            f"| {model} | {a.sharpe:.3f} | {b.sharpe:.3f} | {b.sharpe-a.sharpe:+.3f} | {b.annual_gross_turnover:.2f} |"
        )
    smoothing = []
    for name in CFG["smoothing"]["apply_to"]:
        a = ref.loc[name]
        b = ref.loc[name + "_smooth"]
        smoothing.append(
            f"| {name} | {a.sharpe:.3f}→{b.sharpe:.3f} | {a.annual_gross_turnover:.2f}→{b.annual_gross_turnover:.2f} | {signal.loc[name,'top200_retention']:.1%}→{signal.loc[name+'_smooth','top200_retention']:.1%} | {signal.loc[name,'raw_rank_ic']:.4f}→{signal.loc[name+'_smooth','raw_rank_ic']:.4f} | {a.mean_cash_weight:.1%}→{b.mean_cash_weight:.1%} |"
        )
    general = []
    for name in [
        "base_xgboost",
        "full_xgboost",
        "full_columns20",
        "full_l2_100",
        "full_depth7",
        "full_depth3",
        "full_guarded",
        "balanced_xgboost",
    ]:
        f = fit.loc[name]
        s = signal.loc[name]
        general.append(
            f"| {name} | {f.train_sample_mean_ic:.4f} | {s.raw_rank_ic:.4f} | {f.train_sample_mse_skill:.2%} | {f.research_sample_mse_skill:.2%} | {s.top200_label_spread:.3%} | {overlap.loc[name,'mean_stock_normalized_overlap']:.1%} |"
        )
    st = []
    for row in d.loc[~d.variant.eq("reference")].itertuples():
        st.append(
            f"| {row.model} | {row.variant} | {row.sharpe:.3f} | {row.cagr:.2%} | {row.max_drawdown:.2%} | {row.annual_gross_turnover:.2f} |"
        )
    source = json.loads((P / "signal_diagnostics.json").read_text())
    best = ref.sort_values("sharpe", ascending=False).iloc[0]
    text = rf"""## 11. 因子、模型容量与换手的进一步归因（v31）

### 11.1 问题、固定项与实验范围

v30 中 XGBoost 从 61 列扩到 261 列，原模型 Rank IC 从 0.0862 降至 0.0833、净 Sharpe 从 1.512 降至 1.378，同时年总换手 6.39→8.21 倍。本轮区分特征搜索、正则强度、树容量、因子分支及信号稳定性；不将下降先验归因于“树不够深”。

固定 5,821,641 个成熟训练样本、2,411 个训练日及原始 5 日窗口标签；RankX、日期等权训练、0.65 低波动项、市场 Ridge、1 亿元、五袖缓冲、14:50–14:55 成交窗口、5% 参与率和历史费用均不变。研究仍为 2020–2024 年，2025、2026 年封存。本轮因 v30 结果而提出，属于历史探索，不称为独立验证，也没有另划验证集或执行大规模超参搜索。

事先固定 **16 个拟合任务**，全部结果保留。61/261 列都单独改列采样、L2、深度；261 列另测浅树、叶子约束和一个联合保守配置。再测三类新增因子、229 列新因子并集及 108 列均衡池。后处理另做固定平滑、固定权重集成与权重带边界交易。共 36 组新回放，复用 7 个旧参考、去除 2 个重复控制后汇总 41 个情景。

### 11.2 参数与因子数是否存在交互

默认 XGBoost 为 300 棵、深度 5、学习率 0.035、min_child_weight=256、L2=20、列采样 0.8、行采样 0.75。`columns20` **只**把列采样改为 0.2；`l2_100` **只**改 L2=100；`depth7` **只**改深度=7。其他项相同，分别在 61/261 列训练。

| 配置 | 61 列净 Sharpe | 261 列净 Sharpe | 261 列原 IC | 261 列年换手 | 池大小×参数的 ΔSharpe 与条件 95% 区间 |
|---|---:|---:|---:|---:|---|
{chr(10).join(pairs)}

最后一列定义为 $[S_{{261,new}}-S_{{61,new}}]-[S_{{261,ref}}-S_{{61,ref}}]$，用于判断参数改变是否缩小大池劣势；不是只对大池挑一个最好的参数。区间使用所有策略同步的 60 日循环区块、2,000 次重采样，保留同日相关；没有校正整个项目的历次选型。

相同采样**比例**并非相同候选特征数：0.8×61 约 49 列，0.8×261 约 209 列；大池 0.2 时约 52 列，接近小池默认数量。RF 的 bootstrap 采样训练行，`sqrt` 另控制节点候选特征数；因此“因子越多越适合 RF”仍需验证。叶子约束在当前加权平方损失下约束 Hessian 总和，不直接等于未加权行数。

![参数在两种因子池下的配对结果]({out}/figures/parameter_pairs.png)

| 261 列进一步配置 | 净 Sharpe | CAGR | 最大回撤 | Calmar | 年总换手 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(fullrows)}

`depth3` 只改深度=3；`child1024` 只改 min_child_weight=1024。`guarded` 联合使用深度 3、叶约束 1024、L2=100、列采样 0.4，其他参数不变；它检验保守组合，不能把结果归因于其中某一个参数。固定集成将 full_xgboost、full_columns20、full_guarded 的同日预测 rank 等权，再重新 rank 并加同一低波动项，不按研究收益拟合混合权重。

### 11.3 哪些新增因子有帮助

三组均从原 61 列出发，只加入 v29 新增 168 列中的对应分支：价格类含动量/反转/技术面；风险流动性含风险/成交/市场关联；估值类含价值、质量代理、市值和交互。三组新增列不重叠且合计 168 列。229 列是 61+168；与 261 列比较可观察旧 32 列在大池中的影响。它们是整块增量实验，不能据此解释单个因子的独立因果贡献。

| 因子池 / XGBoost | 列数 | 原预测 IC | 净 Sharpe | CAGR | 最大回撤 | Calmar | 年总换手 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(familyrows)}

108 列均衡池只读取既有 2010–2019 年 X 诊断：覆盖率≥0.8、绝对 RankX 相关<0.95、每类最多 12 列，按覆盖率、预热长度、名称确定顺序，没有使用 2020–2024 年 IC/收益。固定同一池转移到三个模型，检验是否存在跨模型改善：

| 方法 | 原 61 列 Sharpe | 均衡 108 列 Sharpe | 差值 | 均衡池年换手 |
|---|---:|---:|---:|---:|
{chr(10).join(balanced)}

三个模型中 {effect['improved_models']}/3 个改善；等权平均 ΔSharpe={effect['balanced_three_model_mean_delta_sharpe']:+.3f}，条件 95% 区间 [{effect['conditional_95_interval'][0]:+.3f}, {effect['conditional_95_interval'][1]:+.3f}]。这仍是同一历史区间上的条件证据，不把工作清单称为最优因子集。

### 11.4 拟合增强是否真正转化为预测和持仓

训练诊断从**实际成熟训练样本**每日期固定抽 64 只，共 {audit['training_sample_rows']:,} 行，所有模型用同一批键；原模型从已保存模型重新预测，新模型保存同键预测。研究 MSE 也每可评分日固定抽 64 只，样本清单留档。

目标中位数先在完整的当日有效标签截面计算，再取样，避免用 64 只股票的中位数冒充训练目标。$MSE\ skill=1-MSE(\hat y,y^c)/mean[(y^c)^2]$，$y^c=y-median_t(y)$。训练 IC 是样本内拟合诊断，研究原 IC 用完整可评分截面；不同阶段市场分布不同，不能仅用两者的差值就证明过拟合。

| 模型 | 训练抽样 IC | 研究全截面原 IC | 训练 MSE skill | 研究 MSE skill | 前 200 标签相对当日中位数 | 与原 XGB 实际股票权重重合 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(general)}

前 200 只先按事前分数选，再统计可知标签，不按未来标签是否存在重新排名；这只是预测尾部诊断，不含成交约束，不能当作收益回测。持仓重合度是每日实际股票权重各自归一化后 $\sum_i min(w_i^A,w_i^B)$，用于区分整体截面 IC 与最后实际买到的股票。

### 11.5 减少排名抖动，能否改善整个系统

对同一证券，先对模型当日原始预测取截面 rank，再作 $u_{{i,t}}=[0.6R_{{i,t}}+0.3I_1R_{{i,t-1}}+0.1I_2R_{{i,t-2}}]/[0.6+0.3I_1+0.1I_2]$。$I_k$ 表示该股票在对应历史交易日有可用分数；超过两日的记录不纳入。最终分数仍为 $R_t(u)+0.65risk_t$，风险项不平滑。因子与模型不重训，入场仍为 t+1，没有再多移一天标签。

完整历史时平均引入约半个交易日的信号响应延迟，因此平滑并非无损；需要同时检查 IC、换手和净收益。前 200 候选保留率是相邻日集合交集/200，属于组合缓冲前的信号诊断，不等于五袖账本的真实换手。

| 原模型 | 净 Sharpe 原→平滑 | 年总换手 原→平滑 | 前 200 候选保留率 原→平滑 | 原信号 IC 原→平滑 | 平均现金 原→平滑 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(smoothing)}

同一市场仓位目标下，平滑也会改变实际成交积累、现金及个股重合，故不能把净收益差额全部解释为节约手续费；实际现金、持股数和成交率均在完整结果中保留。

![排名稳定性与实际换手]({out}/figures/stability_and_turnover.png)

另测试三组权重带边界交易：偏离目标超过原权重带时，只交易到最近边界，而不是一步回到中心目标。没有改变目标分数、锁板、现金和成交量限制。对三组事先固定代表分别增加 k=20/40bp 的连续成交量冲击，压力结果全部保留：

| 分数 | 组合/冲击情景 | 净 Sharpe | CAGR | 最大回撤 | 年总换手 |
|---|---|---:|---:|---:|---:|
{chr(10).join(st)}

加冲击会改变整手数量、现金与后续持仓，Sharpe 不保证单调。另保存实际轨迹的费用/滑点加回诊断，只用于收益分量解释，不冒充可实现的无费用策略；原 v30 已显示 XGB 加回后仍下降，成本不是唯一原因。

![事先固定的代表策略净值]({out}/figures/representative_nav.png)

### 11.6 验收与本轮定位

{tests} 项测试通过。实际数据另以逐证券历史字典独立复算 {source['independent_causal_smoothing_rows']:,} 个平滑值，并核验无未来输入；单元测试覆盖追加未来数据不改变历史、跨股票隔离、缺档不能延长窗口、重复键和非法值拒绝。7 个旧控制分数逐值一致；61/261 列原 XGB 的净值、持仓、订单、成交及五袖账本重复回放逐值一致。

独立审计全部 {audit['new_replays']} 组回放，合计 {audit['orders']:,} 笔订单、{audit['fills']:,} 笔成交，检查历史费用到分、现金与持仓勾稽、T+1、成交量上限、订单余量和撤单、价差及冲击；候选深度没有截断完整截面。训练矩阵和标签复用 v30 冻结版本，本轮不改底层数据，不看 2025、2026 年收益。

本轮参考情景中的最高历史 Sharpe 为 {best.sharpe:.3f}（{best.name}），它是多项历史探索结果中的观察值，不代表已确认全局最优或实盘可复制。正式 v24/v27 参考保留；所有本轮配置、失败和改善项都归档，后续需要固定方案后才讨论留出期。

[完整结果]({out}/comparison.csv) · [参数/配对区间]({out}/paired_contrasts.csv) · [信号诊断]({out}/signal_diagnostics.csv) · [拟合与研究诊断]({out}/fit_generalization_diagnostics.csv) · [持仓变化]({out}/holding_overlap.csv) · [费用分量]({out}/realized_cost_diagnostics.csv) · [独立验收]({out}/audit.json) · [固定配置](config/model_attribution_v31.yaml)

"""
    report = ROOT / "PROJECT.md"
    original = report.read_text()
    marker = "## 附录 A："
    if "## 11. 因子、模型容量与换手的进一步归因" in original:
        original = (
            original[: original.index("## 11. 因子、模型容量与换手的进一步归因")]
            + original[original.index(marker) :]
        )
    original = original.replace(marker, text + marker, 1)
    anchor = "**2025、2026 年保持封存。**"
    intro = "v31 已完成特征采样、正则、容量、因子分支和因果平滑的固定对照，详细归因及全部失败项见第 11 节；没有自动替换正式参考。\n\n"
    if intro not in original:
        original = original.replace(anchor, intro + anchor, 1)
    report.write_text(original)
    for target in re.findall(r"!?\[[^\]]+\]\(([^)]+)\)", original):
        if not target.startswith(("http:", "https:", "#")):
            assert (ROOT / target.split("#")[0]).exists(), target
    current = ROOT / "config/current_research.yaml"
    m = yaml.safe_load(current.read_text())
    m["candidate_model_attribution"] = "data/processed/a_share_model_attribution_v31"
    m["candidate_model_attribution_promotion"] = (
        "Not promoted; all historical recipes retained; holdout remains SEALED."
    )
    current.write_text(yaml.safe_dump(m, sort_keys=False))
    readme = ROOT / "README.md"
    entry = "\n模型与换手归因：`scripts/fit_model_attribution.py` → `scripts/run_model_attribution.py` → `scripts/analyze_model_attribution.py` → `scripts/publish_model_attribution.py`；诊断工具 `scripts/diagnose_model_attribution.py`，协议 `config/model_attribution_v31.yaml`。\n"
    if entry.strip() not in readme.read_text():
        readme.write_text(readme.read_text() + entry)
    (P / "report.md.gz").write_bytes(gzip.compress(report.read_bytes(), mtime=0))
    source = sorted(
        set(
            [
                *ROOT.glob("src/quant_research/**/*.py"),
                *ROOT.glob("scripts/*.py"),
                *ROOT.glob("tests/*.py"),
                *ROOT.glob("config/*.yaml"),
                ROOT / "README.md",
                ROOT / "requirements-dev.lock",
                ROOT / "pyproject.toml",
            ]
        )
    )
    with tarfile.open(P / "source_snapshot.tar.gz", "w:gz") as archive:
        for path in source:
            archive.add(path, arcname=path.relative_to(ROOT), recursive=False)
    write_json(
        P / "source_snapshot.json",
        {str(path.relative_to(ROOT)): sha(path) for path in source},
    )
    write_json(
        P / "environment.json",
        dict(
            python=sys.version,
            packages={
                name: importlib.metadata.version(name)
                for name in [
                    "numpy",
                    "pandas",
                    "pyarrow",
                    "scipy",
                    "scikit-learn",
                    "xgboost-cpu",
                    "matplotlib",
                    "PyYAML",
                ]
            },
        ),
    )
    artifacts = [
        p
        for p in P.rglob("*")
        if p.is_file()
        and p.name != "release.json"
        and p.suffix
        in [
            ".json",
            ".csv",
            ".npz",
            ".parquet",
            ".png",
            ".txt",
            ".yaml",
            ".gz",
            ".joblib",
            ".npy",
        ]
    ] + [CONFIG, P / "executed_fitter.py"]
    write_json(
        P / "release.json",
        dict(
            protocol="model_attribution_v31",
            created_utc=datetime.now(timezone.utc).isoformat(),
            holdout_accessed=False,
            promoted=False,
            parent_release_sha256=sha(PARENT / "release.json"),
            report_sha256=sha(report),
            tests_passed=tests,
            audit=audit,
            artifacts={str(path.relative_to(ROOT)): sha(path) for path in artifacts},
        ),
    )
    print(
        "Attribution study published; reference unchanged, holdout SEALED.", flush=True
    )


if __name__ == "__main__":
    run()
