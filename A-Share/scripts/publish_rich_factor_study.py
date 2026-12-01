"""Update the single project report and freeze this candidate study without promotion."""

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
from fit_rich_factor_study import CFG, P, OLD, write_json


def run():
    if (P / "release.json").exists():
        m = json.loads((P / "release.json").read_text())
        for path, h in m["artifacts"].items():
            assert sha(ROOT / path) == h
        print("Published v30 verified.")
        return
    audit = json.loads((P / "audit.json").read_text())
    assert not audit["holdout_accessed"] and audit["exact_replayed_old_controls"] == 3
    tests = (P / "tests.txt").read_text()
    assert "failed" not in tests.splitlines()[-1]
    count = int(re.search(r"(\d+) passed", tests.splitlines()[-1]).group(1))
    d = pd.read_csv(P / "comparison.csv")
    r = d.loc[d.variant.eq("reference")].set_index("model")
    effect = json.loads((P / "factor_pool_effect.json").read_text())["contrasts"]
    ic = pd.read_csv(P / "ic_summary.csv").set_index("model")
    out = "data/processed/a_share_rich_factor_study_v30"
    rows = []
    for m in CFG["methods"]:
        rows.append(
            "| "
            + m
            + " | "
            + " | ".join(
                f"{r.loc[f'{f}_{m}','sharpe']:.3f}"
                for f in ("base", "pool", "full", "pruned")
            )
            + " |"
        )
    table = "\n".join(rows)
    paired = []
    for k in (
        "full_vs_base",
        "pruned_vs_base",
        "full_vs_pool",
        "pruned_vs_pool",
        "pruned_vs_full",
    ):
        e = effect[k]
        lo, hi = e["conditional_95_interval"]
        paired.append(
            f"| {k} | {e['improved_models']}/9 | {e['family_balanced_delta_sharpe']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |"
        )
    findings = []
    for key, label in [
        ("full_vs_base", "261 列相对 61 列"),
        ("pruned_vs_base", "220 列相对 61 列"),
        ("pruned_vs_full", "220 列相对 261 列"),
    ]:
        e = effect[key]
        lo, hi = e["conditional_95_interval"]
        supported = (
            "条件区间为正" if lo > 0 else "条件区间为负" if hi < 0 else "条件区间包含零"
        )
        findings.append(
            f"{label}，{e['improved_models']}/9 个方法的净 Sharpe 上升，模型家族等权变化为 {e['family_balanced_delta_sharpe']:+.3f}（{supported}）。"
        )
    finding_text = " ".join(findings)
    styles = pd.read_csv(P / "score_style_correlations.csv")
    styles = styles.loc[styles.score.eq("final")].set_index(["model", "style"])
    style_note = f"作为风格诊断，Ridge 分数与流通市值的平均截面秩相关从 61 列的 {styles.loc[('base_ridge','log_float_mcap'),'mean_cross_section_rank_correlation']:.3f} 变为 261 列的 {styles.loc[('full_ridge','log_float_mcap'),'mean_cross_section_rank_correlation']:.3f}，与成交额的相关从 {styles.loc[('base_ridge','amount_mean_20d'),'mean_cross_section_rank_correlation']:.3f} 变为 {styles.loc[('full_ridge','amount_mean_20d'),'mean_cross_section_rank_correlation']:.3f}；这是倾斜减弱，不能解释为已消除低流动性风险。RF 在 261 列下与成交额的相关仍为 {styles.loc[('full_rf','amount_mean_20d'),'mean_cross_section_rank_correlation']:.3f}，须结合实际持仓与成交率判断。"
    representatives = []
    for f in ("pool", "full", "pruned"):
        for m in ("ridge", "rf", "xgboost", "ensemble_balanced"):
            n = f"{f}_{m}"
            x = r.loc[n]
            representatives.append(
                f"| {n} | {ic.loc[n,'mean_raw_rank_ic']:.4f} | {ic.loc[n,'mean_final_rank_ic']:.4f} | {x.sharpe:.3f} | {x.cagr:.2%} | {x.max_drawdown:.2%} | {x.calmar:.3f} | {x.annual_gross_turnover:.2f} | {x.mean_cash_weight:.1%} |"
            )
    costs = pd.read_csv(P / "realized_cost_diagnostics.csv")
    costs = costs.loc[costs.variant.eq("reference")].set_index("model")
    a, b = costs.loc["base_xgboost"], costs.loc["full_xgboost"]
    pure_a = a.annual_fee_return_drag + a.annual_modeled_slippage_return_drag
    pure_b = b.annual_fee_return_drag + b.annual_modeled_slippage_return_drag
    cost_note = f"以 XGBoost 为例，61→261 列的年总换手从 {r.loc['base_xgboost','annual_gross_turnover']:.2f} 升到 {r.loc['full_xgboost','annual_gross_turnover']:.2f} 倍；实际轨迹的年化费用与建模滑点贡献合计从 {pure_a:.2%} 变为 {pure_b:.2%}。按实际持仓逐日加回这些成本后的诊断 Sharpe 为 {a.frozen_holdings_cost_addback_sharpe:.3f}→{b.frozen_holdings_cost_addback_sharpe:.3f}。这只是实际上一日 NAV 为分母的收益分量诊断，不是重新模拟无费用交易或成本返还后的再投资策略。"
    if b.frozen_holdings_cost_addback_sharpe < a.frozen_holdings_cost_addback_sharpe:
        cost_note += (
            " 加回后仍下降，因此费用增加不是唯一解释，选择的股票及持仓路径同样改变。"
        )
    stress = []
    for x in d.loc[d.variant.eq("smooth20")].itertuples():
        stress.append(
            f"| {x.model} | {r.loc[x.model,'sharpe']:.3f} | {x.sharpe:.3f} | {x.sharpe-r.loc[x.model,'sharpe']:+.3f} | {x.cagr:.2%} |"
        )
    block = rf"""## 10. 扩充因子是否改善策略（v30）

### 10.1 比较什么，怎样避免混入其他变化

本轮比较 61、93、261 列，以及 v29 用训练期 X 覆盖率与相关性筛出的 220 列。全部采用同日中位数填缺失、全空补 0、RankX；保留原值库。220 列清单在本轮看研究收益前已经固定，未按 2020–2024 年 IC 或收益挑因子。

训练使用 **5,821,641 行、2,411 个日期**：与 v28 完全相同的 1/5/10 日成熟标签交集，并保留旧 10 分钟 5 日标签的共同资格，避免窗口可用性改变样本。模型统一预测 14:50–14:55 窗口 VWAP 的 5 日收益；t 盘后因子→t+1 入场→t+6 退出，保守记 t+7 可用，训练信号与可知日均须早于 2020 年。每天训练总权重相等。研究期预测 **5,371,752 行**，不按未来标签缺失删预测；最终 2025、2026 年仍封存。

9 类方法的参数、0.65 原三项低波动分数、冻结的市场 Ridge、1 亿元、五袖、排名/权重缓冲、历史税费、半价位价差及 5% 窗口参与率全部保持一致。未同时调模型深度、标签、股票池或仓位。参数与公式沿用第 4、8 节：Ridge 正则为 0.01×拟合权重总和；Lasso α=0.00002；ElasticNet α=0.00004、l1_ratio=0.5；RF/ExtraTrees 100 棵、深度 8、叶最少 512、sqrt 特征、bootstrap 25%；XGBoost 300 棵、深度 5、学习率 0.035，其余参数保留配置。

无参数方法仍为 $s^{{dir}}_{{i,t}}=p^{{-1}}\sum_j sign(\overline{{IC}}^{{train}}_j)R(x_{{i,j,t}})$，以及 $s^{{IC}}_{{i,t}}=\sum_j[\overline{{IC}}^{{train}}_j/\sum_k|\overline{{IC}}^{{train}}_k|]R(x_{{i,j,t}})$。方向和权重仅估训练期；IC 为每日 Spearman 后按日期等权平均。模型目标是原 5 日收益减当日训练截面中位数。持仓分数统一为 $R(\widehat y)+0.65\,risk$，因此原预测 IC 与最终分数 IC 分开列。

复用旧 61/93 列前，已验证全部 **11,447,126 行**原 93 列 RankX 逐值相等、证券键及标签来源不变，并重新回放 61 列 Ridge/RF/XGBoost：净值、持仓、订单、成交和五袖账本逐值一致。最终汇总 54 个情景，其中 35 个本轮回放、22 个旧参考复用、3 个重复控制只计一次。单模型 boosting 集成也与 XGBoost 净收益逐日相同。

**定义差异仍要保留。** 一些旧因子在交易日缺口处重新预热，许多新因子按有效交易记录滚动；261/220 列的变化同时含新增信息、窗口口径和冗余结构，不能称为增加 168 份独立信息。财务质量仍含供应商估值推导的代理因子，27 项真实财报定义尚未进入训练。

### 10.2 所有方法的配对结果

净 Sharpe；同一 2020–2024 年历史研究区间、同一成交合同。不能与第 1 节采用不同拟合样本的正式参考直接作因子增益比较。

| 方法 | 61 列 | 93 列 | 261 列 | 220 列 |
|---|---:|---:|---:|---:|
{table}

{finding_text} 这同时给出整池增益与训练期筛选的作用，不能用个别模型的最高值替代。

![四个因子池的九类方法对照]({out}/figures/pool_sharpes.png)

| 候选相对参考 | Sharpe 上升的方法 | 模型家族等权的 ΔSharpe | 条件 95% 区间 |
|---|---:|---:|---:|
{chr(10).join(paired)}

先将无参数、线性、袋装树、提升树四个家族内部等权，再对四家族等权，避免线性方法数量较多主导“系统改善”的判断。区间采用所有策略同步的 60 日循环区块、2,000 次重采样；模型间、重叠持仓间保持同日关联。这是复用研究期上的条件区间，没有校正整个项目历次选型，不能冒充独立验证。

### 10.3 预测、收益、换手一起看

| 因子池/方法 | 原预测 IC | 持仓分数 IC | 净 Sharpe | CAGR | 最大回撤 | Calmar | 年总换手 | 平均现金 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(representatives)}

IC 覆盖 1,205 个可评分信号日、5,334,811 行；预测文件保留 1,211 个信号日，回放含初始现金日共 1,212 日，年末无已成熟标签的信号仍正常交易。IC 用当日可评分股票计算，并按日期等权；回测则包含全部实际现金、成交约束及无法成交的股票，二者不应互相替代。模型最终分数的 IC 还含统一低波动项，不能全归因于新模型。另保存[训练内模型用因子情况]({out}/fitted_feature_usage.csv)、[类别份额]({out}/fitted_family_usage.csv)与[分数风格相关]({out}/score_style_correlations.csv)，帮助定位新增信息和风格倾斜；系数或树重要性不能解释为该因子的独立收益贡献。

{style_note}

固定集成不根据研究收益优化权重：线性四模型预测各转日截面 rank 后等权，RF/ExtraTrees 同样等权，XGBoost 单列；三个家族再各占 1/3。最后按同一规则重新取 rank 并加低波动项。

![三类代表模型在四个池中的净值]({out}/figures/paired_nav.png)

### 10.4 新因子是否仅在较低摩擦下有效

{cost_note}

对 261/220 列的 Ridge、RF、XGBoost 都增加同一项连续冲击，系数 k=20bp。该压力加在参考价差之上；成交量上限、现金和未成交规则不放宽。额外成交价格冲击为 $\frac{{2k}}{{3}}\sqrt{{q/V}}$（本次每证券每日只有一个净成交父单；一般累计成交使用积分差），q 是实际成交股数、V 是窗口市场股数。k 为统一压力情景，未用盘口校准。

| 方法 | 参考 Sharpe | 加冲击 Sharpe | 差值 | 加冲击 CAGR |
|---|---:|---:|---:|---:|
{chr(10).join(stress)}

增加冲击会改变可买整手数、现金余量和后续权重，所得持仓轨迹也变化，因此净 Sharpe 甚至 CAGR 不保证逐档单调下降。某一档压力结果上升不等于滑点创造收益；逐笔成本仍按不利方向验收。以上[固定实际持仓的成本诊断]({out}/realized_cost_diagnostics.csv)用于分开观察机械成本与路径变化。

![换手与统一冲击压力]({out}/figures/turnover_and_impact.png)

### 10.5 验收、定位和保留的限制

{count} 项现有测试通过。本轮回放独立检查历史分项费用到分、成交量上限、现金/持仓勾稽、T+1、订单余量与撤单状态、均价加价差/冲击；检查全部候选截面没有被暂存深度截断、批次分数与最终分数文件逐值相同。训练输入、模型、预测和账本均登记散列；旧版本与本轮原始输入不覆盖。

新增因子是否晋升，需要看多模型配对、成本压力及后续固定协议，不能只报本轮最高 Sharpe。正式 v24/v27 参考保持不变；本轮仍是候选历史研究。2025、2026 年没有读取收益进行评估。

[完整结果]({out}/comparison.csv) · [IC]({out}/ic_summary.csv) · [配对变化]({out}/factor_pool_pairs.csv) · [条件区间]({out}/factor_pool_effect.json) · [独立验收]({out}/audit.json) · [固定配置](config/rich_factor_study_v30.yaml)

"""
    report = ROOT / "PROJECT.md"
    text = report.read_text()
    marker = "## 附录 A："
    if "## 10. 扩充因子是否改善策略" in text:
        text = (
            text[: text.index("## 10. 扩充因子是否改善策略")]
            + text[text.index(marker) :]
        )
    text = text.replace(marker, block + marker, 1)
    note = "候选因子库 v29 已扩展到 261 列，按类别及训练期覆盖/冗余筛选；真实财报的 27 项定义另列待接入，详见第 9 节。"
    text = text.replace(
        note,
        note
        + " 61/93/261/220 列的匹配训练、预测和成交比较已完成，全部方法、成本压力与条件区间见第 10 节；未自动替换正式参考。",
    )
    report.write_text(text)
    for target in re.findall(r"!?\[[^\]]+\]\(([^)]+)\)", text):
        if not target.startswith(("https:", "http:", "#")):
            assert (ROOT / target.split("#")[0]).exists(), target
    readme = ROOT / "README.md"
    s = readme.read_text()
    line = "\n更新因子池研究：`scripts/fit_rich_factor_study.py`（prepare/fit/scores）、`scripts/run_rich_factor_study.py`、`scripts/analyze_rich_factor_study.py`、`scripts/publish_rich_factor_study.py`；固定协议 `config/rich_factor_study_v30.yaml`，结果见 PROJECT.md 第 10 节。\n"
    if line.strip() not in s:
        readme.write_text(s + line)
    current = ROOT / "config/current_research.yaml"
    pointer = yaml.safe_load(current.read_text())
    pointer["candidate_rich_factor_study"] = (
        "data/processed/a_share_rich_factor_study_v30"
    )
    pointer["candidate_rich_factor_promotion"] = (
        "Not promoted; paired historical research only; 2025/2026 remain SEALED."
    )
    current.write_text(yaml.safe_dump(pointer, sort_keys=False))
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
        P / "source_snapshot.json", {str(p.relative_to(ROOT)): sha(p) for p in source}
    )
    write_json(
        P / "environment.json",
        dict(
            python=sys.version,
            packages={
                n: importlib.metadata.version(n)
                for n in (
                    "numpy",
                    "pandas",
                    "pyarrow",
                    "scipy",
                    "scikit-learn",
                    "xgboost-cpu",
                    "matplotlib",
                    "PyYAML",
                )
            },
        ),
    )
    artifacts = [
        p
        for p in P.rglob("*")
        if p.is_file()
        and p.name != "release.json"
        and p.suffix
        in (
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
            ".py",
        )
    ]
    artifacts += [ROOT / "config/rich_factor_study_v30.yaml"]
    write_json(
        P / "release.json",
        dict(
            protocol="rich_factor_study_v30",
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            holdout_accessed=False,
            promoted=False,
            parent_factor_release_sha256=sha(ROOT / CFG["features"] / "release.json"),
            parent_study_release_sha256=sha(OLD / "release.json"),
            report_sha256=sha(report),
            tests_passed=count,
            audit=audit,
            artifacts={str(p.relative_to(ROOT)): sha(p) for p in artifacts},
        ),
    )
    print("Published v30; reference unchanged, holdout sealed.", flush=True)


if __name__ == "__main__":
    run()
