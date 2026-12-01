"""Add the final evidence interpretation without changing frozen numerical artifacts."""

from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file as sha
from fit_model_attribution import P, write_json


def run():
    release = json.loads((P / "release.json").read_text())
    report = ROOT / "PROJECT.md"
    text = report.read_text()
    previous = sha(report)
    d = pd.read_csv(P / "comparison.csv")
    r = d.loc[d.variant.eq("reference")].set_index("model")
    s = pd.read_csv(P / "signal_diagnostics.csv").set_index("model")
    f = pd.read_csv(P / "fit_generalization_diagnostics.csv").set_index("model")
    t = pd.read_csv(P / "tree_capacity.csv").set_index("model")
    c = pd.read_csv(P / "paired_contrasts.csv")
    row = c.loc[
        c.setting.eq("base_l2_100") & c.contrast.eq("recipe_vs_reference")
    ].iloc[0]
    opening = f"本轮结论：没有发现一套统一适用于全部模型的因子数量、筛选或平滑方案。当前只保留局部候选：61 列 XGBoost 加强 L2 后净 Sharpe {r.loc['base_l2_100','sharpe']:.3f}，相对同样本参考 +{row.delta_sharpe:.3f}，条件 95% 区间 [{row.conditional_ci_lower:+.3f}, {row.conditional_ci_upper:+.3f}]，仍包含零；价格类增量 121 列为 {r.loc['branch_price','sharpe']:.3f}，261 列联合保守配置为 {r.loc['full_guarded','sharpe']:.3f}。不把历史最高值自动晋升为正式策略。\n\n"
    target = "### 11.1 问题、固定项与实验范围\n\n"
    if opening not in text:
        text = text.replace(target, target + opening, 1)
    evidence = f"实际证据更符合噪声拟合扩大，而非树深不足：261 列深度 5→7 后，平均叶子数 {t.loc['full_xgboost','mean_leaves']:.1f}→{t.loc['full_depth7','mean_leaves']:.1f}，训练抽样 IC {f.loc['full_xgboost','train_sample_mean_ic']:.4f}→{f.loc['full_depth7','train_sample_mean_ic']:.4f}，研究原 IC 却 {s.loc['full_xgboost','raw_rank_ic']:.4f}→{s.loc['full_depth7','raw_rank_ic']:.4f}，净 Sharpe {r.loc['full_xgboost','sharpe']:.3f}→{r.loc['full_depth7','sharpe']:.3f}。这是与过拟合解释一致的诊断，单随机种子和市场时期差异仍限制因果结论。[实际树容量](data/processed/a_share_model_attribution_v31/tree_capacity.csv)另列树数、叶子数和使用因子数。\n\n"
    target = "### 11.4 拟合增强是否真正转化为预测和持仓\n\n"
    if evidence not in text:
        text = text.replace(target, target + evidence, 1)
    pairs = [
        f"{pool}_{model}"
        for pool in ["base", "full"]
        for model in ["ridge", "rf", "xgboost"]
    ]
    improved = sum(r.loc[n + "_smooth", "sharpe"] > r.loc[n, "sharpe"] for n in pairs)
    closing = f"当前不采用统一平滑：六个跨模型共同对照只有 {improved}/6 个提高净 Sharpe，虽然候选排名普遍更稳定。已有五袖与缓冲可能使额外平滑的作用有限，同时平滑引入延迟；本轮未独立分离这两种机制。同样，108 列相关性均衡池在三个模型上均下降，不能把低相关直接等同于预测有效。后续保留模型与因子分支的配套比较，不强制所有模型使用同一筛选结果。\n\n"
    target = "### 11.6 验收与本轮定位\n\n"
    if closing not in text:
        text = text.replace(target, target + closing, 1)
    if previous != sha(report):
        raise RuntimeError("Report changed during review")
    report.write_text(text)
    (P / "report_reviewed.md.gz").write_bytes(
        gzip.compress(report.read_bytes(), mtime=0)
    )
    write_json(
        P / "report_review.json",
        dict(
            scope="Interpretation-only update to the one dynamic report; all frozen models, returns, ledgers and release artifacts remain unchanged.",
            created_utc=datetime.now(timezone.utc).isoformat(),
            parent_release_sha256=sha(P / "release.json"),
            published_report_sha256=release["report_sha256"],
            reviewed_report_sha256=sha(report),
            reviewed_copy_sha256=sha(P / "report_reviewed.md.gz"),
            review_source_sha256=sha(Path(__file__)),
            holdout_accessed=False,
            numerical_artifacts_changed=False,
        ),
    )
    print("Reviewed interpretation saved; numerical release unchanged.")


if __name__ == "__main__":
    run()
