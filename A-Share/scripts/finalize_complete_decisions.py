"""Publish the decision/label separation and the final unified report for this iteration."""

from pathlib import Path
import gzip
import hashlib
import json
import re
import tarfile
import shutil
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.experiment_registry import sha256_file

P = ROOT / "data/processed/a_share_complete_decisions_v27"
OLD = ROOT / "data/processed/a_share_execution_spread_v26"


def run():
    audit = json.loads((P / "audit.json").read_text())
    previous = json.loads((OLD / "release.json").read_text())
    base = gzip.decompress((P / "previous_report.md.gz").read_bytes()).decode()
    assert hashlib.sha256(base.encode()).hexdigest() == previous["report"]["sha256"]
    stats = pd.read_csv(P / "comparison.csv")
    ref = stats.set_index("model").loc["xgboost"]
    effects = pd.read_csv(P / "boundary_effects.csv")
    report = base.replace(
        "执行参考更新为 v26：",
        "执行参考更新为 v27（沿用 v26 成交规则，补全年末决策）：",
    )
    report = re.sub(
        r"Sharpe 1\.492、CAGR 17\.25%、最大回撤 9\.78%、Calmar 1\.763",
        f"Sharpe {ref.sharpe:.3f}、CAGR {ref.cagr:.2%}、最大回撤 {ref.max_drawdown:.2%}、Calmar {ref.calmar:.3f}",
        report,
        count=1,
    )
    extra = f"""### 6.7 年末决策与标签评分分开

旧回放只排程到 12-27，原因是沿用了标签在研究期内成熟的截止日。标签是否已成熟决定能否训练/评价该条收益，却不决定能否使用已经生成的预测交易。现在补入 **2024-12-30、12-31** 两次决策；使用的因子和预测均在相应下单前可知，不读取 2025 标签，期末保留实际持仓，不强制清仓。

9 个模型的净值、持仓、订单、成交和五袖表，在 12-30 之前与 v26 **逐项精确一致**，差异仅来自最后两个交易日恢复调仓。固定 XGBoost 参考 Sharpe 从 {effects.set_index('model').loc['xgboost','old_sharpe']:.4f} 变为 {ref.sharpe:.4f}。这是恢复回测日程完整性，不是新的选股优化；最初首日现金启动设置保持不变。

[年末修订对照](data/processed/a_share_complete_decisions_v27/boundary_effects.csv) · [完整决策验收](data/processed/a_share_complete_decisions_v27/audit.json)

"""
    report = report.replace(
        "## 7. 验收、版本与下一步", extra + "## 7. 验收、版本与下一步"
    )
    totals = {
        k: previous[k] + audit[n]
        for k, n in [
            ("fills_checked", "fills"),
            ("orders_checked", "orders"),
            ("lifecycle_events_checked", "lifecycle_events"),
        ]
    }
    report = report.replace(
        "本轮共 **72 组**", "本轮共 **81 组**（72 组执行/价差对照 + 9 组完整年末决策）"
    )
    for old, value in [
        (previous["fills_checked"], totals["fills_checked"]),
        (previous["orders_checked"], totals["orders_checked"]),
        (previous["lifecycle_events_checked"], totals["lifecycle_events_checked"]),
    ]:
        report = report.replace(f"{old:,}", f"{value:,}")
    tests = re.search(
        r"(\d+) passed",
        Path("/tmp/complete_v27_tests.log").read_text().splitlines()[-1],
    )
    assert tests
    report = re.sub(
        r"全套 \*\*\d+ 项测试通过\*\*", f"全套 **{tests.group(1)} 项测试通过**", report
    )
    report = report.replace(
        "[当前版本发布记录](data/processed/a_share_execution_spread_v26/release.json)",
        "[当前版本发布记录](data/processed/a_share_complete_decisions_v27/release.json)",
    )
    report = report.replace(
        "图中含完整账户、现金和未完全成交的影响。当前半价位参考平均现金",
        "图为 v26 的成本情景对照；v27 的差异只在最后两日。v26 半价位参考平均现金",
    )
    report = report.replace(
        "`config/execution_spread_v26.yaml`、`data/processed/a_share_execution_spread_v26/`",
        "`config/complete_decisions_v27.yaml`、`data/processed/a_share_complete_decisions_v27/`",
    )
    (ROOT / "PROJECT.md").write_text(report)
    cp = ROOT / "config/current_research.yaml"
    current = yaml.safe_load(cp.read_text())
    current.update(
        status="active_repaired_training_v24_execution_v27",
        execution_config="config/complete_decisions_v27.yaml",
        execution_results="data/processed/a_share_complete_decisions_v27",
    )
    cp.write_text(yaml.safe_dump(current, sort_keys=False))
    readme = ROOT / "README.md"
    s = (
        readme.read_text()
        .replace(
            "`config/execution_spread_v26.yaml`，默认",
            "`config/complete_decisions_v27.yaml`，默认",
        )
        .replace(
            "`data/processed/a_share_execution_spread_v26/` |",
            "`data/processed/a_share_execution_spread_v26/`；年末完整决策见 `data/processed/a_share_complete_decisions_v27/` |",
        )
    )
    readme.write_text(s)
    shutil.copyfile("/tmp/complete_v27_tests.log", P / "tests.txt")
    files = sorted(
        set(
            [
                *ROOT.glob("src/quant_research/**/*.py"),
                *ROOT.glob("scripts/*.py"),
                *ROOT.glob("tests/*.py"),
                *ROOT.glob("config/*v27.yaml"),
                ROOT / "config/current_research.yaml",
                ROOT / "config/research_access_policy.yaml",
                ROOT / "requirements-dev.lock",
                ROOT / "pyproject.toml",
            ]
        )
    )
    with tarfile.open(P / "source_snapshot.tar.gz", "w:gz") as tar:
        for file in files:
            tar.add(file, arcname=file.relative_to(ROOT), recursive=False)
    (P / "source_snapshot.json").write_text(
        json.dumps({str(f.relative_to(ROOT)): sha256_file(f) for f in files}, indent=2)
        + "\n"
    )
    artifacts = [
        *P.glob("*.json"),
        *P.glob("*.csv"),
        *P.glob("*.yaml"),
        *P.glob("*.gz"),
        *P.glob("*.txt"),
    ]
    result = {
        "cases": 81,
        "new_complete_decision_cases": 9,
        **totals,
        "tests_passed": int(tests.group(1)),
        "reference_sharpe": float(ref.sharpe),
        "reference_cagr": float(ref.cagr),
        "reference_max_drawdown": float(ref.max_drawdown),
        "reference_calmar": float(ref.calmar),
        "report": {"path": "PROJECT.md", "sha256": sha256_file(ROOT / "PROJECT.md")},
        "config_sha256": sha256_file(ROOT / "config/complete_decisions_v27.yaml"),
        "current_pointer_sha256": sha256_file(cp),
        "parent_execution_release_sha256": sha256_file(OLD / "release.json"),
        "runs_manifest_sha256": sha256_file(P / "runs/manifest.json"),
        "decision_label_separated": True,
        "holdout": {
            "state": "SEALED",
            "new_2025_or_2026_fitting_selection_or_performance": False,
        },
        "artifacts": {
            str(f.relative_to(P)): sha256_file(f)
            for f in artifacts
            if f.name != "release.json"
        },
    }
    (P / "release.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            k: result[k]
            for k in ["cases", "tests_passed", "reference_sharpe", "reference_cagr"]
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
