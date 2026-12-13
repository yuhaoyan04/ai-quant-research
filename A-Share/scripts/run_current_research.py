"""Run the active corrected chain. Held-out evaluation is deliberately not a phase."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--phase",
        choices=[
            "data",
            "fit",
            "prepare",
            "factorial",
            "controllers",
            "stress",
            "analysis",
            "audit",
            "execution",
            "execution_analysis",
            "all",
        ],
        default="all",
    )
    p.add_argument("--workers", type=int, default=48)
    a = p.parse_args()
    current = yaml.safe_load((ROOT / "config/current_research.yaml").read_text())
    active=current.get('active_research_entry')
    if active in {'scripts/verify_final_evaluation_v88.py','scripts/verify_strategy_development_v101.py','scripts/verify_publication_v104.py','scripts/verify_reader_report_v105.py','scripts/verify_reader_report_v106.py','scripts/verify_costed_groups_v111.py'}:
        if a.phase not in {'audit','all'}:
            p.error('Final project is read-only; additional testing requires a new explicit protocol')
        subprocess.run([sys.executable,str(ROOT/active)],cwd=ROOT,check=True)
        return
    if active == 'scripts/run_style_retention_v87.py':
        if a.phase not in {'execution','analysis','audit','all'}:
            p.error('Fixed style-retention research does not enable fitting or reserved evaluation')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase],cwd=ROOT,check=True)
        return
    if active == 'scripts/run_residual_amplitude_v86.py':
        if a.phase not in {'execution','analysis','audit','all'}:
            p.error('Residual-amplitude research does not enable fitting or reserved evaluation')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase],cwd=ROOT,check=True)
        return
    if active == 'scripts/run_signal_mapping_v85.py':
        if a.phase not in {'execution','analysis','audit','all'}:
            p.error('Fixed-forecast signal mapping does not permit fitting or reserved evaluation')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase],cwd=ROOT,check=True)
        return
    if active == 'scripts/run_training_alignment_v84.py':
        if a.phase not in {'fit','execution','analysis','audit','all'}:
            p.error('Training-alignment study supports fit/execution/analysis/audit/all; reserved evaluation is unavailable')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase],cwd=ROOT,check=True)
        return
    if active == 'scripts/run_iteration_v83.py':
        if a.phase not in {'audit','analysis','all'}:
            p.error('This fixed-score iteration supports audit/analysis/all; no new fitting or holdout evaluation')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase],cwd=ROOT,check=True)
        return
    if active == 'scripts/run_modular_v82.py':
        if a.phase not in {'data','fit','execution','analysis','audit','all'}:
            p.error('Unsupported modular research phase')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase],cwd=ROOT,check=True)
        return
    if active == 'scripts/run_research_v81.py':
        phases = {'data': 'data', 'fit': 'train', 'execution': 'replay',
                  'analysis': 'report', 'audit': 'audit', 'all': 'all'}
        if a.phase not in phases:
            p.error('Unsupported research revision phase')
        subprocess.run([sys.executable, str(ROOT / active), '--phase', phases[a.phase]],
                       cwd=ROOT, check=True)
        return
    if active=='scripts/run_final_replay_v78.py':
        if a.phase not in {'audit','analysis','execution','all'}:
            p.error('Final fixed-strategy replay does not permit fitting or strategy search')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase,'--workers',str(a.workers)],cwd=ROOT,check=True)
        return
    if active=='scripts/run_remaining_audit_v77.py':
        if a.phase not in {'audit','analysis','all'}:
            p.error('The remaining-audit entry does not enable strategy fitting or new portfolio evaluation')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase,'--workers',str(a.workers)],cwd=ROOT,check=True)
        return
    if active=='scripts/run_model_integrity_v76.py':
        if a.phase not in {'audit','analysis','all'}:
            p.error('The active model audit does not enable fitting or strategy evaluation')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase,'--workers',str(a.workers)],cwd=ROOT,check=True)
        return
    if active in {'scripts/run_data_integrity_v75.py','scripts/run_account_risk_v74.py'}:
        allowed={'data','audit','analysis','all'} if active.endswith('v75.py') else {'execution','audit','analysis','all'}
        if a.phase not in allowed:
            p.error('The active data-audit chain does not enable fitting or strategy evaluation')
        subprocess.run([sys.executable,str(ROOT/active),'--phase',a.phase,'--workers',str(a.workers)],cwd=ROOT,check=True)
        return
    if current.get("active_research_entry") in {"scripts/run_strategy_research_v64.py", "scripts/run_strategy_research_v65.py"}:
        if a.phase not in {"data", "prepare", "fit", "execution", "audit", "analysis", "all"}:
            p.error("Active strategy study supports data/prepare/fit/execution/audit/analysis/all")
        subprocess.run([sys.executable, str(ROOT / current["active_research_entry"]),
                        "--phase", a.phase, "--workers", str(a.workers)], cwd=ROOT, check=True)
        return
    if current.get("active_research_protocol") == "config/end_to_end_v60.yaml":
        if a.phase not in {"data", "prepare", "fit", "execution", "audit", "analysis", "all"}:
            p.error("Repaired full-market study supports data/prepare/fit/execution/audit/analysis/all only")
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["active_research_protocol"]).read_text())
        )
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/run_final_research_v60.py"),
             "--phase", a.phase, "--workers", str(a.workers)],
            cwd=ROOT, check=True,
        )
        return
    revision = current.get("pending_data_revision", {})
    if revision.get("required"):
        if a.phase in {"all", "fit", "execution", "factorial", "controllers", "stress", "execution_analysis"}:
            raise RuntimeError(
                "A confirmed market-data repair still requires full cross-section/model rebuilding. "
                "Use --phase data/audit/analysis for the dated-action candidate; "
                "existing results describe their original immutable snapshot only."
            )
        phases = {"data": "all", "prepare": "build", "audit": "audit", "analysis": "report"}
        if a.phase in phases:
            subprocess.run([sys.executable, str(ROOT / revision["entry"]),
                "--phase", phases[a.phase]], cwd=ROOT, check=True)
            return
    if a.phase == "execution" and current.get("active_execution_entry") in {
        "scripts/run_physical_matrix_v57.py",
        "scripts/run_physical_matrix_v58.py",
    }:
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["active_research_protocol"]).read_text())
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / current["active_execution_entry"]),
                "--matrix",
                "core",
                "--workers",
                str(a.workers),
            ],
            cwd=ROOT,
            check=True,
        )
        return
    if a.phase == "analysis" and current.get("report_publisher") in {
        "scripts/publish_physical_progress_v56.py",
        "scripts/publish_physical_progress_v58.py",
    }:
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["active_research_protocol"]).read_text())
        )
        subprocess.run(
            [sys.executable, str(ROOT / current["report_publisher"])],
            cwd=ROOT,
            check=True,
        )
        subprocess.run(
            [
                "node",
                str(ROOT / "scripts/render_report_html.js"),
                os.environ.get(
                    "QUANT_REPORT_NODE_MODULES", "/tmp/quant-report-math/node_modules"
                ),
            ],
            cwd=ROOT,
            check=True,
        )
        return
    if current.get("active_research_protocol") in {
        "config/end_to_end_v53.yaml",
        "config/end_to_end_v55.yaml",
    }:
        phases = dict(
            data="data",
            prepare="data",
            fit="models",
            execution="replay",
            audit="audit",
            analysis="report",
            all="all",
        )
        if a.phase not in phases:
            p.error(
                "Paired study supports data/prepare/fit/execution/audit/analysis/all only"
            )
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["active_research_protocol"]).read_text())
        )
        entry = (
            "run_end_to_end_v55.py"
            if current["active_research_protocol"].endswith("v55.yaml")
            else "run_end_to_end_v53.py"
        )
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / entry), phases[a.phase]],
            cwd=ROOT,
            check=True,
        )
        return
    if current.get("active_research_protocol") == "config/data_repair_v49.yaml":
        if a.phase not in {"data", "fit", "execution", "audit", "analysis", "all"}:
            p.error(
                "Active data repair supports data/fit/execution/audit/analysis/all only"
            )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/run_audited_research_v49.py"),
                "--phase",
                a.phase,
            ],
            cwd=ROOT,
            check=True,
        )
        return
    if current.get("active_research_protocol") == "config/portfolio_decisions_v45.yaml":
        audits = [
            "analyze_portfolio_decisions_v45.py",
            "audit_portfolio_prices_v45.py",
            "audit_portfolio_lineage_v45.py",
            "analyze_frequency_control_v45.py",
            "analyze_rank_tie_control_v45.py",
            "audit_all_portfolio_prices_v45.py",
        ]
        prepare = ["prepare_portfolio_v45.py", "prepare_frequency_control_v45.py"]
        execution = [
            "research_portfolio_decisions_v45.py",
            "research_frequency_control_v45.py",
            "research_rank_tie_control_v45.py",
        ]
        report = [
            "diagnose_portfolio_calibration_v45.py",
            "evaluate_portfolio_uncertainty_v45.py",
            "publish_portfolio_decisions_v45.py",
        ]
        phases = {
            "prepare": prepare,
            "execution": execution,
            "audit": audits,
            "analysis": audits + report,
            "execution_analysis": audits + report,
            "all": prepare + execution + audits + report,
        }
        if a.phase not in phases:
            p.error(
                "Active portfolio study reuses frozen scores; stock fitting and reserved-period evaluation are unavailable"
            )
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["active_research_protocol"]).read_text())
        )
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        for script in phases[a.phase]:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script)],
                cwd=ROOT,
                check=True,
                env=env,
            )
        return
    if current.get("active_research_protocol") == "config/direction_execution_v44.yaml":
        audits = [
            "analyze_direction_execution_v44.py",
            "audit_direction_prices_v44.py",
            "audit_direction_lineage_v44.py",
        ]
        phases = {
            "execution": ["research_direction_execution_v44.py"],
            "audit": audits,
            "analysis": audits
            + ["analyze_market_context_v44.py", "publish_direction_execution_v44.py"],
            "execution_analysis": audits
            + ["analyze_market_context_v44.py", "publish_direction_execution_v44.py"],
            "all": ["research_direction_execution_v44.py"]
            + audits
            + ["analyze_market_context_v44.py", "publish_direction_execution_v44.py"],
        }
        if a.phase not in phases:
            p.error(
                "Active v44 reuses frozen scores; model fitting and reserved-period evaluation are unavailable"
            )
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["active_research_protocol"]).read_text())
        )
        for script in phases[a.phase]:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True
            )
        return
    if current.get("active_research_protocol") == "config/persistent_targets_v41.yaml":
        phases = {
            "execution": ["research_persistent_targets_v41.py"],
            "audit": ["analyze_persistent_targets_v41.py"],
            "analysis": [
                "analyze_persistent_targets_v41.py",
                "publish_persistent_targets_v41.py",
            ],
            "execution_analysis": [
                "analyze_persistent_targets_v41.py",
                "publish_persistent_targets_v41.py",
            ],
            "all": [
                "research_persistent_targets_v41.py",
                "analyze_persistent_targets_v41.py",
                "publish_persistent_targets_v41.py",
            ],
        }
        if a.phase not in phases:
            p.error(
                "Active v41 uses frozen models; only all/execution/analysis/execution_analysis/audit are supported"
            )
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["active_research_protocol"]).read_text())
        )
        for script in phases[a.phase]:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True
            )
        return
    if current["version"] == "final_multifold_v32":
        phases = {
            "all": [("research_final_multifold.py", [])],
            "fit": [("fit_final_multifold.py", ["--phase", "fit", "--workers", "6"])],
            "prepare": [("fit_final_multifold.py", ["--phase", "prepare"])],
            "execution": [
                ("complete_final_multifold.py", ["--workers", "12"]),
                ("run_final_walkforward.py", []),
            ],
            "analysis": [
                ("analyze_final_factors.py", []),
                ("analyze_final_multifold.py", []),
                ("publish_final_multifold.py", []),
            ],
            "audit": [("analyze_final_multifold.py", [])],
        }
        if a.phase not in phases:
            p.error(
                "This historical phase belongs to v24; active v32 supports all/prepare/fit/execution/analysis/audit"
            )
        require_sealed_research_policy(
            yaml.safe_load((ROOT / current["framework_config"]).read_text())
        )
        for script, arguments in phases[a.phase]:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / script), *arguments],
                cwd=ROOT,
                check=True,
            )
        return
    config = ROOT / current["framework_config"]
    cfg = yaml.safe_load(config.read_text())
    require_sealed_research_policy(cfg)

    def run(script, *args):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
            cwd=ROOT,
            check=True,
        )

    phases = (
        [
            "data",
            "fit",
            "prepare",
            "factorial",
            "controllers",
            "stress",
            "analysis",
            "audit",
            "execution",
            "execution_analysis",
        ]
        if a.phase == "all"
        else [a.phase]
    )
    for phase in phases:
        archived = ROOT / current["results"]
        if (
            phase in {"prepare", "analysis", "audit"}
            and (archived / "release.json").exists()
        ):
            import json
            from quant_research.experiment_registry import sha256_file

            receipt = json.loads((archived / "release.json").read_text())
            assert (
                sha256_file(config) == receipt["config_sha256"]
            ), "Changed configuration requires a new output version"
            for name, digest in receipt["artifacts"].items():
                assert sha256_file(archived / name) == digest
            print(
                "Verified archived framework evidence; no overwrite:", phase, flush=True
            )
            continue
        if phase == "data":
            run("build_repaired_research.py")
        elif phase == "fit":
            run("fit_framework_transfer.py", "--config", config)
            args = [
                "--prepared",
                current["prepared"],
                "--labels",
                current["labels"],
                "--output",
                current["market_scores"],
            ]
            run("fit_market_exposure.py", *args)
            if not (
                ROOT / current["market_scores"] / "reconstruction_audit.json"
            ).exists():
                run("fit_market_exposure.py", "--audit-only", *args)
        elif phase in ["prepare", "factorial", "controllers", "stress"]:
            run(
                "run_framework_transfer.py",
                "--phase",
                phase,
                "--workers",
                a.workers,
                "--config",
                config,
            )
        elif phase == "analysis":
            run("analyze_framework_transfer.py", "--config", config)
            run("plot_framework_transfer.py", "--config", config)
        elif phase == "execution":
            run(
                "run_execution_operations.py",
                "--config",
                "config/execution_operations_v25.yaml",
                "--workers",
                a.workers,
            )
            run(
                "run_execution_operations.py",
                "--config",
                "config/execution_spread_v26.yaml",
                "--workers",
                a.workers,
            )
            run(
                "run_execution_operations.py",
                "--config",
                current["execution_config"],
                "--workers",
                a.workers,
            )
        elif phase == "execution_analysis":
            import json
            from quant_research.experiment_registry import sha256_file

            dest = ROOT / current["execution_results"]
            if (dest / "release.json").exists():
                receipt = json.loads((dest / "release.json").read_text())
                assert (
                    sha256_file(ROOT / current["execution_config"])
                    == receipt["config_sha256"]
                ), "Changed execution configuration requires a new output version"
                for name, digest in receipt["artifacts"].items():
                    assert sha256_file(dest / name) == digest
                print("Verified archived execution evidence; no overwrite", flush=True)
            else:
                run("analyze_execution_operations.py")
                run(
                    "analyze_execution_operations.py",
                    "--config",
                    "config/execution_spread_v26.yaml",
                )
                run("analyze_complete_decisions.py")
                run("plot_execution_spread.py")
        else:
            run("audit_repaired_research.py")
            run(
                "audit_close5d_pipeline.py",
                current["results"],
                "factorial",
                "controllers",
                "stress",
            )
            run("audit_framework_transfer_clocks.py", "--config", config)


if __name__ == "__main__":
    main()
