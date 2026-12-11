"""Archive an honest final conclusion, whether the precommitted target passes or fails."""
import json
import os
from datetime import datetime, timezone

from check_final_evaluation import INDEX, STATS, AUDIT, STUDY, FREEZE, check, read, sha


def seal():
    gates = check()
    stage_path = INDEX/'enhancement/config/final-evaluation-stage.json'
    stage = read(stage_path)
    assert stage['research_conclusion_sealed'] is False
    passed = all(gates.values())
    record = dict(sealed_at_utc=datetime.now(timezone.utc).isoformat(),
        candidate='hgb_mean_fast20', research_conclusion_sealed=True,
        strategy_target_validated=passed, performance_gates=gates,
        accounting_and_input_audits_passed=True, economic_attempts=1,
        test_based_reselection_or_tuning=False, further_test_optimization_allowed=False,
        formal_trading_admission=False, pristine_independent_holdout_claim=False,
        conclusion=('The frozen conditional historical validation meets its registered numerical gates; not certified live performance.' if passed else
                    'The frozen conditional historical validation does not meet every registered numerical gate. Archive the negative or partial result; do not retune on this period.'),
        statistics_manifest_sha256=sha(STATS/'manifest.json'),
        independent_statistics_receipt_sha256=sha(STATS.parent/'csi1000-final-statistics-independent-audit-20261211-v1/receipt.json'),
        independent_audit_manifest_sha256=sha(AUDIT/'manifest.json'),
        study_manifest_sha256=sha(STUDY/'manifest.json'),
        attempt_sha256=sha(FREEZE/'attempt-001.json'),
        protocol_sha256=sha(FREEZE/'protocol.json'))
    path = STATS/'seal.json'
    with path.open('x') as f:
        json.dump(record, f, indent=2, allow_nan=False); f.write('\n')
    stage.update(state='RESEARCH_CONCLUSION_SEALED_TARGET_PASSED' if passed else 'RESEARCH_CONCLUSION_SEALED_TARGET_NOT_MET',
        research_conclusion_sealed=True, strategy_target_validated=passed, outcomes_revealed=True,
        economic_attempts_completed=1, selected_candidate_further_test_runs_allowed=False,
        conclusion_seal_sha256=sha(path), independent_audit_manifest_sha256=sha(AUDIT/'manifest.json'),
        statistics_manifest_sha256=sha(STATS/'manifest.json'))
    tmp = stage_path.with_suffix('.seal.tmp')
    with tmp.open('x') as f:
        json.dump(stage, f, indent=2, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, stage_path)
    check(require_seal=True)


if __name__ == '__main__':
    seal()
