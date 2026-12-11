"""Register the sole authorized economic evaluation; never invoke a backtest here."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

INDEX = Path(__file__).resolve().parents[2]
FREEZE = INDEX/'enhancement/analysis/csi1000-final-freeze-20261211-v1'
OUT = INDEX/'enhancement/analysis/csi1000-final-reserved-20261211-v1'
STAGE = INDEX/'enhancement/config/final-evaluation-stage.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register(source_commit):
    stage = json.loads(STAGE.read_text())
    assert stage['attempts_started'] == 0 and stage['outcomes_revealed'] is False
    assert stage['selected_candidate_test_access_authorized'] is True
    assert stage['test_based_model_selection_allowed'] is False
    assert not (OUT/'consumed.json').exists() and not (OUT/'daily.csv').exists()
    assert len(source_commit) == 40 and all(c in '0123456789abcdef' for c in source_commit)
    protocol = FREEZE/'protocol.json'
    assert sha(protocol) == stage['protocol_sha256']
    packet = json.loads((FREEZE/'pretest-packet.json').read_text())
    for name, digest in packet['files_sha256'].items():
        assert sha(INDEX/name) == digest, name
    attempt = dict(attempt=1, candidate=stage['candidate'], protocol_sha256=sha(protocol),
        authorization_sha256=sha(FREEZE/'authorization.json'),
        calendar_addendum_sha256=sha(FREEZE/'calendar-addendum.json'),
        pretest_packet_sha256=sha(FREEZE/'pretest-packet.json'), frozen_source_commit=source_commit,
        inputs_sha256=sha(OUT/'inputs-v2.json'),
        statistics_source_sha256=sha(Path(__file__).with_name('summarize_final_reserved.py')),
        registered_at_utc=datetime.now(timezone.utc).isoformat(),
        economic_runs_previously_started=0, outcomes_previously_revealed_for_this_frozen_run=False,
        legacy_test_exposure=True, pristine_holdout_claim=False,
        no_test_based_reselection_or_tuning=True)
    path = FREEZE/'attempt-001.json'
    with path.open('x') as f:
        json.dump(attempt, f, indent=2, allow_nan=False); f.write('\n')
    stage.update(state='FINAL_EVALUATION_REGISTERED_ONCE', attempts_started=1,
        inputs_sha256=attempt['inputs_sha256'], registered_attempt_sha256=sha(path),
        frozen_source_commit=source_commit, pretest_packet_sha256=sha(FREEZE/'pretest-packet.json'))
    tmp = STAGE.with_suffix('.registration.tmp')
    with tmp.open('x') as f:
        json.dump(stage, f, indent=2, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, STAGE)
    print(json.dumps(dict(attempt=str(path), sha256=sha(path), inputs_sha256=attempt['inputs_sha256'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-commit', required=True)
    register(p.parse_args().source_commit)
