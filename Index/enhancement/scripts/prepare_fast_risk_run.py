"""Prepare a fresh fast-risk replay destination; never run accounts or change economics."""
import argparse
import json
from pathlib import Path
import shutil

from index_build.sources import digest
from index_paths import ENHANCEMENT
from prepare_supervised_run import relocate

DEFAULT_PROTOCOL = ENHANCEMENT / 'analysis/csi1000-fast-risk-portfolios-20261211-v1/protocol.json'
FROZEN_FILES = {
    'protocol.json': '95abe93ef0800cc78f9503d1edf3ff46aa97914fe5c8c9d99b7853fe897a58f9',
    'expected_calibration.json': '6db67bca85aacdc9205de0d1a9804f4b9d04029915b94fa08bb4750ce5b96b6d',
    'realized_risk_protocol.json': 'c8cf3625d83056ac13cb9ef46f794845977e02b208a5a8d82905038eecf7e8a2',
}


def prepare(output, protocol=DEFAULT_PROTOCOL):
    output, protocol = Path(output), Path(protocol)
    if output.exists() or output.is_symlink():
        raise FileExistsError('Replay output already exists: ' + str(output))
    output = output.resolve()
    private = ENHANCEMENT / 'data' / output.name
    if private.exists() or private.is_symlink():
        raise FileExistsError('Producer private destination already exists: ' + str(private))
    sources = {name: protocol if name == 'protocol.json' else protocol.parent / name
               for name in FROZEN_FILES}
    for name, source in sources.items():
        if digest(source) != FROZEN_FILES[name]:
            raise ValueError('Frozen input changed: ' + name)
    local = relocate(json.loads(protocol.read_text()), ENHANCEMENT.parent)
    expected = json.loads(sources['expected_calibration.json'].read_text())
    if not (expected['original_builtin_check_failed']
            and expected['numerical_payload_accepted_by_independent_check']
            and expected['private_audit_receipt_sha256']
            and expected['private_audit_source_sha256']):
        raise ValueError('Frozen calibration admission evidence is incomplete')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps(local, indent=2) + '\n')
    for name in ('expected_calibration.json', 'realized_risk_protocol.json'):
        shutil.copyfile(sources[name], output / name)
        if digest(output / name) != FROZEN_FILES[name]:
            raise RuntimeError('Prepared auxiliary input differs: ' + name)
    (output / 'preparation.json').write_text(json.dumps(dict(
        source_protocol_path=str(protocol.resolve()),
        source_protocol_sha256=FROZEN_FILES['protocol.json'],
        relocated_protocol_sha256=digest(output / 'protocol.json'),
        expected_calibration_sha256=FROZEN_FILES['expected_calibration.json'],
        realized_risk_protocol_sha256=FROZEN_FILES['realized_risk_protocol.json'],
        source_code_sha256=digest(Path(__file__)),
        output_path=str(output), private_output_path=str(private.resolve()),
        private_destination_created=False, accounts_run=False,
        modification='Only absolute helper paths relocated; helper hashes, economics, calibration admission evidence and realized-risk diagnostic settings preserved',
        input_lock='Frozen producer reads protocol.json and expected_calibration.json from --output before its first inputs.json lock; both are prepared here. Producer alone creates the still-absent private destination.',
        holdout_accessed=False), indent=2) + '\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    prepare(args.output, args.protocol)
