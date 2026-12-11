"""Prepare a fresh conditional consensus replay; preserve all financial parameters."""
import argparse
import json
from pathlib import Path
import shutil

from index_build.sources import digest
from index_paths import ENHANCEMENT
from prepare_supervised_run import relocate

SOURCE = ENHANCEMENT / 'analysis/csi1000-consensus-portfolios-20261211-v1'
PROTOCOL_SHA = '02fd4c37aa96fc23d05b63dc8fd9406ea09f0a1ef2c853bcbeb562317c288704'
AUXILIARY = {
    'expected_calibration.json': '6db67bca85aacdc9205de0d1a9804f4b9d04029915b94fa08bb4750ce5b96b6d',
    'realized_risk_protocol.json': 'c8cf3625d83056ac13cb9ef46f794845977e02b208a5a8d82905038eecf7e8a2',
}


def prepare(output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError('Replay output already exists: ' + str(output))
    output = output.resolve()
    private = ENHANCEMENT / 'data' / output.name
    if private.exists() or private.is_symlink():
        raise FileExistsError('Producer private destination already exists: ' + str(private))
    protocol = SOURCE / 'protocol.json'
    assert digest(protocol) == PROTOCOL_SHA, 'Frozen financial protocol changed'
    for name, expected in AUXILIARY.items():
        assert digest(SOURCE / name) == expected, name
    metadata = SOURCE / 'metadata_addendum.json'
    correction = json.loads(metadata.read_text())
    assert correction['source_protocol_sha256'] == PROTOCOL_SHA
    assert correction['financial_parameters_changed'] is False and correction['holdout_accessed'] is False
    local = relocate(json.loads(protocol.read_text()), ENHANCEMENT.parent)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps(local, indent=2) + '\n')
    for name in [*AUXILIARY, 'metadata_addendum.json']:
        shutil.copyfile(SOURCE / name, output / name)
        assert digest(SOURCE / name) == digest(output / name)
    (output / 'preparation.json').write_text(json.dumps(dict(
        source_protocol_sha256=PROTOCOL_SHA, relocated_protocol_sha256=digest(output / 'protocol.json'),
        source_code_sha256=digest(Path(__file__)), auxiliary_sha256={name: digest(output / name) for name in [*AUXILIARY, 'metadata_addendum.json']},
        output_path=str(output), private_output_path=str(private), accounts_run=False,
        private_destination_created=False, holdout_accessed=False,
        modification='Only helper paths relocated; financial values, uncertainty, risk envelope, corrected fit-clock metadata and calibration evidence unchanged'), indent=2) + '\n')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
