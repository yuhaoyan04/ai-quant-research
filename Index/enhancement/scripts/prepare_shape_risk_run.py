"""Prepare an isolated replay with identical economics and local helper paths."""
import argparse
import json
from pathlib import Path
import shutil

from index_build.sources import digest
from index_paths import ENHANCEMENT
from prepare_supervised_run import relocate


def prepare(output):
    source = ENHANCEMENT / 'analysis/csi1000-shape-risk-portfolios-20261211-v1'
    protocol = source / 'protocol.json'
    if digest(protocol) != '8d2ecfe5aa2187cea0fc4e450538f4eeaf613e9fced93306677d2fc07d9a44ba':
        raise ValueError('Frozen economic protocol changed')
    local = relocate(json.loads(protocol.read_text()), ENHANCEMENT.parent)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps(local, indent=2) + '\n')
    shutil.copyfile(source / 'realized_risk_protocol.json', output / 'realized_risk_protocol.json')
    (output / 'preparation.json').write_text(json.dumps(dict(
        source_protocol_sha256=digest(protocol), relocated_protocol_sha256=digest(output / 'protocol.json'),
        source_code_sha256=digest(Path(__file__)),
        modification='Only absolute helper paths relocated; all helper hashes, economics and realized-risk diagnostic settings preserved',
        holdout_accessed=False), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
