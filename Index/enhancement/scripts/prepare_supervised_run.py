"""Prepare a fresh replay destination while relocating pinned helper paths only."""
import argparse
import json
from pathlib import Path

from index_build.sources import digest
from index_paths import ENHANCEMENT


def relocate(protocol, index_root):
    result = json.loads(json.dumps(protocol))
    helpers = {}
    for origin, expected in result['helper_pins'].items():
        _, marker, relative = origin.partition('/Index/')
        if not marker or '..' in Path(relative).parts:
            raise ValueError('Unsupported helper origin: ' + origin)
        destination = index_root / relative
        if digest(destination) != expected:
            raise ValueError('Pinned helper changed: ' + relative)
        helpers[str(destination.resolve())] = expected
    if len(helpers) != len(result['helper_pins']):
        raise ValueError('Helper paths collide')
    result['helper_pins'] = helpers
    return result


def prepare(output):
    source = ENHANCEMENT / 'analysis/csi1000-supervised-enhancement-20261210-v1/protocol.json'
    if digest(source) != '01d3e2299634341a3cc7173507e698c86555463b4f1ce23bd7e2776d27546809':
        raise ValueError('Original economic protocol changed')
    protocol = relocate(json.loads(source.read_text()), ENHANCEMENT.parent)
    # No output, target, alpha, budget or cost parameter is changed.
    output.mkdir(parents=True, exist_ok=False)
    target = output / 'protocol.json'
    target.write_text(json.dumps(protocol, indent=2) + '\n')
    (output / 'preparation.json').write_text(json.dumps(dict(
        source_protocol_sha256=digest(source), relocated_protocol_sha256=digest(target),
        source_code_sha256=digest(Path(__file__)),
        modification='Absolute helper paths relocated; all helper content hashes and economic settings preserved',
        holdout_accessed=False), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    prepare(parser.parse_args().output)
