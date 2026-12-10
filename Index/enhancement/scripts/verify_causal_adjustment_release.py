"""Verify the development adjustment release using public receipts and source code."""
from hashlib import sha256
import json
from pathlib import Path

from index_paths import INDEX


def verify(index=INDEX):
    stage = json.loads((index/'enhancement/config/research-stage.json').read_text())
    binding = stage['adjusted_quote_release']
    bundle = index / binding['bundle']

    def read_pinned(path, expected):
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f'Hash mismatch at {path}')
        return json.loads(payload)

    release = read_pinned(bundle/'manifest.json',binding['manifest_sha256'])
    names = {'adjusted_panel_manifest.json','audit.json','summary.json'}
    if set(release['files']) != names:
        raise ValueError('Unexpected public adjustment evidence files')
    evidence = {name:read_pinned(bundle/name,h) for name,h in release['files'].items()}
    panel, audit, summary = (evidence[n] for n in ['adjusted_panel_manifest.json','audit.json','summary.json'])
    parent_binding = stage['research_quote_release']
    parent_manifest = read_pinned(index/parent_binding['bundle']/'manifest.json',parent_binding['manifest_sha256'])
    years = list(range(2006,2025))
    if not (panel['protocol'] == 'causal_reference_adjustment_v1' and audit['passed'] is True
            and panel['parent_manifest_sha256'] == audit['parent_manifest_sha256'] == parent_manifest['files']['panel_manifest.json']
            and audit['manifest_sha256'] == release['files']['adjusted_panel_manifest.json']
            and panel['summary_sha256'] == release['files']['summary.json']
            and audit['archived_reference_implementation_sha256'] == panel['reference_implementation_sha256']
            and audit['code_sha256']['build_causal_adjusted_quotes.py'] == panel['builder_sha256']
            and [r['year'] for r in panel['years']] == [r['year'] for r in audit['years']] == years
            and summary['rows'] == audit['totals']['rows'] == sum(r['rows'] for r in panel['years'])
            and summary['sessions'] == audit['totals']['sessions'] and summary['missing_returns'] == audit['totals']['null_returns']
            and audit['reserved_partitions_opened'] == summary['reserved_partitions_opened'] == summary['reserved_returns_computed'] == 0
            and audit['reserved_strategy_test_state'] == 'SEALED' and panel['account_wealth_certified'] is False):
        raise ValueError('Inconsistent public adjustment receipts')
    for name, pinned in audit['code_sha256'].items():
        if sha256((index/'enhancement/scripts'/name).read_bytes()).hexdigest() != pinned:
            raise ValueError(f'Adjustment source changed: {name}')
    return summary


if __name__ == '__main__':
    print(json.dumps(verify(),ensure_ascii=False,indent=2))
