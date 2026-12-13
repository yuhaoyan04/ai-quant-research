"""Read-only verification of the costed comparison and inherited data release."""
import argparse
import json

from quant_research.ingest import ROOT
from quant_research.strict_integrity import require, sha256, verify_files, verify_release


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--publication-only', action='store_true')
    args = p.parse_args()
    path = ROOT / 'data/processed/a_share_costed_groups_v111/delivery_release.json'
    release = json.loads(path.read_text())
    parent = ROOT / 'data/processed/a_share_reader_report_v106/delivery_release.json'
    require(sha256(parent) == release['parent_sha256'], 'Parent release changed')
    require(release['main_strategy_unchanged'] and not release['strategy_promoted']
            and release['new_comparison_accounts'] == 22, 'Comparison scope changed')
    if args.publication_only:
        result = verify_files(ROOT, release['delta_files'])
        result.update(scope='comparison_and_publication_delta_only', parent_graph_rehashed=False)
        for live, archive in release['publication'].items():
            require(sha256(ROOT / live) == sha256(ROOT / archive), 'Publication changed: ' + live)
    else:
        result = verify_release(ROOT, path, check_live=True)
    print(json.dumps(dict(status='PASS', **result), ensure_ascii=False))


if __name__ == '__main__':
    main()
