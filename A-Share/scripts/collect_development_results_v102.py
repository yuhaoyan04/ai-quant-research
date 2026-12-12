"""Collect current V100 cases plus explicit numerical successors in one family."""
import argparse
from pathlib import Path
import collect_development_results_v98 as collector
from quant_research.ingest import ROOT


def main(output):
    original=collector._source_roots
    def sources():
        return original()+[('dated_costs_v100_development', ROOT/'data/processed/a_share_dated_cost_repair_v102/development/physical/accounts')]
    collector._source_roots=sources
    try:return collector.main(output)
    finally:collector._source_roots=original


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=main(a.output);print({k:r[k] for k in ['accounts_collected','incomplete_attempts','errors']},flush=True)
