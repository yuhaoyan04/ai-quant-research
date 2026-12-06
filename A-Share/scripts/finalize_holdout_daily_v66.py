"""Correct a working summary counter; retain every immutable numeric parent."""
import json
from pathlib import Path
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
P=ROOT/'data/processed/a_share_final_holdout_v66/daily'


def main():
    original=json.loads((P/'manifest.json').read_text())
    for name,sha in original['files'].items():assert digest(P/name)==sha
    audit=pd.read_parquet(P/'action_audit.parquet');actual=int(audit.qfq_status.eq('unconfirmed_action_break').sum())
    out=dict(original,new_unconfirmed_links=actual,original_builder_sha256=original['source_sha256'],
        source_sha256=digest(__file__),numeric_parent_manifest_sha256=digest(P/'manifest.json'),
        metadata_revision=dict(field='new_unconfirmed_links',original=original['new_unconfirmed_links'],corrected=actual,
            reason='Summary mask used an old index after resetting the frame; row-level prices, factors and flags were correct and are unchanged.'))
    freeze_plan(P/'final_manifest.json',out);print('Daily summary independently finalized',actual,flush=True)


if __name__=='__main__':main()
