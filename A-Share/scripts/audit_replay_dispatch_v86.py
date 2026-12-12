"""Prove that the audited rerun changes only the post-replay auditor dispatch."""
import json
import pandas as pd
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from research_residual_amplitude_v86 import B,ROOT,save


def main():
    old=B/'engineering_attempts/legacy_audit_dispatch'
    before=json.loads((old/'plan.json').read_text());after=json.loads((B/'plan.json').read_text())
    source='scripts/research_residual_amplitude_v86.py'
    original=old/'registered_sources'/source
    require(sha256(original)==before['implementation_and_forecast_files'][source],'Original source not preserved')
    require(original.read_text().replace('from audit_signal_mapping_v85 import audit_case',
        'from audit_residual_amplitude_v86 import audit_case')==(ROOT/source).read_text(),'Rerun changed more than audit dispatch')
    before['implementation_and_forecast_files'].pop(source);after['implementation_and_forecast_files'].pop(source)
    require(before==after,'Registered experiment changed during dispatch repair')
    freeze_plan(B/'engineering_audit_plan.json',dict(source_sha256=sha256(__file__),
        original_plan_sha256=sha256(old/'plan.json'),current_plan_sha256=sha256(B/'plan.json'),
        scope='All90 original and rerun NAVs, pre-fill candidates and signal diagnostics; exact stored values.',holdout_accessed=False))
    for s in after['specs']:
        a=old/'physical/accounts'/s['id'];b=B/'physical/accounts'/s['id']
        for name in ['nav.parquet','decision_candidates.parquet','signal_diagnostics.parquet']:
            pd.testing.assert_frame_equal(pd.read_parquet(a/name),pd.read_parquet(b/name),check_exact=True)
    save(B/'engineering_acceptance.json',dict(status='PASS',checked=len(after['specs']),
        audit_dispatch_only=True,maximum_nav_difference=0,source_sha256=sha256(__file__),holdout_accessed=False))
    print('Exact engineering replay accepted',len(after['specs']),flush=True)


if __name__=='__main__':main()
