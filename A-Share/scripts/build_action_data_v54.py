"""Equivalent batching around the immutable dated-action state builder."""
import argparse
import numpy as np
import pandas as pd
import quant_research.corporate_action_evidence as evidence
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

ORIGINAL=evidence.corroborate_connections


def batched_connections(connections,primary,supplemental,tolerance,*,return_proof=False):
    # Exactly the original function's early-return domain, evaluated in arrays.
    previous=pd.to_datetime(connections.previous_date)
    valid=(previous.notna().to_numpy() & np.isfinite(connections.previous_close)
           & connections.previous_close.gt(0)
           & connections.reference_ratio.sub(1).abs().ge(1e-10)).to_numpy(bool)
    tolerance=np.broadcast_to(np.asarray(tolerance),len(connections))
    accepted=np.zeros(len(connections),dtype=bool)
    checked,proof=ORIGINAL(connections.loc[valid],primary,supplemental,tolerance[valid],return_proof=True)
    accepted[valid]=checked
    return (accepted,proof) if return_proof else accepted


def run(stage):
    import build_audited_data_v48 as build
    assert build.P.name=='a_share_audited_research_v54'
    if (build.P/'release.json').exists():
        raise RuntimeError('Frozen data cannot be rebuilt')
    evidence.corroborate_connections=batched_connections
    if stage in {'raw','all'}:
        build.raw_stage()
        import json
        path=build.P/'raw_manifest.json';m=json.loads(path.read_text())
        m['equivalent_batch_adapter_sha256']=digest(__file__);write_json(path,m)
        actions=pd.read_parquet(build.P/'evidence/primary_action_corrections.parquet')
        raw=pd.read_csv(build.P/'action_audit.csv')
        raw.trade_date=pd.to_datetime(raw.trade_date)
        check=actions[['security_id','effective_date']].rename(columns={'effective_date':'trade_date'}).merge(raw[['security_id','trade_date','adjustment_accepted','qfq_status']],on=['security_id','trade_date'],validate='one_to_one')
        assert len(check)==len(actions) and check.adjustment_accepted.all() and check.qfq_status.eq('linked').all()
    if stage in {'factors','all'}:
        build.factor_stage()
    if stage in {'labels','all'}:
        build.endpoint_stage()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['raw','factors','labels','all'],default='all')
    run(p.parse_args().stage)
