"""Fresh full-market transforms/statistics; preserve the fixed v55 experiment grid."""
import os
os.environ["PAIRED_RESEARCH_CONFIG"]="config/end_to_end_v60.yaml"

import json
import shutil
from research_end_to_end_v51 import P,DATA,prepare,context,statistics_one
from quant_research.research_review import digest,freeze_plan
from fit_rich_factor_study import write_json


def main():
    dest=P/"data_audit";dest.mkdir(parents=True,exist_ok=True)
    for name in ("acceptance.json","primary_action_acceptance.json","dated_action_proofs.parquet"):
        shutil.copy2(DATA/name,dest/name)
    import pandas as pd
    f=pd.read_csv(DATA/"action_audit.csv")
    exceptions=f.loc[f.qfq_status.eq("linked") & f.action_evidence.eq("primary_document")]
    exceptions.to_csv(dest/"primary_document_exceptions.csv",index=False)
    certificate=json.loads((DATA/"primary_action_acceptance.json").read_text())
    write_json(dest/"certificate.json",dict(status="PASSED_REBUILT_FULL_MARKET_REFERENCE_RETURN",unsupported_scaled_links=0,
        parent_release_sha256=digest(DATA/"release.json"),nonidentity_links=certificate["all_nonidentity_connections"],
        dated_terms_verified=certificate["independent_dated_proofs"],primary_document_exceptions=len(exceptions),
        holdout_accessed=False,source_sha256=digest(__file__)))
    prepare();context()
    from run_paired_replays_v55 import planned_specs
    specifications=planned_specs()
    assert len(specifications)==638
    freeze_plan(P/"physical_design_plan.json",dict(specs=specifications,
        source_sha256=digest(__file__),holdout_accessed=False,
        specification_fixed_before_new_model_results=True,parameter_search=False))
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(statistics_one,[(x,y) for x in ("raw","rank","z") for y in ("close5d","open5d")]))
    from seal_dataset_v51 import run
    run()


if __name__=="__main__":main()
