"""Mandatory rule-corrected replay; retain initial old-rule reproduction."""
import json,multiprocessing,shutil
from concurrent.futures import ProcessPoolExecutor
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from final_replay_v78 import B,CONFIG,freeze,save,prepare_snapshot,one


def main():
    plan=freeze();require(not (B/'delivery_release.json').exists(),'Final delivery sealed')
    previous=prepare_snapshot();dest=B/'snapshot_dated_rules';(dest/'inputs').mkdir(parents=True,exist_ok=True)
    material=json.loads((previous/'snapshot.json').read_text());material['implementation_sha256'].update({name:sha256(ROOT/name) for name in ['config/execution_rules_v78.yaml','src/quant_research/dated_price_band_v78.py','scripts/replay_dated_rules_v78.py']})
    amendment=dict(reason='Apply actual2026-07-06 main-board ST band10percent; old5percent only reproduction reference',strategy_and_models_unchanged=True,effective='2026-07-06',rule_config_sha256=sha256(ROOT/'config/execution_rules_v78.yaml'),initial_preregistration_sha256=sha256(B/'preregistration.json'),performance_selection=False)
    path=B/'execution_rule_amendment.json'
    if path.exists():require(json.loads(path.read_text())==amendment,'Dated rule amendment changed')
    else:save(path,amendment)
    material['execution_rule_amendment_sha256']=sha256(path)
    for name,h in material['registry_files'].items():
        p=dest/'inputs'/name
        if not p.exists():shutil.copy2(previous/'inputs'/name,p)
        require(sha256(p)==h,'Dated-rule registry differs')
    if (dest/'snapshot.json').exists():require(json.loads((dest/'snapshot.json').read_text())==material,'Dated replay source snapshot changed')
    else:save(dest/'snapshot.json',material)
    import replay_final_holdout_v66 as binding
    binding.CONFIG=CONFIG;binding.setup(dest)
    import replay_final_holdout_engine_v66 as engine
    import run_close1d_research_replay as bars
    from quant_research.dated_price_band_v78 import band
    bars.band=band;engine.band=band
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:result=list(pool.map(one,plan['specs']))
    save(B/'dated_replay_status.json',dict(accounts=4,results=result,no_retuning=True,legal_rule_selected_before_results=True))
    require(all(r['status']=='REPLAY_COMPLETE' for r in result),'Dated-rule account failed; retain all failures')
    save(B/'active_snapshot.json',dict(path=str(dest.relative_to(ROOT)),reason='Mandatory effective-date rule; no strategy changes'))


if __name__=='__main__':main()
