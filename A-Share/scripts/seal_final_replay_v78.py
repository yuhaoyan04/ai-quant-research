"""Seal the final fixed recipe, four new accounts and prior immutable audit graph."""
import argparse,json,shutil
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_release,verify_files,source_migrations
from final_replay_v78 import B,CONFIG


def read(p):return json.loads(Path(p).read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args();release=B/'delivery_release.json'
    if a.verify or release.exists():print(json.dumps(verify_release(ROOT,release,check_live=True)));return
    plan=read(B/'preregistration.json');require(sha256(CONFIG)==plan['protocol_sha256'],'Final protocol changed')
    for n in ['model_acceptance','prediction_acceptance','account_acceptance','analysis_acceptance']:require(read(B/f'{n}.json')['status']=='PASS','Incomplete final evaluation '+n)
    require(read(B/'account_acceptance.json')['dated_rules_applied'],'Final accounts lack mandatory dated rule correction')
    require(read(B/'account_acceptance.json')['snapshot']==read(B/'active_snapshot.json')['path'],'Final audit refers to different snapshot')
    require(sha256(ROOT/'config/execution_rules_v78.yaml')==read(B/'execution_rule_amendment.json')['rule_config_sha256'],'Dated rule amendment changed')
    require(read(B/'publication_evidence.json')['selected_strategy_unchanged'],'Strategy changed after evaluation')
    test=read(B/'test_acceptance.json');public=read(B/'public_test_acceptance.json');require(test['failures']==public['failures']==0 and test['passed']==public['passed'],'Tests incomplete')
    parent=ROOT/'data/processed/a_share_remaining_audit_v77/delivery_release.json';require(sha256(parent)==plan['parent_sha256']==read(B/'parent_integrity.json')['manifest_sha256'],'Parent77 changed')
    moves=source_migrations(ROOT);expected={moves.get((n,s),n):s for n,s in read(parent)['files'].items()};expected[str(parent.relative_to(ROOT))]=plan['parent_sha256']
    expected.update(plan['input_files']);expected.update(plan['models'])
    expected.update({n:s for n,s in public['source_files'].items() if n!='config/current_research.yaml'})
    require(sha256(ROOT/'config/current_research.yaml')==public['source_files']['config/current_research.yaml'],'Live settings changed after public test')
    expected.update(test['test_files']);expected[test['log_path']]=test['log_sha256'];expected[public['log_path']]=public['log_sha256']
    pub={}
    for n in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        archive=B/'publication'/n;archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.exists():shutil.copy2(ROOT/n,archive)
        require(sha256(ROOT/n)==sha256(archive),'Publication changed during seal');pub[n]=str(archive.relative_to(ROOT))
    for file in B.rglob('*'):
        if file.is_file() and not file.name.startswith('.') and file.name not in ['delivery_release.json','public_delivery_receipt.json']:expected[str(file.relative_to(ROOT))]=sha256(file)
    for f in (ROOT/'docs/figures/final_replay_v78').glob('*.png'):expected[str(f.relative_to(ROOT))]=sha256(f)
    capsule=read(B/'strategy_capsule.json');require(sha256(ROOT/capsule['strategy_config'])==capsule['strategy_sha256'],'Final strategy capsule changed')
    expected[capsule['strategy_config']]=capsule['strategy_sha256'];checked=verify_files(ROOT,expected)
    record=dict(status='SEALED_FINAL_FIXED_STRATEGY_HISTORICAL_REPLAY_WITH_ASSUMPTIONS',files=expected,publication=pub,verification=checked,
        primary_account='long_close5d',fixed_control='long_open5d',conditional_short_controls=2,accounts_recomputed=4,models_retrained=0,models_selected_after_test=False,hyperparameters_changed=False,
        first='2025-01-02',last='2026-11-25',sessions=459,historical_reserved_period_previously_observed=True,pristine_independent_validation=False,
        original_accounts_preserved=True,external_assumptions_certified=False,incremental_alpha_proved=False,production_approved=False,source_sha256=sha256(__file__))
    with release.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print('Final audited strategy and fixed replay sealed',checked,flush=True)


if __name__=='__main__':main()
