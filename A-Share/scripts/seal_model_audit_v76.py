"""Seal verified training arithmetic; never promote a strategy from its returns."""
import argparse,json,re,shutil
from pathlib import Path
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_release,verify_files,source_migrations

BASE=ROOT/'data/processed/a_share_model_integrity_v76'
P=ROOT/'data/processed/a_share_end_to_end_v60'


def read(path):return json.loads(Path(path).read_text())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');a=parser.parse_args();release=BASE/'delivery_release.json'
    if a.verify or release.exists():print(json.dumps(verify_release(ROOT,release,check_live=True)));return
    result=read(BASE/'fit_acceptance.json');require(result['status']=='PASS' and result['fits_checked']==958 and result['failed']==0,'Model audit incomplete')
    signal=read(BASE/'signal_acceptance.json');require(signal['status']=='PASS' and signal['fold_label_pairs']==10,'Signal mapping not verified')
    require(read(BASE/'review_findings.json')['status']=='ARITHMETIC_PASS_WITH_MODEL_LIMITATIONS','Limitations not recorded')
    require(result['forest_bootstrap_trees_replayed']==72 and result['all_forest_trees_structure_checked']==3072,'Forest inspection incomplete')
    tests=read(BASE/'test_acceptance.json');require(tests['failures']==0,'Tests failed')
    public=read(BASE/'public_test_acceptance.json');require(public['failures']==0 and public['passed']==tests['passed'],'Fresh public tests incomplete')
    pub=read(BASE/'publication_evidence.json');require(pub['strategy_unchanged'] and pub['portfolio_and_results_unchanged'],'Selected strategy changed')
    plan=read(BASE/'audit_plan.json');require(plan['source_sha256']==sha256(ROOT/'scripts/audit_training_v76.py') and plan['helper_sha256']==sha256(ROOT/'src/quant_research/model_audit_v76.py'),'Audit code changed since registration')
    moves=source_migrations(ROOT);parent=ROOT/'data/processed/a_share_data_integrity_v75/delivery_release.json'
    require(sha256(parent)==plan['parent_sha256'],'Data75 parent changed')
    verified=read(BASE/'parent_integrity.json');require(verified['manifest_sha256']==plan['parent_sha256'],'Parent verification refers to different release')
    expected={moves.get((name,sha),name):sha for name,sha in read(parent)['files'].items()}
    expected[str(parent.relative_to(ROOT))]=plan['parent_sha256']
    # Original model digests are anchored in the previously sealed account graph.
    ancestor=ROOT/'data/processed/a_share_account_risk_v74/delivery_release.json'
    require(sha256(ancestor)==expected[str(ancestor.relative_to(ROOT))],'Historical training anchor changed')
    oldpath='data/processed/a_share_entitlements_v60/fit_acceptance.csv'
    require(sha256(ROOT/oldpath)==read(ancestor)['files'][oldpath]==plan['old_acceptance_sha256'],'Unanchored old model acceptance')
    expected[oldpath]=plan['old_acceptance_sha256'];expected.update(plan['input_files']);expected.update(plan['fit_receipts'])
    expected.update(read(BASE/'signal_plan.json')['audited_sources']);expected.update(signal['references'])
    for file in (BASE/'fits').glob('*.json'):
        if file.name.endswith('.failure.json'):continue
        r=read(file);require(r['status']=='PASS','Unaccepted model receipt')
        expected[r['model_path']]=r['model_sha256'];expected[r['prediction_path']]=r['prediction_sha256']
    for x in ['raw','rank','z']:
        for y in ['close5d','open5d']:
            r=read(BASE/f'statistics/{x}_{y}.json');require(r['status']=='PASS','Statistics failed')
            require(sha256(BASE/f'statistics/{x}_{y}.npz')==r['independent_statistics_sha256'],'Independent statistic changed')
    expected.update(tests['test_files']);expected[tests['log_path']]=tests['log_sha256']
    require(sha256(ROOT/'config/current_research.yaml')==public['source_files']['config/current_research.yaml'],'Active config changed after public tests')
    # Current pointers are archived below; future versions may advance them.
    expected.update({n:s for n,s in public['source_files'].items() if n!='config/current_research.yaml'})
    expected[public['log_path']]=public['log_sha256']
    for name in ['plan.json','statistics_release.json','inputs/manifest.json']:
        expected[str((P/name).relative_to(ROOT))]=sha256(P/name)
    publication={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=BASE/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        require(sha256(ROOT/name)==sha256(dest),'Publication changed during seal')
        publication[name]=str(dest.relative_to(ROOT))
    for file in BASE.rglob('*'):
        if file.is_file() and not file.name.startswith('.') and file.name not in ['delivery_release.json','public_delivery_receipt.json']:
            expected[str(file.relative_to(ROOT))]=sha256(file)
    for pattern in ['scripts/*v76.py','scripts/*v76.js','src/quant_research/*v76.py','tests/*v76.py','config/*v76.yaml',
        'scripts/run_current_research.py','src/quant_research/strict_integrity.py','scripts/legacy/v75/*.py']:
        for file in ROOT.glob(pattern):expected[str(file.relative_to(ROOT))]=sha256(file)
    checked=verify_files(ROOT,expected)
    record=dict(status='SEALED_SAVED_FIT_AND_TRAINING_ARITHMETIC_NOT_ALPHA_CERTIFICATION',files=expected,publication=publication,
        verification=checked,fits_checked=958,independent_daily_statistics=6,forest_trees_checked=3072,bootstrap_trees_replayed=72,
        full_retraining_performed=False,full_prediction_numerical_replay=False,forest_date_equal='sampling_in_expectation',
        new_fits=0,new_backtests=0,new_holdout_evaluations=0,market_data_changed=False,strategy_settings_changed=False,historical_performance_changed=False,
        production_approved=False,incremental_alpha_proved=False,source_sha256=sha256(__file__))
    with release.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
    print('Training arithmetic sealed:',checked,flush=True)


if __name__=='__main__':main()
