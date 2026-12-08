"""Seal a data-only proof: no new model fit, strategy replay or performance result."""
import argparse,json,re,shutil,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_release,verify_files,source_migrations

BASE=ROOT/'data/processed/a_share_data_integrity_v75'
DATA=ROOT/'data/processed/a_share_audited_research_v60'
MATRIX=ROOT/'data/processed/a_share_end_to_end_v60/inputs'
RAW=ROOT/'data/processed/a_share_research_20060104_20261125_v1/five_minute'


def read(path):return json.loads(Path(path).read_text())


def compact_checkpoints(path,parts):
    path=Path(path)
    if not path.exists():return
    files=list(path.iterdir());allowed=set(map(str,parts))
    require(all(p.suffix=='.json' and p.stem in allowed for p in files),'Unexpected file in regenerable checkpoint directory')
    with ThreadPoolExecutor(max_workers=32) as pool:list(pool.map(lambda p:p.unlink(),files))
    path.rmdir()


def evidence_files(base):
    # A resumable cache is not acceptance evidence. Never traverse or hash it.
    for folder,dirs,files in os.walk(base):
        dirs[:]=[d for d in dirs if d!='minute_parts']
        for name in files:yield Path(folder)/name


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    release=BASE/'delivery_release.json'
    if args.verify or release.exists():
        print(json.dumps(verify_release(ROOT,release,check_live=True)));return
    daily=read(BASE/'daily_matrix_acceptance.json');history=read(BASE/'history_acceptance.json')
    conventions=read(BASE/'raw_source_conventions.json')
    require(conventions['status']=='PASS' and conventions['all_prices_unadjusted_flag3'] and conventions['all_keys_canonical'],'Source price/identity conventions incomplete')
    require(conventions['source_sha256']==sha256(ROOT/'scripts/audit_source_conventions_v75.py'),'Source convention auditor changed')
    minute=read(BASE/'minute_acceptance.json');active=read(BASE/'active_minute_unit_acceptance.json');contracts=read(BASE/'contract_acceptance.json')
    require(daily['status']==history['status']==active['status']=='PASS','Data arithmetic gates incomplete')
    require(daily['daily_rows']==12448093 and daily['model_rows']==11448840,'Unexpected data inventory')
    require(daily['factors_independently_recalculated']==61 and daily['labels_independently_recalculated']==6,'Formula coverage incomplete')
    require(daily['source_sha256']==sha256(ROOT/'scripts/audit_data_foundation_v75.py'),'Daily auditor changed')
    require(minute['source_sha256']==sha256(ROOT/'scripts/audit_minute_sources_v75.py'),'Minute auditor changed')
    require(daily['helper_sha256']==minute['helper_sha256']==sha256(ROOT/'src/quant_research/data_audit_v75.py'),'Numerical contract changed')
    require(active['source_sha256']==sha256(ROOT/'scripts/audit_active_minute_units_v75.py'),'Active unit auditor changed')
    require(contracts['source_sha256']==sha256(ROOT/'scripts/audit_data_contracts_v75.py'),'Contract auditor changed')
    require(contracts['strict_minute_reader_sha256']==sha256(ROOT/'src/quant_research/strict_minute_view.py'),'Reader changed after audit')
    require(contracts['optimized_mode_missing_artifact_rejected'] and contracts['reserved_minute_request_rejected'] and contracts['synthetic_corrupt_label_rejected'],'Negative controls incomplete')
    require(daily['holdout_rows_decoded']==minute['holdout_rows_decoded']==active['holdout_rows_decoded']==contracts['holdout_rows_decoded']==0,'Audit crossed reserved-data boundary')
    test=read(BASE/'test_acceptance.json');require(test['passed']>=924 and test['failures']==0,'Regression suite incomplete')
    publication=read(BASE/'publication_evidence.json');render=read(BASE/'render_validation.json')
    require(publication['historical_result_section_unchanged'] and publication['strategy_selection_unchanged'],'Audit changed the strategy/result')
    require(render['source_sha256']==publication['report_sha256']==sha256(ROOT/'PROJECT.md'),'Report/render drift')
    require(render['html_sha256']==sha256(ROOT/'docs/PROJECT.html') and render['katex_errors']==0,'HTML/formula drift')
    # Flatten the active DATA dependency graph only. Old model/account artifacts
    # stay in their separate release, and are not falsely certified by this audit.
    expected={};moves=source_migrations(ROOT)
    for name,sha in read(DATA/'release.json')['files'].items():expected[moves.get((name,sha),name)]=sha
    expected[str((DATA/'release.json').relative_to(ROOT))]=sha256(DATA/'release.json')
    manifest=read(MATRIX/'manifest.json')
    for name,sha in manifest['files'].items():expected[str((MATRIX/name).relative_to(ROOT))]=sha
    expected[str((MATRIX/'keys.parquet').relative_to(ROOT))]=manifest['keys_sha256']
    expected[str((MATRIX/'manifest.json').relative_to(ROOT))]=sha256(MATRIX/'manifest.json')
    expected.update(contracts['reader_dependencies'])
    raw=read(RAW/'manifest.json')
    for row in raw['bar_partitions'].values():expected[str((RAW/row['path']).relative_to(ROOT))]=row['sha256']
    require(sha256(RAW/'manifest.json')==minute['parent_manifest_sha256'],'Minute source manifest changed')
    require(sha256(RAW/'security_days.parquet')==minute['active_index_sha256'],'Minute selection changed')
    for row in yaml.safe_load((ROOT/'config/source_migrations_v75.yaml').read_text())['migrations']:
        expected[row['archive']]=row['legacy_sha256']
    for name in ['data/a_share_full/calendar.parquet','data/a_share_full/benchmark_indices.parquet',
                 'data/a_share_full/instrument_coverage.parquet','data/a_share_full/delisting_notices_research_v2/listing_notices.csv',
                 'data/processed/a_share_account_risk_v74/delivery_release.json']:
        expected[name]=sha256(ROOT/name)
    # Preserve every per-part statistic in one compact typed table, then remove
    # only regenerable audit checkpoints, never original minute market files.
    inventory=pd.read_parquet(BASE/'minute_source_inventory.parquet')
    require(len(inventory)==32210 and not inventory.part.duplicated().any(),'Incomplete compact minute receipt table')
    require(inventory.rows.sum()==644029909 and inventory.source_sha256.eq(sha256(ROOT/'scripts/audit_minute_sources_v75.py')).all(),'Minute receipt lineage changed')
    require(inventory.helper_sha256.eq(sha256(ROOT/'src/quant_research/data_audit_v75.py')).all(),'Minute receipt helper changed')
    require(set(inventory.part.astype(str))==set(raw['bar_partitions']),'Minute receipt/source key set differs')
    declared={key:item['sha256'] for key,item in raw['bar_partitions'].items()}
    require(inventory.parent_sha256.eq(inventory.part.astype(str).map(declared)).all(),'Minute receipt/source checksums differ')
    checkpoint=BASE/'minute_parts'
    print('Compact receipt inventory is authoritative; optional checkpoint cleanup does not gate acceptance',flush=True)
    (BASE/'checkpoint_compaction.json').write_text(json.dumps(dict(records=32210,artifact='minute_source_inventory.parquet',sha256=sha256(BASE/'minute_source_inventory.parquet'),raw_market_files_deleted=0,checkpoint_cache_is_authoritative=False,cleanup_required_for_acceptance=False),indent=2)+'\n')
    expected.update(test['test_files']);expected[test['log_path']]=test['log_sha256']
    pub={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=BASE/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(ROOT/name,dest)
        require(sha256(ROOT/name)==sha256(dest),'Publication changed during sealing: '+name);pub[name]=str(dest.relative_to(ROOT))
    for file in evidence_files(BASE):
        if file.is_file() and not file.name.startswith('.') and file.name not in ['delivery_release.json','public_delivery_receipt.json']:
            expected[str(file.relative_to(ROOT))]=sha256(file)
    for pattern in ['scripts/*v75.py','scripts/*v75.js','config/*v75.yaml','src/quant_research/*v75.py','tests/*v75.py',
        'src/quant_research/strict_integrity.py','src/quant_research/strict_minute_view.py','tests/test_strict_integrity.py','tests/test_strict_minute_view.py',
        'scripts/run_current_research.py','scripts/seal_account_risk_v74.py']:
        for file in ROOT.glob(pattern):expected[str(file.relative_to(ROOT))]=sha256(file)
    for name in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',(ROOT/'PROJECT.md').read_text()):expected[name]=sha256(ROOT/name)
    print('Verifying data-only dependency graph',len(expected),'files',flush=True)
    checked=verify_files(ROOT,expected)
    record=dict(status='SEALED_DATA_ARITHMETIC_AND_TRUSTWORTHY_RESEARCH_LOOP_WITH_ASSUMPTIONS',files=expected,publication=pub,
        verification=checked,scope='Active data, preprocessing, provenance and failure detection; not alpha, model performance or deployment',
        daily_rows=12448093,model_rows=11448840,raw_minute_rows=644029909,new_fits=0,new_backtests=0,new_holdout_evaluations=0,
        market_data_changed=False,strategy_settings_changed=False,historical_performance_changed=False,production_approved=False,
        financial_pit='ASSUMPTION_vendor_availability',unknown_actions='OPEN_but_explicit_segment_breaks',
        source_sha256=sha256(__file__))
    with release.open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
    print('Data-only release sealed:',checked,'; no new model or strategy evaluation.',flush=True)


if __name__=='__main__':main()
