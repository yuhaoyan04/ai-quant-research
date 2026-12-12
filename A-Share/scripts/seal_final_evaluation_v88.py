"""Seal the fixed final outcome, including a failed economic acceptance gate."""
import base64,json,re,shutil
from pathlib import Path
import pandas as pd,yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,source_migrations,verify_files
from quant_research.release_contracts_v82 import merge_contract_files,add_uncontracted
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_final_evaluation_v88'
P=ROOT/'data/processed/a_share_research_v87'


def main():
    require(not (B/'delivery_release.json').exists(),'Final evaluation already sealed')
    for stage in ['fit','preparation','accounts','prediction_audit','analysis','publication','public_export']:
        require(json.loads((B/f'{stage}_acceptance.json').read_text())['status']=='PASS','Missing '+stage)
    cfg=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text());preregistered=json.loads((B/'preregistration.json').read_text())
    require(sha256(P/'delivery_release.json')==cfg['parent_sha256']==preregistered['parent_sha256'],'Parent strategy changed')
    require(sha256(ROOT/'config/final_evaluation_v88.yaml')==preregistered['authorization_config_sha256'],'Final protocol was changed after preregistration')
    require(cfg['economic_acceptance']==preregistered['economic_acceptance'],'Acceptance thresholds changed')
    parent=json.loads((P/'delivery_release.json').read_text());moves=source_migrations(ROOT);aliases=parent['publication']
    files={moves.get((n,h),n):h for n,h in parent['files'].items() if n not in aliases};original=files.copy()
    merge_contract_files(files,'',json.loads((B/'fit_plan.json').read_text())['inputs'])
    preparation=json.loads((B/'preparation_plan.json').read_text())
    require(preparation['source_sha256']==sha256(ROOT/'scripts/prepare_final_evaluation_v88.py'),'Preparation implementation changed')
    merge_contract_files(files,'',preparation['files']);merge_contract_files(files,'',preparation['implementation'])
    execution=json.loads((B/'execution_plan.json').read_text());require(len(execution['specs'])==2,'Unexpected final accounts')
    merge_contract_files(files,'',execution['implementation'])
    authorized_audit=json.loads((B/'authorized_audit_plan.json').read_text())
    require(authorized_audit['date_guard_adaptation_only'] and not authorized_audit['simulation_repeated'],'Undeclared replay change')
    merge_contract_files(files,'',authorized_audit['implementation'])
    snapshot=json.loads((B/'physical/snapshot.json').read_text());merge_contract_files(files,'',snapshot['inputs']);merge_contract_files(files,'',snapshot['implementation'])
    accepted=json.loads((B/'accounts_acceptance.json').read_text())
    require(accepted['checked']==2 and {r['label'] for r in accepted['rows']}=={'close5d','open5d'},'Incomplete final account inventory')
    for r in accepted['rows']:
        folder=B/'physical/accounts'/r['id'];require(sha256(folder/'receipt.json')==r['receipt_sha256'],'Audited result changed')
        receipt=json.loads((folder/'receipt.json').read_text());require(receipt['snapshot_sha256']==sha256(B/'physical/snapshot.json'),'Account snapshot changed')
        merge_contract_files(files,str(folder.relative_to(ROOT)),dict(receipt['files'],**{'receipt.json':r['receipt_sha256']}))
    fit=json.loads((B/'fit_acceptance.json').read_text());require(fit['models_fitted']==2 and not fit['holdout_labels_used'],'Unauthorized fitting')
    require(fit['source_sha256']==sha256(ROOT/'scripts/fit_final_evaluation_v88.py'),'Fit source changed')
    for r in fit['models']:
        require(pd.Timestamp(r['last_label_known'])<pd.Timestamp('2025-01-01') and r['parameters']==cfg['model_parameters'],'Invalid final fit cutoff or parameters')
        folder=B/'fits'/r['label'];merge_contract_files(files,str(folder.relative_to(ROOT)),r['files'])
    pred=json.loads((B/'prediction_audit_acceptance.json').read_text());require(len(pred['rows'])==2 and all(r['maximum_error']==0 for r in pred['rows']),'Prediction replay failed')
    for receipt,source in [('analysis_plan.json','analyze_final_evaluation_v88.py')]:
        require(json.loads((B/receipt).read_text())['source_sha256']==sha256(ROOT/'scripts'/source),'Analysis source changed')
    public=json.loads((B/'public_export_acceptance.json').read_text());require(public['tests_passed']>=1083 and public['data_absent'] and public['models_absent'],'Public export failed')
    text=(B/'tests.log').read_text();match=re.search(r'(\d+) passed',text);require(match and int(match[1])>=1083 and 'FAILED' not in text,'Local tests incomplete')
    merge_contract_files(files,'',json.loads((B/'public_code_source_checksums.json').read_text())['files'])
    render=json.loads((B/'render_validation.json').read_text());require(render['katex_errors']==0 and render['all_figures_embedded'],'Invalid final report rendering')
    require(public['report_sha256']==sha256(ROOT/'PROJECT.md')==render['source_sha256'],'Report changed after tests')
    merge_contract_files(files,'',{'PROJECT.md':public['report_sha256'],'docs/PROJECT.html':render['html_sha256']})
    html=(ROOT/'docs/PROJECT.html').read_text()
    for name in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',(ROOT/'PROJECT.md').read_text()):
        path=ROOT/name;require('data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode() in html,'Standalone figure differs from sealed report')
        add_uncontracted(files,name,lambda:sha256(path))
    files[str((P/'delivery_release.json').relative_to(ROOT))]=cfg['parent_sha256']
    aliases={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=B/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest);aliases[name]=str(dest.relative_to(ROOT))
    (B/'logs').mkdir(exist_ok=True)
    for path in (ROOT/'run_logs').glob('v88_*.log'):shutil.copyfile(path,B/'logs'/path.name)
    for path in B.rglob('*'):
        if path.is_file() and path.name!='delivery_release.json' and not path.name.startswith('.') and '__pycache__' not in path.parts:
            add_uncontracted(files,str(path.relative_to(ROOT)),lambda:sha256(path))
    for name,h in original.items():require(files[name]==h,'Original research contract overwritten')
    checked=verify_files(ROOT,files);decision=json.loads((B/'decision.json').read_text())
    save(B/'delivery_release.json',dict(status='FINAL_FIXED_EVALUATION_AUDITED',economic_gate_passed=decision['economic_gate_passed'],
        economic_status=decision['final_status'],strategy_frozen=True,project_research_complete=True,production_approved=False,
        files=files,publication=aliases,verification=checked,parent_sha256=cfg['parent_sha256'],
        primary_label='close5d',secondary_label='open5d',primary_accounts=2,new_model_fits=2,tests=int(match[1]),
        outcome_driven_recipe_changes=False,holdout_accessed=True,pristine_independent_validation=False,
        authorization_sha256=sha256(ROOT/'config/final_evaluation_v88.yaml'),preregistration_sha256=sha256(B/'preregistration.json')))
    print('Final project sealed',checked,'economic pass',decision['economic_gate_passed'],flush=True)


if __name__=='__main__':main()
