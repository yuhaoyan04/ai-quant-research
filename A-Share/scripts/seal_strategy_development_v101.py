"""Seal audited development evidence without changing its economic verdict."""
import base64
import json
import re
import shutil
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,source_migrations,verify_files
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_strategy_development_v101'
P=ROOT/'data/processed/a_share_final_evaluation_v88'
VERSIONS=['a_share_development_v89','a_share_development_v90','a_share_conditional_domain_v91',
    'a_share_conditional_ridge_v92','a_share_conditional_rules_v93','a_share_conditional_rules_v94',
    'a_share_soft_selection_v95','a_share_capacity_universe_v96','a_share_price_only_v97',
    'a_share_ranking_loss_v98','a_share_dated_costs_v100','a_share_dated_cost_repair_v102']


def main():
    require(not (B/'delivery_release.json').exists(),'Already sealed')
    for name in ['analysis','provenance','publication','public_export']:
        require(json.loads((B/(name+'_acceptance.json')).read_text())['status']=='PASS','Missing '+name)
    require(json.loads((B/'model_audit/acceptance.json').read_text())['status']=='PASS','Model audit incomplete')
    require(json.loads((B/'dated_objective_audit/acceptance.json').read_text())['status']=='PASS','Dated-cost objective audit incomplete')
    require(json.loads((B/'retained_attempts_acceptance.json').read_text())['active_unresolved_attempts']==0,'Unresolved attempts')
    for name in ['a_share_conditional_domain_v91','a_share_conditional_ridge_v92','a_share_conditional_rules_v94','a_share_soft_selection_v95','a_share_price_only_v97']:
        for stage in ['research','development']:
            path=ROOT/'data/processed'/name/stage/'accounts_acceptance.json'
            require(json.loads(path.read_text())['status']=='PASS','Incomplete matrix '+str(path))
    for stage in ['research','development']:
        require(json.loads((ROOT/'data/processed/a_share_ranking_loss_v98'/stage/'accounts_acceptance.json').read_text())['status']=='PASS','Incomplete ranking replay')
    require(json.loads((ROOT/'data/processed/a_share_dated_cost_repair_v102/repair_acceptance.json').read_text())['status']=='PASS','Cost numerical repair incomplete')
    original_parent_hash='66b3b0f0823062250bc7dcc03c667dd15d306a2d4982b2733d7470c576156e39'
    require(sha256(P/'delivery_release.json')==original_parent_hash,'Original fixed outcome changed')
    parent=json.loads((P/'delivery_release.json').read_text());moves=source_migrations(ROOT)
    files={moves.get((n,h),n):h for n,h in parent['files'].items() if n not in parent['publication']}
    original=dict(files)
    def add(path,expected=None):
        name=str(path.relative_to(ROOT));h=sha256(path) if expected is None else expected
        target=moves.get((name,h),name)
        if target in files:require(files[target]==h,'Contract collision '+target)
        else:files[target]=h
    add(P/'delivery_release.json',original_parent_hash)
    code=json.loads((B/'public_code_source_checksums.json').read_text())['files']
    for name,h in code.items():add(ROOT/name,h)
    collected=json.loads((B/'collection/collection.json').read_text())
    require(not collected['errors'],'Collection errors')
    for name,h in collected['source_file_hashes'].items():add(ROOT/name,h)
    # Include only data/results belonging to this explicit development branch.
    for name in VERSIONS:
        root=ROOT/'data/processed'/name
        for path in root.rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ['.pyc','.tmp','.lock','.pid']:
                add(path)
    render=json.loads((B/'render_validation.json').read_text())
    require(render['katex_errors']==0 and render['all_figures_embedded'],'Invalid report rendering')
    require(render['source_sha256']==sha256(ROOT/'PROJECT.md'),'Report changed after rendering')
    html=(ROOT/'docs/PROJECT.html').read_text()
    for name in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',(ROOT/'PROJECT.md').read_text()):
        path=ROOT/name
        require('data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode() in html,'Figure differs from HTML')
        add(path)
        svg=path.with_suffix('.svg')
        if svg.is_file():add(svg)
    aliases={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=B/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest);aliases[name]=str(dest.relative_to(ROOT));add(ROOT/name)
    logs=B/'logs';logs.mkdir(exist_ok=True)
    for path in (ROOT/'run_logs').glob('v*.log'):
        match=re.match(r'v(\d+)_',path.name)
        if match and int(match[1])>=89:shutil.copyfile(path,logs/path.name)
    tests=(B/'tests.log').read_text();m=re.search(r'(\d+) passed',tests)
    require(m and int(m[1])>=1112 and 'FAILED' not in tests,'Local tests incomplete')
    for path in B.rglob('*'):
        if path.is_file() and path.name!='delivery_release.json' and '__pycache__' not in path.parts and path.suffix not in ['.pyc','.tmp','.lock','.pid']:
            add(path)
    for n,h in original.items():require(files[n]==h,'Parent contract replaced')
    checked=verify_files(ROOT,files)
    decision=json.loads((B/'decision.json').read_text())
    save(B/'delivery_release.json',dict(status='AUDITED_OBSERVED_PERIOD_DEVELOPMENT',economic_status=decision['status'],
        development_goal_reached=decision['development_goal_reached'],strategy_promoted=decision['promotion_passed'],
        production_approved=False,pristine_independent_validation=False,post2025_label_fitting=False,
        files=files,publication=aliases,parent_sha256=original_parent_hash,verification=checked,tests=int(m[1]),
        outcomes_used_for_development_selection=True,original_fixed_evaluation_preserved=True))
    print('Sealed',checked,'goal',decision['development_goal_reached'],flush=True)


if __name__=='__main__':main()
