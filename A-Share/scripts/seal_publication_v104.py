"""Incremental publication-only correction on a fully verified immutable parent."""
import json
import shutil
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,source_migrations,verify_files
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_publication_v104'
P=ROOT/'data/processed/a_share_strategy_development_v101'


def main():
    require(not (B/'delivery_release.json').exists(),'Correction already sealed')
    parent_path=P/'delivery_release.json';parent_hash=sha256(parent_path)
    proof=json.loads((ROOT/'run_logs/v101_optimized_verify.log').read_text())
    parent=json.loads(parent_path.read_text())
    require(proof['manifest_sha256']==parent_hash and proof['assertions_required'] is False,'Missing full optimized parent verification')
    require(proof['files_verified']==len(parent['files'])-len(parent['publication']),'Incomplete parent proof')
    for name in ['publication_acceptance.json','public_export_acceptance.json','volatility_input_acceptance.json']:
        require(json.loads((B/name).read_text())['status']=='PASS','Missing '+name)
    publication=json.loads((B/'publication_acceptance.json').read_text())
    require(publication['parent_sha256']==parent_hash,'Publication parent changed')
    render=json.loads((B/'render_validation.json').read_text())
    require(render['source_sha256']==sha256(ROOT/'PROJECT.md') and render['katex_errors']==0,'Invalid corrected rendering')
    moves=source_migrations(ROOT)
    inherited={moves.get((n,h),n):h for n,h in parent['files'].items() if n not in parent['publication']}
    files=dict(inherited)
    def add(path,expected=None):
        name=str(path.relative_to(ROOT));h=sha256(path) if expected is None else expected
        if name in files:require(files[name]==h,'Inherited artifact changed: '+name)
        else:files[name]=h
    add(parent_path,parent_hash)
    save(B/'parent_full_verification.json',dict(proof,verification_mode='python -O; full134388-file parent graph; supplied by actual completed verifier'))
    for name,h in json.loads((B/'public_code_source_checksums.json').read_text())['files'].items():add(ROOT/name,h)
    aliases={}
    for name in ['PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html']:
        dest=B/'publication'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
        aliases[name]=str(dest.relative_to(ROOT));add(ROOT/name)
    for path in B.rglob('*'):
        if path.is_file() and path.name!='delivery_release.json' and '__pycache__' not in path.parts and path.suffix!='.pyc':add(path)
    # The parent was fully hashed immediately before this correction. Only
    # documents/new sources/explicit source archives are different; no data,
    # model, forecast or account is rewritten by this publication transaction.
    delta={n:h for n,h in files.items() if parent['files'].get(n)!=h}
    checked=verify_files(ROOT,delta)
    for name,h in inherited.items():require(files[name]==h,'Parent contract replaced')
    save(B/'delivery_release.json',dict(status='AUDITED_PUBLICATION_CORRECTION',files=files,publication=aliases,
        parent_sha256=parent_hash,economic_status=parent['economic_status'],development_goal_reached=False,
        strategy_promoted=False,production_approved=False,pristine_independent_validation=False,
        corrections=['Impact input notation: native known execution volatility,60d lag in development, not20d.'],
        data_models_forecasts_accounts_unchanged=True,
        verification=dict(parent_full=proof,changed_and_new=checked,incremental_publication_only=True)))
    print('Publication correction sealed; delta',checked,'outcomes unchanged',flush=True)


if __name__=='__main__':main()
