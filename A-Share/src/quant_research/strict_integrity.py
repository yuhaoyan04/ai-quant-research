"""Explicit integrity checks, including under python -O.

An exact historical Python source may move to an explicitly registered archive.
Market data, predictions and accounts are never redirected. Manifests remain
unchanged; their original expected digests must still match archived bytes.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import yaml


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def inside(root,name):
    root=Path(root).resolve();p=Path(name)
    require(not p.is_absolute() and '..' not in p.parts,'Nonrelative/escaping artifact path: '+str(name))
    result=(root/p).resolve()
    require(result.is_relative_to(root),'Artifact symlink escapes workspace: '+str(name))
    return result


def source_migrations(root):
    # Explicit additive registries: never rewrite the older frozen registry.
    paths=[Path(root)/f'config/source_migrations_v{version}.yaml' for version in (75,76,77,78,81,82,83,84,85,86,87,88,101,104,105,106,111)]
    rows=[];out={}
    for path in paths:
        if path.exists():rows.extend(yaml.safe_load(path.read_text())['migrations'])
    for row in rows:
        p=Path(row['path']);a=Path(row['archive'])
        require(p.parts[0] in {'scripts','src'} and p.suffix=='.py','Only historical Python source may relocate')
        require(a.parts[:2]==('scripts','legacy') and a.suffix=='.py','Historical sources require a legacy archive')
        require(re.fullmatch('[0-9a-f]{64}',row['legacy_sha256']) is not None,'Invalid historical source checksum')
        key=(row['path'],row['legacy_sha256']);require(key not in out,'Ambiguous source migration')
        inside(root,row['archive']);out[key]=row['archive']
    return out


def verify_files(root,files,*,workers=12,migrations=None):
    require(isinstance(files,dict) and bool(files),'Manifest needs a nonempty file mapping')
    moves={} if migrations is None else migrations
    def check(item):
        name,expected=item
        require(isinstance(expected,str) and re.fullmatch('[0-9a-f]{64}',expected) is not None,'Invalid checksum: '+str(name))
        original=inside(root,name)
        target=moves.get((name,expected),name)
        require(isinstance(target,str),'Invalid migration target')
        if target!=name:
            require(Path(name).parts[0] in {'scripts','src'} and Path(name).suffix=='.py','Data/results cannot relocate')
            require(Path(target).parts[:2]==('scripts','legacy'),'Invalid source archive')
        path=inside(root,target)
        require(path.is_file(),'Missing artifact: '+str(target))
        require(sha256(path)==expected,'Artifact checksum mismatch: '+str(target))
        return int(target!=name)
    with ThreadPoolExecutor(max_workers=workers) as pool:moved=sum(pool.map(check,files.items()))
    return dict(files_verified=len(files),historical_sources_verified_in_archive=moved)


def verify_release(root,path,*,check_live=False):
    root=Path(root).resolve();path=Path(path).resolve()
    require(path.is_relative_to(root),'Release outside workspace')
    record=json.loads(path.read_text())
    files=dict(record['files'])
    # A few older releases duplicated their live publication in files despite
    # also sealing its exact archive. Historical verification must check that
    # archive; active publication equality remains an explicit separate check.
    allowed={'PROJECT.md','README.md','config/current_research.yaml','docs/PROJECT.html'}
    archived_publications=0
    for live,archive in record.get('publication',{}).items():
        require(live in allowed,'Unsupported publication alias: '+live)
        if live in files:
            require(archive in files and files[archive]==files[live], 'Publication archive digest differs: '+live)
            files.pop(live);archived_publications+=1
    result=verify_files(root,files,migrations=source_migrations(root))
    result['historical_publications_verified_in_archive']=archived_publications
    if check_live:
        for live,archive in record.get('publication',{}).items():
            a,b=inside(root,live),inside(root,archive)
            require(a.is_file() and b.is_file() and sha256(a)==sha256(b),'Active publication differs: '+live)
    return dict(result,manifest_sha256=sha256(path),assertions_required=False)
