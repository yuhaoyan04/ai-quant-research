import hashlib,json,os,subprocess,sys
from pathlib import Path
import pytest,yaml
from quant_research.strict_integrity import verify_files,verify_release,source_migrations


def test_good_artifact_and_tampering_are_distinguished(tmp_path):
    p=tmp_path/'x';p.write_text('good');sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert verify_files(tmp_path,{'x':sha})['files_verified']==1
    p.write_text('bad')
    with pytest.raises(ValueError,match='checksum mismatch'):verify_files(tmp_path,{'x':sha})


@pytest.mark.parametrize('name', ['../outside','/absolute'])
def test_path_escape_is_rejected(tmp_path,name):
    with pytest.raises(ValueError,match='escaping'):verify_files(tmp_path,{name:'0'*64})


def test_missing_artifact_cannot_pass_under_python_optimization(tmp_path):
    manifest=tmp_path/'release.json';manifest.write_text(json.dumps({'files':{'missing':'0'*64}}))
    code=f'from quant_research.strict_integrity import verify_release;verify_release({str(tmp_path)!r},{str(manifest)!r})'
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
    result=subprocess.run([sys.executable,'-O','-c',code],capture_output=True,text=True,env=env)
    assert result.returncode!=0 and 'Missing artifact' in result.stderr and 'Verified' not in result.stdout


def test_historical_source_requires_exact_registered_bytes(tmp_path):
    (tmp_path/'scripts/legacy/v74').mkdir(parents=True);(tmp_path/'config').mkdir()
    old=tmp_path/'scripts/legacy/v74/x.py';old.write_text('historical')
    sha=hashlib.sha256(old.read_bytes()).hexdigest();(tmp_path/'scripts/x.py').write_text('fixed')
    cfg={'migrations':[{'path':'scripts/x.py','legacy_sha256':sha,'archive':'scripts/legacy/v74/x.py'}]}
    (tmp_path/'config/source_migrations_v75.yaml').write_text(yaml.safe_dump(cfg))
    migration=source_migrations(tmp_path)
    assert verify_files(tmp_path,{'scripts/x.py':sha},migrations=migration)['historical_sources_verified_in_archive']==1
    old.write_text('modified historical code')
    with pytest.raises(ValueError,match='checksum'):verify_files(tmp_path,{'scripts/x.py':sha},migrations=migration)


def test_data_cannot_be_redirected_to_a_source_archive(tmp_path):
    with pytest.raises(ValueError,match='Data/results cannot relocate'):
        verify_files(tmp_path,{'data.parquet':'0'*64},migrations={('data.parquet','0'*64):'scripts/legacy/v74/x.py'})
