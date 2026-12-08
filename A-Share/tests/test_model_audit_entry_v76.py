import sys
import pytest,yaml


def test_generic_entry_dispatches_model_audit_before_legacy_chain(tmp_path,monkeypatch):
    import run_current_research as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/run_model_integrity_v76.py',active_research_protocol='config/end_to_end_v60.yaml')))
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase','audit'])
    calls=[];monkeypatch.setattr(entry.subprocess,'run',lambda args,**kw:calls.append(args));entry.main()
    assert len(calls)==1 and calls[0][1].endswith('run_model_integrity_v76.py')


@pytest.mark.parametrize('phase',['fit','execution','factorial','stress','data'])
def test_model_audit_rejects_forbidden_phases(tmp_path,monkeypatch,phase):
    import run_current_research as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/run_model_integrity_v76.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase])
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**k:pytest.fail('Forbidden phase dispatched'))
    with pytest.raises(SystemExit):entry.main()


def test_sealed_model_audit_only_verifies(tmp_path,monkeypatch):
    import run_model_integrity_v76 as entry
    (tmp_path/'config').mkdir();(tmp_path/'config/model_integrity_v76.yaml').write_text(yaml.safe_dump(dict(model_fitting_enabled=False,performance_evaluation_enabled=False,strategy_changes_enabled=False)))
    base=tmp_path/'audit';base.mkdir();(base/'delivery_release.json').write_text('{}')
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(entry,'BASE',base);monkeypatch.setattr(entry,'require_sealed_research_policy',lambda _:None)
    calls=[];monkeypatch.setattr(entry,'verify_release',lambda *a,**k:calls.append('verify') or {})
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**k:pytest.fail('Sealed review attempted rerun'));monkeypatch.setattr(sys,'argv',['run_model_integrity_v76.py','--phase','all'])
    entry.main();assert calls==['verify']


def test_additive_registry_preserves_two_versions_of_same_source(tmp_path):
    from quant_research.strict_integrity import source_migrations
    (tmp_path/'config').mkdir()
    for v in [75,76]:
        (tmp_path/f'config/source_migrations_v{v}.yaml').write_text(yaml.safe_dump(dict(migrations=[dict(path='scripts/entry.py',legacy_sha256=str(v%10)*64,archive=f'scripts/legacy/v{v}/entry.py')])))
    assert len(source_migrations(tmp_path))==2
    (tmp_path/'config/source_migrations_v76.yaml').write_text((tmp_path/'config/source_migrations_v75.yaml').read_text())
    with pytest.raises(ValueError,match='Ambiguous'):source_migrations(tmp_path)
