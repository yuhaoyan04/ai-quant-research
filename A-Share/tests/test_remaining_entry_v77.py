import sys
import pytest,yaml


@pytest.mark.parametrize('phase',['fit','execution','stress','factorial'])
def test_remaining_review_cannot_run_strategy_search(tmp_path,monkeypatch,phase):
    import run_current_research as e
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/run_remaining_audit_v77.py')))
    monkeypatch.setattr(e,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase]);monkeypatch.setattr(e.subprocess,'run',lambda *a,**k:pytest.fail('Forbidden dispatch'))
    with pytest.raises(SystemExit):e.main()


def test_generic_dispatches_current_review(tmp_path,monkeypatch):
    import run_current_research as e
    (tmp_path/'config').mkdir();(tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/run_remaining_audit_v77.py')))
    monkeypatch.setattr(e,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase','audit']);calls=[];monkeypatch.setattr(e.subprocess,'run',lambda args,**k:calls.append(args));e.main()
    assert len(calls)==1 and calls[0][1].endswith('run_remaining_audit_v77.py')


def test_sealed_remaining_review_only_verifies(tmp_path,monkeypatch):
    import run_remaining_audit_v77 as e
    (tmp_path/'config').mkdir();(tmp_path/'config/remaining_audit_v77.yaml').write_text(yaml.safe_dump(dict(model_fitting_enabled=False,strategy_changes_enabled=False,performance_evaluation_enabled=False)))
    b=tmp_path/'release';b.mkdir();(b/'delivery_release.json').write_text('{}');monkeypatch.setattr(e,'ROOT',tmp_path);monkeypatch.setattr(e,'B',b);monkeypatch.setattr(e,'require_sealed_research_policy',lambda _:None)
    calls=[];monkeypatch.setattr(e,'verify_release',lambda *a,**k:calls.append('verify') or {});monkeypatch.setattr(e.subprocess,'run',lambda *a,**k:pytest.fail('Sealed audit rerun'));monkeypatch.setattr(sys,'argv',['run_remaining_audit_v77.py','--phase','all']);e.main();assert calls==['verify']
