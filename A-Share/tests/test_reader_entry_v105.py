"""Updating a report must never turn the audit entry into a training command."""
import sys
import pytest
import yaml
import run_current_research as entry


@pytest.mark.parametrize('phase',['fit','execution','data'])
def test_reader_publication_stays_read_only(tmp_path,monkeypatch,phase):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_reader_report_v105.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase])
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**kw:pytest.fail('Report audit started research'))
    with pytest.raises(SystemExit):entry.main()


def test_reader_audit_dispatches_verifier(tmp_path,monkeypatch):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_reader_report_v105.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase','audit'])
    calls=[]
    monkeypatch.setattr(entry.subprocess,'run',lambda args,**kw:calls.append(args))
    entry.main()
    assert calls==[[sys.executable,str(tmp_path/'scripts/verify_reader_report_v105.py')]]
