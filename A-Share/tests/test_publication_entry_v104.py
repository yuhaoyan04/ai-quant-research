import sys
import pytest
import yaml
import run_current_research as entry


@pytest.mark.parametrize('phase',['fit','execution','data'])
def test_corrected_publication_cannot_start_research(tmp_path,monkeypatch,phase):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_publication_v104.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase])
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**kw:pytest.fail('Read-only publication started work'))
    with pytest.raises(SystemExit):entry.main()


def test_corrected_publication_dispatches_only_the_verifier(tmp_path,monkeypatch):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_publication_v104.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path);monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase','audit'])
    calls=[];monkeypatch.setattr(entry.subprocess,'run',lambda args,**kw:calls.append(args))
    entry.main();assert calls==[[sys.executable,str(tmp_path/'scripts/verify_publication_v104.py')]]
