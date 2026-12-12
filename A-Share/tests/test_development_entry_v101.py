import sys
import pytest
import yaml
import run_current_research as entry


@pytest.mark.parametrize('phase',['fit','execution','data'])
def test_frozen_development_dispatch_cannot_retrain(tmp_path,monkeypatch,phase):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_strategy_development_v101.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase',phase])
    monkeypatch.setattr(entry.subprocess,'run',lambda *a,**kw:pytest.fail('Read-only default started work'))
    with pytest.raises(SystemExit):entry.main()


def test_development_dispatch_only_verifies(tmp_path,monkeypatch):
    (tmp_path/'config').mkdir()
    (tmp_path/'config/current_research.yaml').write_text(yaml.safe_dump(dict(active_research_entry='scripts/verify_strategy_development_v101.py')))
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['run_current_research.py','--phase','audit'])
    calls=[];monkeypatch.setattr(entry.subprocess,'run',lambda args,**kw:calls.append(args))
    entry.main()
    assert calls==[[sys.executable,str(tmp_path/'scripts/verify_strategy_development_v101.py')]]
